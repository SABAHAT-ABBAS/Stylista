import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


ML_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ML_DIR / "datasets"
FEATURES_DIR = ML_DIR / "features"
IMAGE_DIR = DATASET_DIR / "required_images"
MANIFEST_PATH = DATASET_DIR / "required_images_manifest.csv"
LEGACY_IDS_PATH = FEATURES_DIR / "clip_item_ids.csv"
LEGACY_EMBEDDINGS_PATH = FEATURES_DIR / "clip_embeddings.npy"
OUTPUT_DIR = FEATURES_DIR / "clip_full_v1"
MODEL_NAME = "openai/clip-vit-base-patch32"
DIMENSION = 512
CHECKPOINT_EVERY = 1000


def atomic_save_arrays(ids: list[str], embeddings: np.ndarray, output_dir: Path) -> None:
    ids_temp = output_dir / ".clip_item_ids.tmp"
    embeddings_temp = output_dir / ".clip_embeddings.tmp"
    with ids_temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["item_id"])
        writer.writerows((item_id,) for item_id in ids)
    with embeddings_temp.open("wb") as file:
        np.save(file, embeddings, allow_pickle=False)
    os.replace(embeddings_temp, output_dir / "clip_embeddings.npy")
    os.replace(ids_temp, output_dir / "clip_item_ids.csv")


def load_legacy_embeddings() -> tuple[list[str], np.ndarray | None]:
    if not LEGACY_IDS_PATH.is_file() or not LEGACY_EMBEDDINGS_PATH.is_file():
        return [], None
    with LEGACY_IDS_PATH.open("r", newline="", encoding="utf-8") as file:
        ids = [row["item_id"].strip() for row in csv.DictReader(file) if row["item_id"].strip()]
    embeddings = np.load(LEGACY_EMBEDDINGS_PATH, mmap_mode="r", allow_pickle=False)
    if embeddings.shape != (len(ids), DIMENSION):
        raise ValueError("Legacy CLIP embeddings do not align with legacy item IDs")
    embeddings = np.asarray(embeddings, dtype=np.float32).copy()
    if len(ids) != len(set(ids)):
        raise ValueError("Legacy CLIP item IDs contain duplicates")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.isfinite(embeddings).all() or np.any(np.abs(norms - 1.0) > 0.001):
        raise ValueError("Legacy CLIP embeddings are invalid or not normalized")
    return ids, embeddings


def load_resume(output_dir: Path) -> tuple[list[str], np.ndarray | None]:
    ids_path = output_dir / "clip_item_ids.csv"
    embeddings_path = output_dir / "clip_embeddings.npy"
    if not ids_path.is_file() and not embeddings_path.is_file():
        return [], None
    if not ids_path.is_file() or not embeddings_path.is_file():
        raise FileNotFoundError("CLIP resume requires both item IDs and embeddings")
    with ids_path.open("r", newline="", encoding="utf-8") as file:
        ids = [row["item_id"].strip() for row in csv.DictReader(file) if row["item_id"].strip()]
    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape != (len(ids), DIMENSION):
        raise ValueError("Existing full CLIP checkpoint has invalid shape")
    if embeddings.dtype != np.float32:
        raise ValueError("Existing full CLIP checkpoint is not float32")
    if len(ids) != len(set(ids)):
        raise ValueError("Existing full CLIP checkpoint contains duplicate IDs")
    return ids, np.asarray(embeddings, dtype=np.float32).copy()


def write_failed(output_dir: Path, failures: list[dict[str, str]]) -> None:
    path = output_dir / "failed_items.csv"
    fields = ("item_id", "error")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failures)


def validate(ids: list[str], embeddings: np.ndarray, required_ids: set[str]) -> dict:
    duplicate_count = len(ids) - len(set(ids))
    norms = np.linalg.norm(embeddings, axis=1)
    return {
        "status": "passed" if (
            embeddings.shape == (len(ids), DIMENSION)
            and embeddings.dtype == np.float32
            and np.isfinite(embeddings).all()
            and duplicate_count == 0
            and np.all(np.abs(norms - 1.0) <= 0.001)
            and set(ids) == required_ids
        ) else "failed",
        "embedding_count": len(ids),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "duplicate_item_ids": duplicate_count,
        "missing_required_item_ids": len(required_ids - set(ids)),
        "unexpected_item_ids": len(set(ids) - required_ids),
        "finite_values": bool(np.isfinite(embeddings).all()),
        "rows_outside_normalized_tolerance": int(np.sum(np.abs(norms - 1.0) > 0.001)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as file:
        required_ids = {
            row["item_id"].strip()
            for row in csv.DictReader(file)
            if row["item_id"].strip()
        }

    resume_ids, resume_embeddings = load_resume(OUTPUT_DIR)
    legacy_ids, legacy_embeddings = load_legacy_embeddings()
    legacy_by_id = {
        item_id: legacy_embeddings[index]
        for index, item_id in enumerate(legacy_ids)
    } if legacy_embeddings is not None else {}

    embeddings_by_id: dict[str, np.ndarray] = {}
    if resume_embeddings is not None:
        embeddings_by_id.update({
            item_id: resume_embeddings[index]
            for index, item_id in enumerate(resume_ids)
        })
    else:
        embeddings_by_id.update({
            item_id: legacy_by_id[item_id]
            for item_id in required_ids
            if item_id in legacy_by_id
        })

    pending = sorted(required_ids - set(embeddings_by_id), key=lambda value: (len(value), value))
    if args.limit is not None:
        pending = pending[:args.limit]

    print(f"Loading {MODEL_NAME} from local cache...")
    processor = CLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    model = CLIPModel.from_pretrained(MODEL_NAME, local_files_only=True)
    model.to(torch.device("cpu"))
    model.eval()

    failures: list[dict[str, str]] = []
    started = time.monotonic()
    processed_since_checkpoint = 0

    for batch_start in range(0, len(pending), args.batch_size):
        batch_ids = pending[batch_start:batch_start + args.batch_size]
        images: list[Image.Image] = []
        valid_ids: list[str] = []
        for item_id in batch_ids:
            path = IMAGE_DIR / f"{item_id}.jpg"
            try:
                if not path.is_file():
                    raise FileNotFoundError("image not found")
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
                valid_ids.append(item_id)
            except Exception as error:
                failures.append({"item_id": item_id, "error": f"{type(error).__name__}: {error}"})

        if images:
            inputs = processor(images=images, return_tensors="pt")
            with torch.no_grad():
                pooled = model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
                features = model.visual_projection(pooled)
                features = F.normalize(features, p=2, dim=1)
            batch_embeddings = features.cpu().numpy().astype(np.float32)
            for item_id, embedding in zip(valid_ids, batch_embeddings):
                embeddings_by_id[item_id] = embedding

        processed_since_checkpoint += len(batch_ids)
        for image in images:
            image.close()

        if processed_since_checkpoint >= CHECKPOINT_EVERY:
            ordered_ids = sorted(embeddings_by_id)
            ordered_embeddings = np.stack([embeddings_by_id[item_id] for item_id in ordered_ids])
            atomic_save_arrays(ordered_ids, ordered_embeddings, OUTPUT_DIR)
            write_failed(OUTPUT_DIR, failures)
            processed_since_checkpoint = 0

        if (batch_start // args.batch_size) % 25 == 0:
            elapsed = time.monotonic() - started
            print(f"CLIP progress: {min(batch_start + args.batch_size, len(pending))}/{len(pending)}; elapsed={elapsed:.1f}s")

    ordered_ids = sorted(embeddings_by_id)
    ordered_embeddings = np.stack([embeddings_by_id[item_id] for item_id in ordered_ids]).astype(np.float32)
    atomic_save_arrays(ordered_ids, ordered_embeddings, OUTPUT_DIR)
    write_failed(OUTPUT_DIR, failures)

    validation = validate(ordered_ids, ordered_embeddings, required_ids if args.limit is None else set(ordered_ids))
    elapsed = time.monotonic() - started
    summary = {
        "model_name": MODEL_NAME,
        "batch_size": args.batch_size,
        "benchmark_mode": args.benchmark,
        "limit": args.limit,
        "elapsed_seconds": elapsed,
        "successful_item_count": len(ordered_ids),
        "failed_item_count": len(failures),
        "legacy_reused_item_count": len(set(ordered_ids) & set(legacy_ids)),
        "validation": validation,
    }
    (OUTPUT_DIR / "processing_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
