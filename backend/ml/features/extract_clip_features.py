import csv
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor


MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 4
EMBEDDING_DIMENSION = 512
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

FEATURES_DIR = Path(__file__).resolve().parent
DATASET_DIR = FEATURES_DIR.parent / "datasets"
IMAGE_DIR = DATASET_DIR / "required_images"
LEGACY_IMAGE_DIR = DATASET_DIR / "images"
ITEM_IDS_FILE = DATASET_DIR / "required_images_manifest.csv"
EMBEDDINGS_FILE = FEATURES_DIR / "clip_embeddings.npy"
OUTPUT_ITEM_IDS_FILE = FEATURES_DIR / "clip_item_ids.csv"


def save_outputs(embedding_array: np.ndarray, item_ids: list[str]) -> None:
    temporary_paths: list[Path] = []
    published_paths: list[Path] = []

    try:
        embeddings_fd, embeddings_temp_name = tempfile.mkstemp(
            dir=FEATURES_DIR,
            prefix=".clip_embeddings_",
            suffix=".tmp",
        )
        embeddings_temp_path = Path(embeddings_temp_name)
        temporary_paths.append(embeddings_temp_path)
        with os.fdopen(embeddings_fd, "wb") as file:
            np.save(file, embedding_array, allow_pickle=False)

        item_ids_fd, item_ids_temp_name = tempfile.mkstemp(
            dir=FEATURES_DIR,
            prefix=".clip_item_ids_",
            suffix=".tmp",
        )
        item_ids_temp_path = Path(item_ids_temp_name)
        temporary_paths.append(item_ids_temp_path)
        with os.fdopen(item_ids_fd, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["item_id"])
            writer.writerows((item_id,) for item_id in item_ids)

        for temporary_path, output_path in (
            (embeddings_temp_path, EMBEDDINGS_FILE),
            (item_ids_temp_path, OUTPUT_ITEM_IDS_FILE),
        ):
            os.replace(temporary_path, output_path)
            published_paths.append(output_path)
    except BaseException:
        for output_path in reversed(published_paths):
            output_path.unlink(missing_ok=True)
        raise
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    if not ITEM_IDS_FILE.is_file():
        raise FileNotFoundError(f"Item ID manifest not found: {ITEM_IDS_FILE}")
    existing_ids: list[str] = []
    existing_embeddings: np.ndarray | None = None
    if EMBEDDINGS_FILE.exists() or OUTPUT_ITEM_IDS_FILE.exists():
        if not EMBEDDINGS_FILE.is_file() or not OUTPUT_ITEM_IDS_FILE.is_file():
            raise FileNotFoundError(
                "Existing CLIP outputs must include both the .npy file and item ID CSV"
            )
        existing_embeddings = np.load(
            EMBEDDINGS_FILE, mmap_mode="r", allow_pickle=False
        )
        if (
            existing_embeddings.ndim != 2
            or existing_embeddings.shape[1] != EMBEDDING_DIMENSION
            or existing_embeddings.dtype != np.float32
        ):
            raise ValueError(
                f"Existing CLIP embeddings have unexpected shape/dtype: "
                f"{existing_embeddings.shape}/{existing_embeddings.dtype}"
            )
        with OUTPUT_ITEM_IDS_FILE.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != ("item_id",):
                raise ValueError(
                    f"Existing CLIP item ID file has unexpected schema: "
                    f"{OUTPUT_ITEM_IDS_FILE}"
                )
            existing_ids = [
                row["item_id"].strip()
                for row in reader
                if row["item_id"].strip()
            ]
        if len(existing_ids) != existing_embeddings.shape[0]:
            raise ValueError(
                "Existing CLIP embedding rows do not align with item IDs"
            )
        if len(existing_ids) != len(set(existing_ids)):
            raise ValueError("Existing CLIP item IDs contain duplicates")
        existing_id_set = set(existing_ids)
        existing_embeddings = np.asarray(existing_embeddings, dtype=np.float32)
    else:
        existing_id_set = set()

    with ITEM_IDS_FILE.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "item_id" not in reader.fieldnames:
            raise ValueError(f"Required image manifest has no item_id column: {ITEM_IDS_FILE}")
        item_ids = [row["item_id"].strip() for row in reader if row["item_id"].strip()]

    if not item_ids:
        raise ValueError(f"No item IDs found in manifest: {ITEM_IDS_FILE}")
    if len(item_ids) != len(set(item_ids)):
        raise ValueError(f"Duplicate item IDs found in manifest: {ITEM_IDS_FILE}")
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    item_ids = [item_id for item_id in item_ids if item_id not in existing_id_set]

    image_paths_by_id: dict[str, list[Path]] = {}
    for path in IMAGE_DIR.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths_by_id.setdefault(path.stem, []).append(path)

    print(f"Loading {MODEL_NAME} from the local cache...")
    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )
    model = CLIPModel.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )
    model.to(torch.device("cpu"))
    model.eval()

    embeddings: list[np.ndarray] = []
    successful_item_ids: list[str] = []
    failed_item_ids: list[str] = []

    for batch_start in range(0, len(item_ids), BATCH_SIZE):
        batch_ids = item_ids[batch_start : batch_start + BATCH_SIZE]
        batch_images: list[Image.Image] = []
        batch_valid_ids: list[str] = []

        try:
            for item_id in batch_ids:
                matching_paths = image_paths_by_id.get(item_id, [])
                if not matching_paths:
                    print(f"Missing image for item ID {item_id}")
                    failed_item_ids.append(item_id)
                    continue
                if len(matching_paths) > 1:
                    print(f"Multiple images found for item ID {item_id}; skipping it")
                    failed_item_ids.append(item_id)
                    continue

                try:
                    with Image.open(matching_paths[0]) as image:
                        batch_images.append(image.convert("RGB"))
                    batch_valid_ids.append(item_id)
                except (
                    OSError,
                    ValueError,
                    UnidentifiedImageError,
                    Image.DecompressionBombError,
                ) as error:
                    print(f"Unreadable image for item ID {item_id}: {error}")
                    failed_item_ids.append(item_id)

            if batch_images:
                inputs = processor(images=batch_images, return_tensors="pt")
                with torch.no_grad():
                    vision_outputs = model.vision_model(
                        pixel_values=inputs["pixel_values"]
                    )
                    pooled_output = vision_outputs.pooler_output
                    image_features = model.visual_projection(pooled_output)
                    if not isinstance(image_features, torch.Tensor):
                        raise TypeError("CLIP image features must be a torch.Tensor")
                    expected_shape = (
                        len(batch_valid_ids),
                        EMBEDDING_DIMENSION,
                    )
                    if image_features.shape != expected_shape:
                        raise ValueError(
                            "Unexpected CLIP embedding shape: "
                            f"{tuple(image_features.shape)}; expected "
                            f"{expected_shape}"
                        )
                    image_features = functional.normalize(
                        image_features,
                        p=2,
                        dim=1,
                    )

                batch_embeddings = image_features.cpu().numpy().astype(np.float32)

                embeddings.extend(batch_embeddings)
                successful_item_ids.extend(batch_valid_ids)
        finally:
            for image in batch_images:
                image.close()

        print(
            f"Progress: {min(batch_start + BATCH_SIZE, len(item_ids))}/"
            f"{len(item_ids)} IDs checked; "
            f"{len(successful_item_ids)} embeddings extracted"
        )

    if embeddings:
        new_embedding_array = np.stack(embeddings).astype(np.float32, copy=False)
        if existing_embeddings is not None:
            embedding_array = np.concatenate(
                (existing_embeddings, new_embedding_array),
                axis=0,
            )
            output_item_ids = existing_ids + successful_item_ids
        else:
            embedding_array = new_embedding_array
            output_item_ids = successful_item_ids
    elif existing_embeddings is not None:
        embedding_array = np.asarray(existing_embeddings, dtype=np.float32)
        output_item_ids = existing_ids
    else:
        raise RuntimeError("No image embeddings were extracted; output files not saved.")

    save_outputs(embedding_array, output_item_ids)

    print("\nCLIP embedding extraction completed.")
    print(f"Embeddings saved: {EMBEDDINGS_FILE}")
    print(f"Item IDs saved: {OUTPUT_ITEM_IDS_FILE}")
    print(f"Successful embeddings this run: {len(successful_item_ids)}")
    print(f"Total reusable/total embeddings: {len(output_item_ids)}")
    print(f"Failed item IDs: {len(failed_item_ids)}")
    if failed_item_ids:
        print("Failed IDs: " + ", ".join(failed_item_ids))
    print(f"Embedding shape: {embedding_array.shape}")
    print("Embedding rows and CSV item IDs are in the same manifest order.")


if __name__ == "__main__":
    main()