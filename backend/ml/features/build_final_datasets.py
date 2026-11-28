import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ML_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ML_DIR / "datasets"
SPLIT_DATASET_DIR = DATASET_DIR / "derived_v2"
FEATURES_DIR = ML_DIR / "features"
CLIP_DIR = FEATURES_DIR / "clip_full_v1"
COLOR_DIR = FEATURES_DIR / "color_full_v1"
INTEGRATED_DIR = FEATURES_DIR / "integrated_v2"
SPLITS = ("train", "valid", "test")
CATEGORIES = (
    "shoes", "bags", "jewellery", "tops", "bottoms", "all-body",
    "outerwear", "sunglasses", "hats", "accessories", "scarves",
)


def read_full_clip() -> tuple[list[str], np.ndarray]:
    ids_path = CLIP_DIR / "clip_item_ids.csv"
    embeddings_path = CLIP_DIR / "clip_embeddings.npy"
    if not ids_path.is_file() or not embeddings_path.is_file():
        raise FileNotFoundError("Full CLIP outputs are not ready")
    ids = pd.read_csv(ids_path, dtype={"item_id": str})["item_id"].tolist()
    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape[1] != 512:
        raise ValueError(f"Invalid full CLIP shape: {embeddings.shape}")
    if len(ids) != embeddings.shape[0] or len(ids) != len(set(ids)):
        raise ValueError("Full CLIP item IDs do not align with embedding rows")
    if embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError("Full CLIP embeddings are invalid")
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(np.abs(norms - 1.0) > 0.001):
        raise ValueError("Full CLIP embeddings are not normalized")
    return ids, np.asarray(embeddings, dtype=np.float32)


def hex_rgb(hex_value: str) -> np.ndarray:
    value = str(hex_value).strip()
    if len(value) != 7 or not value.startswith("#"):
        return np.full(3, np.nan, dtype=np.float32)
    try:
        return np.asarray([int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)], dtype=np.float32)
    except ValueError:
        return np.full(3, np.nan, dtype=np.float32)


def build_feature_names() -> list[str]:
    names = [f"clip_mean_{index:03d}" for index in range(512)]
    names += [
        "clip_pair_count", "clip_cosine_mean", "clip_cosine_min", "clip_cosine_max",
        "outfit_size", "unique_item_count", "clip_complete", "color_complete",
        "metadata_complete", "category_diversity", "dominant_rgb_mean",
        "dominant_rgb_distance_mean",
    ]
    names += [f"category_{category}_count" for category in CATEGORIES]
    names += [f"category_{category}_proportion" for category in CATEGORIES]
    return names


def aggregate_outfit(
    item_ids: list[str],
    clip_by_id: dict[str, np.ndarray],
    color_by_id: dict[str, dict],
    metadata: dict[str, dict],
) -> tuple[np.ndarray, dict]:
    unique_ids = list(dict.fromkeys(item_ids))
    vectors = [clip_by_id[item_id] for item_id in item_ids if item_id in clip_by_id]
    mean = np.zeros(512, dtype=np.float32)
    if vectors:
        mean = np.mean(np.stack(vectors), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean))
        if norm > 0:
            mean /= norm

    similarities = [
        float(np.dot(first, second))
        for first, second in combinations(vectors, 2)
    ]
    pair_count = len(similarities)
    pair_mean = float(np.mean(similarities)) if similarities else 0.0
    pair_min = float(np.min(similarities)) if similarities else 0.0
    pair_max = float(np.max(similarities)) if similarities else 0.0

    category_counts = np.zeros(len(CATEGORIES), dtype=np.float32)
    known_categories = set()
    for item_id in item_ids:
        item = metadata.get(item_id)
        if item:
            category = str(item.get("semantic_category", "")).strip()
            if category in CATEGORIES:
                index = CATEGORIES.index(category)
                category_counts[index] += 1
                known_categories.add(category)

    dominant_rgbs = []
    for item_id in item_ids:
        record = color_by_id.get(item_id)
        if record:
            rgb = hex_rgb(str(record.get("color_1_hex", "")))
            if np.isfinite(rgb).all():
                dominant_rgbs.append(rgb)
    rgb_mean = float(np.mean(dominant_rgbs) if dominant_rgbs else 0.0)
    color_distances = [
        float(np.linalg.norm(first - second) / (255 * np.sqrt(3)))
        for first, second in combinations(dominant_rgbs, 2)
    ]
    rgb_distance_mean = float(np.mean(color_distances)) if color_distances else 0.0

    denominator = max(len(item_ids), 1)
    extra = np.asarray([
        float(pair_count),
        pair_mean,
        pair_min,
        pair_max,
        float(len(item_ids)),
        float(len(unique_ids)),
        float(len(vectors) == len(item_ids)),
        float(all(item_id in color_by_id for item_id in item_ids)),
        float(all(item_id in metadata for item_id in item_ids)),
        float(len(known_categories)),
        rgb_mean,
        rgb_distance_mean,
    ], dtype=np.float32)
    category_proportions = category_counts / denominator
    features = np.concatenate((mean, extra, category_counts, category_proportions)).astype(np.float32)
    audit = {
        "item_count": len(item_ids),
        "unique_item_count": len(unique_ids),
        "missing_clip_item_ids": [item_id for item_id in item_ids if item_id not in clip_by_id],
        "missing_color_item_ids": [item_id for item_id in item_ids if item_id not in color_by_id],
        "missing_metadata_item_ids": [item_id for item_id in item_ids if item_id not in metadata],
    }
    return features, audit


def main() -> None:
    if INTEGRATED_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {INTEGRATED_DIR}")

    clip_ids, clip_embeddings = read_full_clip()
    clip_by_id = {item_id: clip_embeddings[index] for index, item_id in enumerate(clip_ids)}

    color_frame = pd.read_csv(COLOR_DIR / "color_features.csv", dtype={"item_id": str})
    color_by_id = {
        str(row.pop("item_id")).strip(): row
        for row in color_frame.to_dict(orient="records")
    }
    metadata = json.loads((DATASET_DIR / "polyvore_item_metadata.json").read_text(encoding="utf-8"))

    required_ids = set(
        pd.read_csv(DATASET_DIR.parent / "ml" / "datasets" / "required_images_manifest.csv", dtype={"item_id": str})["item_id"].tolist()
    ) if False else set()
    # Read IDs directly from split data and compatibility mappings.
    split_items: dict[str, set[str]] = {}
    for split in SPLITS:
        outfits = json.loads(
            (SPLIT_DATASET_DIR / f"{split}.json").read_text(encoding="utf-8")
        )
        split_items[split] = {
            str(item["item_id"])
            for outfit in outfits
            for item in outfit.get("items", [])
        }

    coverage_required = set().union(*split_items.values())
    missing_clip = sorted(coverage_required - set(clip_by_id))
    missing_color = sorted(coverage_required - set(color_by_id))
    missing_metadata = sorted(coverage_required - set(metadata))
    if missing_clip or missing_color or missing_metadata:
        raise RuntimeError(
            f"Full coverage is incomplete: missing CLIP={len(missing_clip)}, "
            f"missing colour={len(missing_color)}, missing metadata={len(missing_metadata)}"
        )

    INTEGRATED_DIR.mkdir(parents=True)
    item_rows = []
    for item_id in sorted(coverage_required):
        item = metadata[item_id]
        row = {
            "item_id": item_id,
            "category_id": item.get("category_id"),
            "semantic_category": item.get("semantic_category"),
            "catgeories": item.get("catgeories"),
            "title": item.get("title"),
            "url_name": item.get("url_name"),
            "clip_present": True,
            "color_present": True,
            "metadata_present": True,
        }
        row.update({key: value for key, value in color_by_id[item_id].items()})
        item_rows.append(row)
    item_frame = pd.DataFrame(item_rows)
    item_frame.to_csv(INTEGRATED_DIR / "item_features.csv", index=False)
    np.save(INTEGRATED_DIR / "clip_embeddings.npy", clip_embeddings, allow_pickle=False)
    pd.DataFrame({"item_id": clip_ids}).to_csv(INTEGRATED_DIR / "clip_item_ids.csv", index=False)

    audit = {
        "clip_item_count": len(clip_ids),
        "color_item_count": len(color_by_id),
        "metadata_item_count": len(metadata),
        "coverage_required_item_count": len(coverage_required),
        "missing_clip_item_count": len(missing_clip),
        "missing_color_item_count": len(missing_color),
        "missing_metadata_item_count": len(missing_metadata),
    }

    total_records = 0
    split_audits = {}
    feature_names = build_feature_names()
    for split in SPLITS:
        outfits = json.loads(
            (SPLIT_DATASET_DIR / f"{split}.json").read_text(encoding="utf-8")
        )
        reference_to_id = {}
        for outfit in outfits:
            set_id = str(outfit["set_id"])
            for item in outfit.get("items", []):
                reference_to_id[f"{set_id}_{item['index']}"] = str(item["item_id"])

        X = []
        y = []
        references_out = []
        incomplete_count = 0
        for line_number, line in enumerate(
            (
                SPLIT_DATASET_DIR / f"compatibility_{split}.txt"
            ).read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            tokens = line.split()
            if not tokens:
                continue
            label = int(tokens[0])
            references = tokens[1:]
            item_ids = [reference_to_id[reference] for reference in references if reference in reference_to_id]
            features, item_audit = aggregate_outfit(item_ids, clip_by_id, color_by_id, metadata)
            X.append(features)
            y.append(label)
            incomplete_count += bool(item_audit["missing_clip_item_ids"] or item_audit["missing_color_item_ids"] or item_audit["missing_metadata_item_ids"])
            references_out.append({
                "source_line_number": line_number,
                "label": label,
                "references": references,
                "mapped_item_ids": item_ids,
                "missing_references": [reference for reference in references if reference not in reference_to_id],
            })

        X_array = np.asarray(X, dtype=np.float32)
        y_array = np.asarray(y, dtype=np.int8)
        np.save(INTEGRATED_DIR / f"X_{split}.npy", X_array, allow_pickle=False)
        np.save(INTEGRATED_DIR / f"y_{split}.npy", y_array, allow_pickle=False)
        pd.DataFrame(references_out).to_csv(INTEGRATED_DIR / f"traceability_{split}.csv", index=False)
        split_audits[split] = {
            "record_count": len(y),
            "positive_count": int(np.sum(y_array == 1)),
            "negative_count": int(np.sum(y_array == 0)),
            "incomplete_feature_count": incomplete_count,
            "feature_shape": list(X_array.shape),
        }
        total_records += len(y)

    schema = {
        "pipeline": "integrated_v2",
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "feature_storage": "float32 NumPy arrays",
        "labels": "int8 NumPy arrays: 1 positive, 0 negative",
        "item_feature_storage": "item_features.csv metadata/color plus clip_embeddings.npy",
        "aggregation": {
            "clip": "mean of item CLIP embeddings, normalized; pairwise cosine count/mean/min/max",
            "categories": "raw counts and proportions across item semantic_category",
            "colour": "mean dominant RGB value and normalized pairwise dominant-colour distance",
            "outfit": "outfit size, unique item count, and feature coverage flags",
            "labels": "never included in item or outfit feature arrays",
        },
    }
    (INTEGRATED_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")

    train_ids = split_items["train"]
    valid_ids = split_items["valid"]
    test_ids = split_items["test"]
    leakage = {
        "train_valid_shared_item_count": len(train_ids & valid_ids),
        "train_test_shared_item_count": len(train_ids & test_ids),
        "valid_test_shared_item_count": len(valid_ids & test_ids),
    }
    audit.update({
        "status": "passed",
        "source_split_dataset": str(SPLIT_DATASET_DIR),
        "derived_dataset_manifest": str(SPLIT_DATASET_DIR / "manifest.json"),
        "total_compatibility_records": total_records,
        "split_audits": split_audits,
        "leakage": leakage,
        "recommendation": "Preserve original splits; use an item-disjoint evaluation for stricter generalization.",
    })
    (INTEGRATED_DIR / "integration_summary.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
