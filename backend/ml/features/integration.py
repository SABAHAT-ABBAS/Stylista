import csv
import json
import os
import shutil
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

from color_compatibility import calculate_color_compatibility


DEFAULT_ML_DIR = Path(__file__).resolve().parents[1]
ML_DIR = Path(
    os.environ.get("STYLISTA_ML_INPUT_ROOT", DEFAULT_ML_DIR)
).expanduser().resolve()
DATASET_DIR = ML_DIR / "datasets"
SPLIT_DATASET_DIR = DATASET_DIR / "derived_v2"
FEATURES_DIR = ML_DIR / "features"
OUTPUT_DIR_OVERRIDE = os.environ.get("STYLISTA_ML_OUTPUT_DIR")
if OUTPUT_DIR_OVERRIDE:
    OUTPUT_DIR = Path(OUTPUT_DIR_OVERRIDE).expanduser().resolve()
elif Path("/kaggle/input") in ML_DIR.parents:
    OUTPUT_DIR = Path("/kaggle/working/stylista/features/integrated_v2")
else:
    OUTPUT_DIR = FEATURES_DIR / "integrated_v2"
CLIP_DIR = FEATURES_DIR / "clip_full_v1"
COLOR_DIR = FEATURES_DIR / "color_full_v2"
SPLITS = ("train", "valid", "test")
EMBEDDING_DIMENSION = 512
WRITE_BATCH_SIZE = 256
COLOR_FIELDS = tuple(
    field
    for index in range(1, 6)
    for field in (
        f"color_{index}_name",
        f"color_{index}_hex",
        f"color_{index}_percentage",
        f"color_{index}_hue",
        f"color_{index}_saturation",
        f"color_{index}_value",
    )
)
CATEGORIES = (
    "shoes",
    "bags",
    "jewellery",
    "tops",
    "bottoms",
    "all-body",
    "outerwear",
    "sunglasses",
    "hats",
    "accessories",
    "scarves",
)


def build_reference_mapping(outfits: list[dict[str, Any]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for outfit in outfits:
        set_id = str(outfit["set_id"])
        for item in outfit.get("items", []):
            reference = f"{set_id}_{item['index']}"
            item_id = str(item["item_id"])
            prior_item_id = mapping.get(reference)
            if prior_item_id is not None and prior_item_id != item_id:
                raise ValueError(
                    f"Conflicting item IDs for reference {reference}: "
                    f"{prior_item_id} and {item_id}"
                )
            mapping[reference] = item_id
    return mapping


def build_embedding_map(item_ids: list[str], embeddings: np.ndarray) -> dict[str, np.ndarray]:
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected a two-dimensional array with {EMBEDDING_DIMENSION} columns; "
            f"received {embeddings.shape}"
        )
    if len(item_ids) != embeddings.shape[0]:
        raise ValueError(
            f"Embedding rows ({embeddings.shape[0]}) do not align with item IDs "
            f"({len(item_ids)})"
        )
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("Duplicate item IDs prevent an unambiguous embedding join")
    return {item_id: embeddings[index] for index, item_id in enumerate(item_ids)}


def validate_embedding_values(embeddings: np.ndarray) -> None:
    for start in range(0, embeddings.shape[0], 8192):
        batch = embeddings[start : start + 8192]
        if not np.isfinite(batch).all():
            raise ValueError("Full CLIP embeddings contain non-finite values")
        norms = np.linalg.norm(batch, axis=1)
        if not np.all(np.abs(norms - 1.0) <= 0.001):
            raise ValueError("Full CLIP embeddings contain non-normalized rows")


def build_color_map(color_frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    expected_columns = ("item_id", *COLOR_FIELDS)
    if tuple(color_frame.columns) != expected_columns:
        raise ValueError(
            "Unexpected full colour feature schema: "
            f"expected {expected_columns}, received {tuple(color_frame.columns)}"
        )
    ids = color_frame["item_id"].fillna("").astype(str).str.strip().tolist()
    if any(not item_id for item_id in ids):
        raise ValueError("Full colour features contain a blank item ID")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate item IDs prevent an unambiguous colour join")
    color_by_id: dict[str, dict[str, Any]] = {}
    color_rows = color_frame.loc[:, COLOR_FIELDS].itertuples(index=False, name=None)
    for item_id, values in zip(ids, color_rows):
        color_by_id[item_id] = dict(zip(COLOR_FIELDS, values))
    return color_by_id


def _read_item_ids(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if (
            reader.fieldnames is None
            or "item_id" not in reader.fieldnames
            or len(reader.fieldnames) != len(set(reader.fieldnames))
        ):
            raise ValueError(f"Item ID column not found in {path}")
        ids = [
            str(row.get("item_id") or "").strip()
            for row in reader
        ]
    if any(not item_id for item_id in ids):
        raise ValueError(f"Blank item ID found in {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate item IDs found in {path}")
    return ids


def _validate_id_coverage(
    source_name: str,
    item_ids: Iterable[str],
    required_ids: set[str],
) -> None:
    actual_ids = set(item_ids)
    missing_ids = required_ids - actual_ids
    unexpected_ids = actual_ids - required_ids
    if missing_ids or unexpected_ids:
        raise ValueError(
            f"{source_name} IDs do not match the required item manifest: "
            f"{len(missing_ids)} missing, {len(unexpected_ids)} unexpected"
        )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key in metadata: {key}")
        result[key] = value
    return result


def _load_metadata(
    path: Path,
    required_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], int]:
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder(object_pairs_hook=_reject_duplicate_json_keys)
    index = 0
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    if index == len(text):
        raise json.JSONDecodeError("Expecting value", text, index)

    if text[index] != "{":
        metadata = json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
        if not isinstance(metadata, dict) or any(
            not isinstance(item, dict) for item in metadata.values()
        ):
            raise ValueError("Item metadata must be a mapping of item IDs to objects")
        return metadata, len(metadata)

    def skip_whitespace(position: int) -> int:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        return position

    metadata: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    metadata_count = 0
    index = skip_whitespace(index + 1)

    if index < len(text) and text[index] == "}":
        index += 1
    else:
        while True:
            key_start = index
            key, index = decoder.raw_decode(text, index)
            if not isinstance(key, str):
                raise json.JSONDecodeError(
                    "Expecting property name enclosed in double quotes",
                    text,
                    key_start,
                )
            if key in seen_ids:
                raise ValueError(f"Duplicate JSON key in metadata: {key}")
            seen_ids.add(key)

            index = skip_whitespace(index)
            if index >= len(text) or text[index] != ":":
                raise json.JSONDecodeError("Expecting ':' delimiter", text, index)
            index = skip_whitespace(index + 1)
            item_metadata, index = decoder.raw_decode(text, index)
            if not isinstance(item_metadata, dict):
                raise ValueError("Item metadata must be a mapping of item IDs to objects")
            if key in required_ids:
                metadata[key] = item_metadata
            metadata_count += 1

            index = skip_whitespace(index)
            if index < len(text) and text[index] == ",":
                index = skip_whitespace(index + 1)
                continue
            if index < len(text) and text[index] == "}":
                index += 1
                break
            raise json.JSONDecodeError("Expecting ',' delimiter", text, index)

    index = skip_whitespace(index)
    if index != len(text):
        raise json.JSONDecodeError("Extra data", text, index)
    return metadata, metadata_count


def ensure_output_target_available(output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")


def ensure_output_target_safe(output_dir: Path) -> None:
    resolved_target = output_dir.resolve()
    if (
        not OUTPUT_DIR_OVERRIDE
        and resolved_target == OUTPUT_DIR.resolve()
    ):
        return
    for protected_root in (FEATURES_DIR, DATASET_DIR):
        resolved_root = protected_root.resolve()
        if resolved_target == resolved_root or resolved_root in resolved_target.parents:
            raise ValueError(
                f"Integration output must not be inside protected data: {output_dir}"
            )


def _json(values: list[str]) -> str:
    return json.dumps(values, separators=(",", ":"), ensure_ascii=False)


def _color_rgb(hex_color: str) -> np.ndarray:
    return np.asarray(
        [int(hex_color[index : index + 2], 16) for index in (1, 3, 5)],
        dtype=np.float64,
    )


def _pairwise_summary(vectors: list[np.ndarray]) -> tuple[int, float | None, float | None, float | None]:
    if len(vectors) < 2:
        return 0, None, None, None
    similarities = [
        float(np.dot(first, second))
        for first, second in combinations(vectors, 2)
    ]
    return (
        len(similarities),
        float(np.mean(similarities)),
        float(np.min(similarities)),
        float(np.max(similarities)),
    )


def aggregate_item_features(
    item_ids: list[str],
    clip_by_id: dict[str, np.ndarray],
    color_by_id: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    reference_count: int | None = None,
) -> dict[str, Any]:
    denominator = len(item_ids) if reference_count is None else reference_count
    denominator = max(denominator, 1)
    unique_ids = list(dict.fromkeys(item_ids))
    clip_vectors = [clip_by_id[item_id] for item_id in item_ids if item_id in clip_by_id]
    color_records = [color_by_id[item_id] for item_id in item_ids if item_id in color_by_id]
    metadata_records = [metadata[item_id] for item_id in item_ids if item_id in metadata]
    missing_clip_ids = sorted({item_id for item_id in unique_ids if item_id not in clip_by_id})
    missing_color_ids = sorted({item_id for item_id in unique_ids if item_id not in color_by_id})
    missing_metadata_ids = sorted({item_id for item_id in unique_ids if item_id not in metadata})

    record: dict[str, Any] = {
        "item_count": len(item_ids),
        "unique_item_count": len(unique_ids),
        "metadata_item_count": len(metadata_records),
        "metadata_coverage": len(metadata_records) / denominator,
        "clip_item_count": len(clip_vectors),
        "visual_feature_coverage": len(clip_vectors) / denominator,
        "visual_complete": len(clip_vectors) == denominator,
        "color_item_count": len(color_records),
        "color_feature_coverage": len(color_records) / denominator,
        "color_complete": len(color_records) == denominator,
        "missing_clip_item_ids": _json(missing_clip_ids),
        "missing_color_item_ids": _json(missing_color_ids),
        "missing_metadata_item_ids": _json(missing_metadata_ids),
    }

    if clip_vectors:
        mean_embedding = np.mean(np.stack(clip_vectors), axis=0)
        mean_norm = float(np.linalg.norm(mean_embedding))
        if mean_norm > 0:
            mean_embedding = mean_embedding / mean_norm
        for index, value in enumerate(mean_embedding):
            record[f"clip_mean_{index:03d}"] = float(value)
    else:
        for index in range(EMBEDDING_DIMENSION):
            record[f"clip_mean_{index:03d}"] = None

    pair_count, pair_mean, pair_min, pair_max = _pairwise_summary(clip_vectors)
    record.update(
        {
            "clip_pair_count": pair_count,
            "clip_cosine_mean": pair_mean,
            "clip_cosine_min": pair_min,
            "clip_cosine_max": pair_max,
        }
    )

    category_counts = Counter(
        str(item.get("semantic_category"))
        for item in metadata_records
        if item.get("semantic_category") in CATEGORIES
    )
    known_categories = sum(category_counts.values())
    record["category_diversity"] = len(category_counts)
    record["categorized_item_count"] = known_categories
    for category in CATEGORIES:
        count = category_counts[category]
        record[f"category_{category}_count"] = count
        record[f"category_{category}_proportion"] = count / denominator

    color_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for first, second in combinations(color_records, 2):
        color_pairs.append((first, second))
    compatibility_scores: list[float] = []
    color_distances: list[float] = []
    for first, second in color_pairs:
        first_hex = str(first["color_1_hex"])
        second_hex = str(second["color_1_hex"])
        compatibility_scores.append(
            float(
                calculate_color_compatibility(first_hex, second_hex)[
                    "compatibility_score"
                ]
            )
        )
        rgb_distance = float(np.linalg.norm(_color_rgb(first_hex) - _color_rgb(second_hex)))
        color_distances.append(rgb_distance / float(np.sqrt(3 * 255**2)))
    record["color_pair_count"] = len(color_pairs)
    record["color_compatibility_mean"] = (
        float(np.mean(compatibility_scores)) if compatibility_scores else None
    )
    record["color_distance_mean"] = (
        float(np.mean(color_distances)) if color_distances else None
    )
    return record


def _read_features() -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    int,
    list[str],
    int,
    set[str],
    set[str],
]:
    required_ids = set(
        _read_item_ids(DATASET_DIR / "required_images_manifest.csv")
    )
    clip_ids = _read_item_ids(CLIP_DIR / "clip_item_ids.csv")
    embeddings = np.load(
        CLIP_DIR / "clip_embeddings.npy", mmap_mode="r", allow_pickle=False
    )
    clip_summary = json.loads(
        (CLIP_DIR / "processing_summary.json").read_text(encoding="utf-8")
    )
    clip_validation = clip_summary.get("validation", {})
    if clip_validation.get("status") != "passed":
        raise RuntimeError("Full CLIP extraction validation did not pass")
    if embeddings.dtype != np.float32:
        raise ValueError(f"Full CLIP embeddings must be float32, got {embeddings.dtype}")
    clip_by_id = build_embedding_map(clip_ids, embeddings)
    if clip_validation.get("embedding_count") != len(clip_ids):
        raise ValueError("Full CLIP summary count does not match the item ID table")
    if clip_validation.get("embedding_shape") != list(embeddings.shape):
        raise ValueError("Full CLIP summary shape does not match the NumPy array")
    validate_embedding_values(embeddings)
    _validate_id_coverage("Full CLIP", clip_ids, required_ids)

    color_summary = json.loads(
        (COLOR_DIR / "processing_summary.json").read_text(encoding="utf-8")
    )
    color_validation = color_summary.get("validation", {})
    if color_validation.get("status") != "passed":
        raise RuntimeError("Full colour extraction validation did not pass")
    colors_frame = pd.read_csv(COLOR_DIR / "color_features.csv", dtype={"item_id": str})
    color_by_id = build_color_map(colors_frame)
    del colors_frame
    color_count = len(color_by_id)
    if color_validation.get("record_count") != color_count:
        raise ValueError("Full colour summary count does not match the feature table")
    _validate_id_coverage("Full colour", color_by_id.keys(), required_ids)
    del color_summary, color_validation

    metadata, metadata_count = _load_metadata(
        DATASET_DIR / "polyvore_item_metadata.json",
        required_ids,
    )

    image_dir = DATASET_DIR / "required_images"
    image_paths = [
        path.stem
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ] if image_dir.is_dir() else []
    if len(image_paths) != len(set(image_paths)):
        raise ValueError("Duplicate image IDs found in required_images")
    image_ids = set(image_paths)
    return (
        clip_by_id,
        color_by_id,
        metadata,
        metadata_count,
        clip_ids,
        color_count,
        required_ids,
        image_ids,
    )


def _make_item_rows(
    item_ids: set[str],
    clip_by_id: dict[str, np.ndarray],
    color_by_id: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    image_ids: set[str],
    clip_row_by_id: dict[str, int],
) -> Iterator[dict[str, Any]]:
    for item_id in sorted(item_ids):
        item_metadata = metadata.get(item_id, {})
        row: dict[str, Any] = {
            "item_id": item_id,
            "clip_present": item_id in clip_by_id,
            "clip_row": clip_row_by_id.get(item_id),
            "color_present": item_id in color_by_id,
            "metadata_present": item_id in metadata,
            "image_available": item_id in image_ids,
            "semantic_category": item_metadata.get("semantic_category"),
            "category_id": item_metadata.get("category_id"),
            "title": item_metadata.get("title"),
            "url_name": item_metadata.get("url_name"),
            "description": item_metadata.get("description"),
            "catgeories": item_metadata.get("catgeories"),
            "related": item_metadata.get("related"),
        }
        color_record = {
            field: None for field in COLOR_FIELDS
        }
        color_record.update(color_by_id.get(item_id, {}))
        row.update(color_record)
        yield row


def _iter_outfit_rows(
    outfits: list[dict[str, Any]],
    split: str,
    clip_by_id: dict[str, np.ndarray],
    color_by_id: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    outfit_ids: set[str],
    referenced_item_ids: set[str],
) -> Iterator[dict[str, Any]]:
    for outfit in outfits:
        set_id = str(outfit["set_id"])
        if set_id in outfit_ids:
            raise ValueError(f"Duplicate outfit ID found in {split} split: {set_id}")
        outfit_ids.add(set_id)
        item_ids = [str(item["item_id"]) for item in outfit.get("items", [])]
        referenced_item_ids.update(item_ids)
        features = aggregate_item_features(
            item_ids,
            clip_by_id,
            color_by_id,
            metadata,
        )
        yield {
            "split": split,
            "set_id": set_id,
            "item_ids": _json(item_ids),
            **features,
        }


def _iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            tokens = line.strip().split()
            if not tokens:
                continue
            label_raw = tokens[0] if tokens else ""
            try:
                label: int | None = int(label_raw)
                valid_label = label in (0, 1)
            except ValueError:
                label = None
                valid_label = False
            references = tokens[1:] if tokens else []
            is_valid = valid_label and len(references) >= 2
            reason = ""
            if not valid_label:
                reason = "missing_or_invalid_label"
            elif len(references) < 2:
                reason = "fewer_than_two_item_references"
            yield {
                "source_line_number": line_number,
                "label": label if valid_label else None,
                "label_raw": label_raw,
                "references": references,
                "record_valid": is_valid,
                "invalid_reason": reason,
            }


def _iter_compatibility_rows(
    split: str,
    source_records: Iterable[dict[str, Any]],
    reference_mapping: dict[str, str],
    clip_by_id: dict[str, np.ndarray],
    color_by_id: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    referenced_item_ids: set[str],
    stats: Counter[str],
    missing_item_counts: dict[str, Counter[str]],
    missing_references_sample: list[dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    for source_record in source_records:
        references = source_record["references"]
        mapped_item_ids = [
            reference_mapping[reference]
            for reference in references
            if reference in reference_mapping
        ]
        missing_references = [
            reference for reference in references if reference not in reference_mapping
        ]
        referenced_item_ids.update(mapped_item_ids)
        features = aggregate_item_features(
            mapped_item_ids,
            clip_by_id,
            color_by_id,
            metadata,
            reference_count=len(references),
        )
        stats.update(
            {
                "source_compatibility_record_count": 1,
                "processed_compatibility_record_count": 1,
                "invalid_compatibility_record_count": int(
                    not source_record["record_valid"]
                ),
                "positive_record_count": int(source_record["label"] == 1),
                "negative_record_count": int(source_record["label"] == 0),
                "compatibility_reference_count": len(references),
                "mapped_compatibility_reference_count": len(mapped_item_ids),
                "missing_compatibility_reference_count": len(missing_references),
                "compatibility_rows_with_complete_visual_features": int(
                    bool(features["visual_complete"])
                    and bool(source_record["record_valid"])
                ),
                "compatibility_rows_with_partial_visual_features": int(
                    0 < float(features["visual_feature_coverage"]) < 1
                ),
                "compatibility_rows_without_visual_features": int(
                    int(features["clip_item_count"]) == 0
                ),
            }
        )
        for feature in ("clip", "color", "metadata"):
            missing_item_counts[feature].update(
                json.loads(str(features[f"missing_{feature}_item_ids"]))
            )
        if missing_references and len(missing_references_sample) < 100:
            missing_references_sample.append(
                {
                    "source_line_number": source_record["source_line_number"],
                    "references": missing_references,
                }
            )

        yield {
            "split": split,
            "source_line_number": source_record["source_line_number"],
            "label": source_record["label"],
            "label_raw": source_record["label_raw"],
            "record_valid": source_record["record_valid"],
            "invalid_reason": source_record["invalid_reason"],
            "item_references": _json(references),
            "mapped_item_ids": _json(mapped_item_ids),
            "missing_references": _json(missing_references),
            "mapping_coverage": (
                len(mapped_item_ids) / len(references) if references else 0.0
            ),
            "mapped_reference_count": len(mapped_item_ids),
            "missing_reference_count": len(missing_references),
            **features,
        }


def _write_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    row_iterator = iter(rows)
    first_row = next(row_iterator, None)
    if first_row is None:
        raise ValueError(f"Refusing to write an empty feature table: {path.name}")
    columns = list(first_row)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerow(first_row)
        batch: list[dict[str, Any]] = []
        for row in row_iterator:
            if list(row) != columns:
                raise ValueError(f"Inconsistent row schema while writing {path.name}")
            batch.append(row)
            if len(batch) >= WRITE_BATCH_SIZE:
                writer.writerows(batch)
                batch.clear()
        if batch:
            writer.writerows(batch)


def _summary_from_counts(counts: Counter[str]) -> dict[str, Any]:
    return {
        "unique_missing_item_count": len(counts),
        "top_missing_item_ids": [
            {"item_id": item_id, "occurrences": count}
            for item_id, count in counts.most_common(100)
        ],
    }


def _validate_csv(path: Path, expected_rows: int, required_columns: set[str]) -> None:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Output CSV is empty: {path}")
        if len(header) != len(set(header)):
            raise ValueError(f"{path.name} has duplicate columns")
        missing_columns = required_columns - set(header)
        if missing_columns:
            raise ValueError(f"{path.name} missing columns: {sorted(missing_columns)}")
        actual_rows = sum(1 for _ in reader)
    if actual_rows != expected_rows:
        raise ValueError(
            f"{path.name} has {actual_rows} data rows; expected {expected_rows}"
        )


def _atomic_write_table(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        _write_rows(temporary_path, rows)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_clip_artifacts(
    output_dir: Path,
    source_embeddings_path: Path,
    item_ids: list[str],
) -> None:
    shutil.copyfile(source_embeddings_path, output_dir / "clip_embeddings.npy")
    _write_rows(
        output_dir / "clip_item_to_row.csv",
        (
            {"item_id": item_id, "row_index": row_index}
            for row_index, item_id in enumerate(item_ids)
        ),
    )


def _validate_clip_artifacts(output_dir: Path, expected_item_ids: list[str]) -> None:
    embeddings = np.load(
        output_dir / "clip_embeddings.npy", mmap_mode="r", allow_pickle=False
    )
    if embeddings.shape != (len(expected_item_ids), EMBEDDING_DIMENSION):
        raise ValueError("Integrated CLIP array has an unexpected shape")
    if embeddings.dtype != np.float32:
        raise ValueError("Integrated CLIP array is not float32")
    with (output_dir / "clip_item_to_row.csv").open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["item_id", "row_index"]:
            raise ValueError("Integrated CLIP row mapping has an unexpected schema")
        mapping_count = 0
        for row_index, row in enumerate(reader):
            if row_index >= len(expected_item_ids):
                raise ValueError("Integrated CLIP row mapping has extra rows")
            expected_id = expected_item_ids[row_index]
            if row["item_id"] != expected_id or row["row_index"] != str(row_index):
                raise ValueError(
                    "Integrated CLIP row mapping does not match the array order"
                )
            mapping_count += 1
    if mapping_count != len(expected_item_ids):
        raise ValueError("Integrated CLIP row mapping has an unexpected row count")


def build_integrated_features(
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    target_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    ensure_output_target_safe(target_dir)
    ensure_output_target_available(target_dir)
    if not target_dir.parent.is_dir():
        raise FileNotFoundError(
            f"Output parent directory does not exist: {target_dir.parent}"
        )
    (
        clip_by_id,
        color_by_id,
        metadata,
        metadata_count,
        clip_ids,
        color_count,
        required_ids,
        image_ids,
    ) = _read_features()
    clip_row_by_id = {item_id: index for index, item_id in enumerate(clip_ids)}

    staging_dir = Path(
        tempfile.mkdtemp(prefix=".integrated_v2.tmp-", dir=target_dir.parent)
    )
    split_results: dict[str, Any] = {}
    split_item_sets: dict[str, set[str]] = {}
    split_outfit_sets: dict[str, set[str]] = {}
    try:
        item_features_path = staging_dir / "item_features.csv"
        _atomic_write_table(
            item_features_path,
            _make_item_rows(
                required_ids,
                clip_by_id,
                color_by_id,
                metadata,
                image_ids,
                clip_row_by_id,
            ),
        )
        _validate_csv(
            item_features_path,
            len(required_ids),
            {
                "item_id",
                "clip_row",
                "clip_present",
                "color_present",
                "metadata_present",
            },
        )
        _write_clip_artifacts(
            staging_dir,
            CLIP_DIR / "clip_embeddings.npy",
            clip_ids,
        )

        for split in SPLITS:
            outfits = json.loads(
                (SPLIT_DATASET_DIR / f"{split}.json").read_text(encoding="utf-8")
            )
            reference_mapping = build_reference_mapping(outfits)
            if any(
                item_id not in required_ids
                for item_id in reference_mapping.values()
            ):
                raise ValueError(
                    f"{split} split contains item IDs outside the metadata retention set"
                )
            outfit_ids: set[str] = set()
            referenced_item_ids: set[str] = set()
            outfit_path = staging_dir / f"outfit_features_{split}.csv"
            compatibility_path = staging_dir / f"compatibility_features_{split}.csv"
            mapping_path = staging_dir / f"mapping_audit_{split}.csv"
            _atomic_write_table(
                mapping_path,
                (
                    {
                        "split": split,
                        "reference": reference,
                        "item_id": item_id,
                        "metadata_present": item_id in metadata,
                        "clip_present": item_id in clip_by_id,
                        "color_present": item_id in color_by_id,
                    }
                    for reference, item_id in reference_mapping.items()
                ),
            )
            _atomic_write_table(
                outfit_path,
                _iter_outfit_rows(
                    outfits,
                    split,
                    clip_by_id,
                    color_by_id,
                    metadata,
                    outfit_ids,
                    referenced_item_ids,
                ),
            )
            if len(outfit_ids) != len(outfits):
                raise ValueError(f"Outfit row count changed in {split} split")

            compatibility_stats: Counter[str] = Counter()
            missing_item_counts = {
                feature: Counter()
                for feature in ("clip", "color", "metadata")
            }
            missing_references_sample: list[dict[str, Any]] = []
            _atomic_write_table(
                compatibility_path,
                _iter_compatibility_rows(
                    split,
                    _iter_jsonl_records(
                        SPLIT_DATASET_DIR / f"compatibility_{split}.txt"
                    ),
                    reference_mapping,
                    clip_by_id,
                    color_by_id,
                    metadata,
                    referenced_item_ids,
                    compatibility_stats,
                    missing_item_counts,
                    missing_references_sample,
                ),
            )
            coverage_report = {
                "split": split,
                "source_outfit_count": len(outfits),
                "processed_outfit_count": len(outfit_ids),
                "source_compatibility_record_count": compatibility_stats[
                    "source_compatibility_record_count"
                ],
                "processed_compatibility_record_count": compatibility_stats[
                    "processed_compatibility_record_count"
                ],
                "invalid_compatibility_record_count": compatibility_stats[
                    "invalid_compatibility_record_count"
                ],
                "positive_record_count": compatibility_stats["positive_record_count"],
                "negative_record_count": compatibility_stats["negative_record_count"],
                "mapping_reference_count": len(reference_mapping),
                "compatibility_reference_count": compatibility_stats[
                    "compatibility_reference_count"
                ],
                "mapped_compatibility_reference_count": compatibility_stats[
                    "mapped_compatibility_reference_count"
                ],
                "missing_compatibility_reference_count": compatibility_stats[
                    "missing_compatibility_reference_count"
                ],
                "compatibility_rows_with_complete_visual_features": compatibility_stats[
                    "compatibility_rows_with_complete_visual_features"
                ],
                "compatibility_rows_with_partial_visual_features": compatibility_stats[
                    "compatibility_rows_with_partial_visual_features"
                ],
                "compatibility_rows_without_visual_features": compatibility_stats[
                    "compatibility_rows_without_visual_features"
                ],
                "clip_item_coverage": len(referenced_item_ids & set(clip_by_id)),
                "color_item_coverage": len(referenced_item_ids & set(color_by_id)),
                "metadata_item_coverage": len(referenced_item_ids & set(metadata)),
                "image_item_coverage": len(referenced_item_ids & image_ids),
                "clip_feature_coverage": (
                    len(referenced_item_ids & set(clip_by_id))
                    / max(len(referenced_item_ids), 1)
                ),
                "color_feature_coverage": (
                    len(referenced_item_ids & set(color_by_id))
                    / max(len(referenced_item_ids), 1)
                ),
                "metadata_feature_coverage": (
                    len(referenced_item_ids & set(metadata))
                    / max(len(referenced_item_ids), 1)
                ),
                "image_coverage": (
                    len(referenced_item_ids & image_ids)
                    / max(len(referenced_item_ids), 1)
                ),
                "missing_image_item_ids": _json(
                    sorted(referenced_item_ids - image_ids)
                ),
                "referenced_unique_item_count": len(referenced_item_ids),
                "missing_clip_items": _summary_from_counts(
                    missing_item_counts["clip"]
                ),
                "missing_color_items": _summary_from_counts(
                    missing_item_counts["color"]
                ),
                "missing_metadata_items": _summary_from_counts(
                    missing_item_counts["metadata"]
                ),
                "missing_references_sample": missing_references_sample,
            }
            (staging_dir / f"coverage_audit_{split}.json").write_text(
                json.dumps(coverage_report, indent=2, allow_nan=False),
                encoding="utf-8",
            )

            _validate_csv(
                outfit_path,
                len(outfits),
                {"split", "set_id", "item_ids", "visual_feature_coverage"},
            )
            _validate_csv(
                compatibility_path,
                compatibility_stats["processed_compatibility_record_count"],
                {
                    "split",
                    "source_line_number",
                    "label",
                    "item_references",
                    "mapped_item_ids",
                    "missing_references",
                    "visual_feature_coverage",
                    "clip_mean_000",
                },
            )
            _validate_csv(
                mapping_path,
                len(reference_mapping),
                {"split", "reference", "item_id", "clip_present", "color_present"},
            )

            split_results[split] = coverage_report
            split_item_sets[split] = referenced_item_ids
            split_outfit_sets[split] = outfit_ids

        overlap_report: dict[str, Any] = {}
        for first, second in combinations(SPLITS, 2):
            shared_items = split_item_sets[first] & split_item_sets[second]
            shared_outfits = split_outfit_sets[first] & split_outfit_sets[second]
            overlap_report[f"{first}_vs_{second}"] = {
                "shared_item_count": len(shared_items),
                "shared_item_ids_sample": sorted(shared_items)[:100],
                "shared_outfit_count": len(shared_outfits),
                "shared_outfit_ids_sample": sorted(shared_outfits)[:100],
            }
        (staging_dir / "cross_split_overlap_audit.json").write_text(
            json.dumps(overlap_report, indent=2),
            encoding="utf-8",
        )

        global_coverage = {
            "required_item_count": len(required_ids),
            "clip_item_count": len(clip_by_id),
            "clip_coverage": len(set(clip_by_id) & required_ids)
            / max(len(required_ids), 1),
            "color_item_count": len(color_by_id),
            "color_coverage": len(set(color_by_id) & required_ids)
            / max(len(required_ids), 1),
            "metadata_item_count": metadata_count,
            "metadata_coverage": len(set(metadata) & required_ids)
            / max(len(required_ids), 1),
            "missing_metadata_item_count": len(required_ids - set(metadata)),
            "missing_metadata_item_ids_sample": sorted(required_ids - set(metadata))[:100],
            "image_item_count": len(image_ids),
            "image_coverage": len(image_ids & required_ids)
            / max(len(required_ids), 1),
            "missing_image_item_count": len(required_ids - image_ids),
            "missing_image_item_ids_sample": sorted(required_ids - image_ids)[:100],
            "unexpected_image_item_count": len(image_ids - required_ids),
        }
        manifest = {
            "phase": "Phase 3 and Phase 4 feature preparation",
            "output_directory": str(target_dir),
            "source_files": [
                str(CLIP_DIR / "clip_embeddings.npy"),
                str(CLIP_DIR / "clip_item_ids.csv"),
                str(COLOR_DIR / "color_features.csv"),
                str(DATASET_DIR / "polyvore_item_metadata.json"),
                str(DATASET_DIR / "required_images_manifest.csv"),
                str(SPLIT_DATASET_DIR / "manifest.json"),
                *[
                    str(SPLIT_DATASET_DIR / f"{split}.json")
                    for split in SPLITS
                ],
                *[
                    str(SPLIT_DATASET_DIR / f"compatibility_{split}.txt")
                    for split in SPLITS
                ],
            ],
            "feature_definitions": {
                "clip_storage": "clip_embeddings.npy plus clip_item_to_row.csv",
                "clip_embedding_dtype": "float32",
                "clip_embedding_dimension": EMBEDDING_DIMENSION,
                "csv_write_batch_size": WRITE_BATCH_SIZE,
                "clip_outfit_columns": f"clip_mean_000..clip_mean_{EMBEDDING_DIMENSION - 1:03d}",
                "clip_mean": "L2-normalized arithmetic mean over available item embeddings",
                "clip_pairwise": "Cosine summary over all available pairs of item embeddings",
                "color_compatibility": (
                    "Existing calculate_color_compatibility over each item's "
                    "dominant color (cluster 1)"
                ),
                "color_distance": "Normalized Euclidean distance between dominant RGB colors",
                "labels": "Target column only; not used in feature calculations",
                "missing_visual_features": "Retained as explicit IDs and coverage indicators",
                "transforms_fit": [],
            },
            "input_counts": {
                "required_item_ids": len(required_ids),
                "clip_item_ids": len(clip_ids),
                "color_item_ids": color_count,
                "metadata_item_ids": metadata_count,
                "image_item_ids": len(image_ids),
            },
            "global_coverage": global_coverage,
            "split_counts": split_results,
            "cross_split_overlap": overlap_report,
            "notes": [
                "Original split sources were read only and were not modified.",
                "All feature joins use string item_id values.",
                "CLIP embeddings are stored as a float32 NumPy array; "
                "clip_item_to_row.csv and item_features.csv clip_row values map item IDs to rows.",
                "item_features.csv does not expand the CLIP vector into CSV columns.",
                "Feature CSV rows are generated and written in bounded batches.",
                "Train, validation, and test inputs are read from datasets/derived_v2; "
                "the original split files remain unchanged.",
                "Image coverage is measured from datasets/required_images.",
                "Missing metadata and image coverage are reported explicitly.",
                "No model was trained.",
            ],
        }
        (staging_dir / "build_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        _validate_csv(
            staging_dir / "item_features.csv",
            len(required_ids),
            {
                "item_id",
                "clip_row",
                "clip_present",
                "color_present",
                "metadata_present",
            },
        )
        _validate_clip_artifacts(staging_dir, clip_ids)

        ensure_output_target_available(target_dir)
        staging_dir.rename(target_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    print(json.dumps(split_results, indent=2))
    print(f"Integrated datasets written to {target_dir}")
    return split_results
