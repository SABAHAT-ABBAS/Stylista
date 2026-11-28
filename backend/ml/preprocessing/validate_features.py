import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError


ML_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ML_DIR / "datasets"
FEATURES_DIR = ML_DIR / "features"
IMAGE_DIR = DATASET_DIR / "images"
DIAGNOSTICS_DIR = FEATURES_DIR / "phase3_diagnostics_v1"
EMBEDDING_DIMENSION = 512
EXPECTED_COLOR_COUNT = 5
HEX_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")
MIN_IMAGE_DIMENSION = 16
MAX_ASPECT_RATIO = 5.0
NORMALIZATION_TOLERANCE = 1e-3


def _check(name: str, passed: bool, details: str) -> dict[str, object]:
    return {"name": name, "status": "passed" if passed else "failed", "details": details}


def validate_embeddings() -> tuple[
    list[dict[str, object]], list[str], list[str], np.ndarray
]:
    embeddings_path = FEATURES_DIR / "clip_embeddings.npy"
    ids_path = FEATURES_DIR / "clip_item_ids.csv"
    checks: list[dict[str, object]] = []
    if not embeddings_path.is_file() or not ids_path.is_file():
        missing = [
            str(path)
            for path in (embeddings_path, ids_path)
            if not path.is_file()
        ]
        raise FileNotFoundError("Required CLIP input(s) missing: " + ", ".join(missing))

    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
    clip_ids_frame = pd.read_csv(ids_path, dtype={"item_id": str})
    if "item_id" not in clip_ids_frame.columns:
        raise ValueError(f"CLIP item ID file has no item_id column: {ids_path}")
    clip_ids = clip_ids_frame["item_id"].fillna("").str.strip().tolist()

    checks.append(
        _check(
            "embedding_shape",
            embeddings.ndim == 2 and embeddings.shape[1] == EMBEDDING_DIMENSION,
            f"shape={embeddings.shape}; expected (N, {EMBEDDING_DIMENSION})",
        )
    )
    checks.append(
        _check(
            "embedding_dtype",
            embeddings.dtype == np.float32,
            f"dtype={embeddings.dtype}; expected float32",
        )
    )
    checks.append(
        _check(
            "embedding_finite",
            bool(np.isfinite(embeddings).all()),
            f"NaN={int(np.isnan(embeddings).sum())}; "
            f"infinite={int(np.isinf(embeddings).sum())}",
        )
    )
    checks.append(
        _check(
            "embedding_id_row_alignment",
            len(clip_ids) == embeddings.shape[0],
            f"embedding_rows={embeddings.shape[0]}; item_id_rows={len(clip_ids)}",
        )
    )
    duplicate_count = len(clip_ids) - len(set(clip_ids))
    checks.append(
        _check("clip_ids_unique", duplicate_count == 0, f"duplicate_rows={duplicate_count}")
    )

    manifest_path = IMAGE_DIR / "extracted_item_ids.txt"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Image item ID manifest not found: {manifest_path}")
    manifest_ids = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checks.append(
        _check(
            "image_manifest_ids_unique",
            len(manifest_ids) == len(set(manifest_ids)),
            f"duplicate_rows={len(manifest_ids) - len(set(manifest_ids))}",
        )
    )
    manifest_iterator = iter(manifest_ids)
    follows_manifest_order = all(
        any(manifest_id == item_id for manifest_id in manifest_iterator)
        for item_id in clip_ids
    )
    checks.append(
        _check(
            "clip_id_manifest_alignment",
            follows_manifest_order,
            f"embedding_ids={len(clip_ids)}; manifest_ids={len(manifest_ids)}",
        )
    )
    missing_embedding_ids = sorted(set(manifest_ids) - set(clip_ids))

    norms = np.linalg.norm(np.asarray(embeddings), axis=1)
    invalid_norms = int(
        (~np.isfinite(norms) | (np.abs(norms - 1.0) > NORMALIZATION_TOLERANCE)).sum()
    )
    checks.append(
        _check(
            "embedding_l2_normalization",
            invalid_norms == 0,
            f"rows_outside_1_plus_minus_{NORMALIZATION_TOLERANCE}={invalid_norms}",
        )
    )

    image_ids = {
        path.stem
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    missing_image_ids = sorted(set(clip_ids) - image_ids)
    checks.append(
        _check(
            "clip_ids_have_images",
            not missing_image_ids,
            f"missing_image_count={len(missing_image_ids)}",
        )
    )
    return checks, missing_image_ids, missing_embedding_ids, embeddings


def validate_colors(clip_ids: set[str]) -> tuple[list[dict[str, object]], dict[str, object]]:
    color_path = FEATURES_DIR / "color_features.csv"
    colors = pd.read_csv(color_path, dtype={"item_id": str})
    required_columns = ["item_id"]
    for index in range(1, EXPECTED_COLOR_COUNT + 1):
        required_columns.extend(
            [
                f"color_{index}_name",
                f"color_{index}_hex",
                f"color_{index}_percentage",
                f"color_{index}_hue",
                f"color_{index}_saturation",
                f"color_{index}_value",
            ]
        )
    missing_columns = sorted(set(required_columns) - set(colors.columns))
    checks = [
        _check(
            "color_required_columns",
            not missing_columns,
            "missing_columns=" + json.dumps(missing_columns),
        )
    ]
    if missing_columns:
        return checks, {
            "missing_color_item_ids": sorted(clip_ids),
            "color_only_item_ids": [],
            "missing_values": {},
            "invalid_rgb_hex_hsv_rows": [],
            "invalid_percentage_rows": [],
            "percentage_sum_rows": [],
        }

    color_ids = colors["item_id"].fillna("").str.strip()
    duplicate_count = int(color_ids.duplicated(keep=False).sum())
    checks.append(
        _check("color_ids_unique", duplicate_count == 0, f"duplicate_rows={duplicate_count}")
    )

    missing_values = {
        column: int(count)
        for column, count in colors[required_columns].isna().sum().items()
        if count
    }
    checks.append(
        _check(
            "color_missing_values",
            not missing_values,
            "missing_values=" + json.dumps(missing_values, sort_keys=True),
        )
    )

    invalid_rgb_hex_hsv_rows: list[int] = []
    invalid_percentage_rows: list[int] = []
    percentage_sum_rows: list[dict[str, object]] = []
    for row_index, row in colors.iterrows():
        percentages: list[float] = []
        invalid_color = False
        invalid_percentage = False
        for index in range(1, EXPECTED_COLOR_COUNT + 1):
            hex_value = str(row[f"color_{index}_hex"])
            if not HEX_PATTERN.fullmatch(hex_value):
                invalid_color = True
            else:
                try:
                    int(hex_value[1:], 16)
                except ValueError:
                    invalid_color = True

            try:
                hue = float(row[f"color_{index}_hue"])
                saturation = float(row[f"color_{index}_saturation"])
                value = float(row[f"color_{index}_value"])
                if (
                    not math.isfinite(hue)
                    or not 0 <= hue <= 360
                    or not math.isfinite(saturation)
                    or not 0 <= saturation <= 100
                    or not math.isfinite(value)
                    or not 0 <= value <= 100
                ):
                    invalid_color = True
            except (TypeError, ValueError):
                invalid_color = True

            try:
                percentage = float(row[f"color_{index}_percentage"])
                percentages.append(percentage)
                if not math.isfinite(percentage) or not 0 <= percentage <= 100:
                    invalid_percentage = True
            except (TypeError, ValueError):
                invalid_percentage = True

        if invalid_color:
            invalid_rgb_hex_hsv_rows.append(int(row_index) + 2)
        if invalid_percentage:
            invalid_percentage_rows.append(int(row_index) + 2)
        if len(percentages) == EXPECTED_COLOR_COUNT:
            total_percentage = sum(percentages)
            if not math.isclose(total_percentage, 100.0, abs_tol=1.0):
                percentage_sum_rows.append(
                    {
                        "csv_row": int(row_index) + 2,
                        "item_id": str(row["item_id"]),
                        "sum": total_percentage,
                    }
                )

    checks.append(
        _check(
            "color_hex_hsv_values",
            not invalid_rgb_hex_hsv_rows,
            f"invalid_rows={len(invalid_rgb_hex_hsv_rows)}",
        )
    )
    checks.append(
        _check(
            "color_percentages_valid",
            not invalid_percentage_rows,
            f"invalid_rows={len(invalid_percentage_rows)}",
        )
    )
    checks.append(
        _check(
            "color_percentage_sums",
            not percentage_sum_rows,
            f"rows_not_approximately_100={len(percentage_sum_rows)}",
        )
    )

    color_id_set = set(color_ids) - {""}
    missing_color_ids = sorted(clip_ids - color_id_set)
    color_only_ids = sorted(color_id_set - clip_ids)
    checks.append(
        _check(
            "color_clip_id_coverage",
            not missing_color_ids and not color_only_ids,
            f"missing_color_ids={len(missing_color_ids)}; "
            f"color_only_ids={len(color_only_ids)}",
        )
    )
    return checks, {
        "missing_color_item_ids": missing_color_ids,
        "color_only_item_ids": color_only_ids,
        "missing_values": missing_values,
        "invalid_rgb_hex_hsv_rows": invalid_rgb_hex_hsv_rows,
        "invalid_percentage_rows": invalid_percentage_rows,
        "percentage_sum_rows": percentage_sum_rows,
    }


def inspect_images() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    details: list[dict[str, object]] = []
    issues: list[dict[str, object]] = []
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    for path in image_paths:
        record: dict[str, object] = {
            "item_id": path.stem,
            "file": path.name,
            "bytes": path.stat().st_size,
            "width": None,
            "height": None,
            "aspect_ratio": None,
            "status": "ok",
            "issues": "",
        }
        found_issues: list[str] = []
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                record["width"] = width
                record["height"] = height
                if width <= 0 or height <= 0:
                    found_issues.append("invalid_dimensions")
                else:
                    ratio = width / height
                    record["aspect_ratio"] = round(ratio, 4)
                    if min(width, height) < MIN_IMAGE_DIMENSION:
                        found_issues.append("extremely_small")
                    if ratio > MAX_ASPECT_RATIO or ratio < 1 / MAX_ASPECT_RATIO:
                        found_issues.append("unusual_aspect_ratio")
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            found_issues.append("unreadable_or_corrupt")
            record["error"] = str(error)

        if found_issues:
            record["status"] = "issue"
            record["issues"] = ";".join(found_issues)
            issues.append(record.copy())
        details.append(record)
    return details, issues


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0]) if rows else ["item_id", "status", "details"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if DIAGNOSTICS_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostics: {DIAGNOSTICS_DIR}")
    DIAGNOSTICS_DIR.mkdir(parents=True)

    (
        embedding_checks,
        missing_image_ids,
        missing_embedding_ids,
        embeddings,
    ) = validate_embeddings()
    clip_ids_frame = pd.read_csv(FEATURES_DIR / "clip_item_ids.csv", dtype={"item_id": str})
    clip_ids = set(clip_ids_frame["item_id"].fillna("").str.strip()) - {""}
    color_checks, color_details = validate_colors(clip_ids)
    image_details, image_issues = inspect_images()

    checks = embedding_checks + color_checks
    checks.extend(
        [
            _check(
                "image_files_readable",
                not any("unreadable_or_corrupt" in str(row["issues"]) for row in image_issues),
                f"image_count={len(image_details)}; "
                f"unreadable_or_corrupt={sum('unreadable_or_corrupt' in str(row['issues']) for row in image_issues)}",
            ),
            _check(
                "image_dimensions_and_quality",
                not any(
                    any(flag in str(row["issues"]) for flag in ("invalid_dimensions", "extremely_small"))
                    for row in image_issues
                ),
                f"images_with_quality_flags={len(image_issues)}",
            ),
        ]
    )
    image_ids = {str(row["item_id"]) for row in image_details}
    color_ids_frame = pd.read_csv(FEATURES_DIR / "color_features.csv", dtype={"item_id": str})
    color_ids = set(color_ids_frame["item_id"].fillna("").str.strip()) - {""}
    metadata = json.loads(
        (DATASET_DIR / "polyvore_item_metadata.json").read_text(encoding="utf-8")
    )
    coverage = {
        "clip_items": len(clip_ids),
        "color_items": len(color_ids),
        "available_image_items": len(image_ids),
        "metadata_items": len(metadata),
        "clip_ids_with_images": len(clip_ids & image_ids),
        "clip_ids_with_color_features": len(clip_ids & color_ids),
        "clip_coverage_of_metadata": len(clip_ids) / max(1, len(metadata)),
    }
    _write_csv(DIAGNOSTICS_DIR / "image_quality.csv", image_details)
    _write_csv(
        DIAGNOSTICS_DIR / "missing_ids.csv",
        [
            {"source": "clip_embedding", "item_id": item_id, "reason": "image_missing"}
            for item_id in missing_image_ids
        ]
        + [
            {
                "source": "clip_embedding",
                "item_id": item_id,
                "reason": "manifest_item_without_embedding",
            }
            for item_id in missing_embedding_ids
        ]
        + [
            {"source": "color_features", "item_id": item_id, "reason": "no_color_row"}
            for item_id in color_details["missing_color_item_ids"]
        ]
        + [
            {"source": "color_features", "item_id": item_id, "reason": "no_clip_row"}
            for item_id in color_details["color_only_item_ids"]
        ],
    )
    report = {
        "status": "passed" if all(check["status"] == "passed" for check in checks) else "failed",
        "checks": checks,
        "coverage": coverage,
        "color_details": color_details,
        "image_issue_count": len(image_issues),
        "image_issues": image_issues,
        "attention": [
            "Visual features cover only a small fraction of metadata items; missing visual features remain explicit."
        ],
    }
    (DIAGNOSTICS_DIR / "validation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "checks": checks, "coverage": coverage}, indent=2))
    if report["status"] != "passed":
        raise RuntimeError(f"Phase 3 validation failed; see {DIAGNOSTICS_DIR}")


if __name__ == "__main__":
    main()
