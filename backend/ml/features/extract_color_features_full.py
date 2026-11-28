import argparse
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ML_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ML_DIR / "datasets"
IMAGE_DIR = DATASET_DIR / "required_images"
MANIFEST_PATH = DATASET_DIR / "required_images_manifest.csv"
OUTPUT_DIR = ML_DIR / "features" / "color_full_v2"
NUMBER_OF_COLORS = 5
DEFAULT_BENCHMARK_LIMIT = 100
DEFAULT_CHECKPOINT_INTERVAL = 1000
PROGRESS_INTERVAL = 100

sys.path.insert(0, str(ML_DIR))
from preprocessing.extract_colors import (  # noqa: E402
    KMEANS_MAX_ITER,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    MAX_IMAGE_SIZE,
    MAX_KMEANS_PIXELS,
    extract_dominant_colors,
)


COLOR_FIELDS = tuple(
    field
    for index in range(1, NUMBER_OF_COLORS + 1)
    for field in (
        f"color_{index}_name",
        f"color_{index}_hex",
        f"color_{index}_percentage",
        f"color_{index}_hue",
        f"color_{index}_saturation",
        f"color_{index}_value",
    )
)
CSV_FIELDS = ("item_id", *COLOR_FIELDS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_CHECKPOINT_INTERVAL,
        help="Number of pending IDs between durable checkpoints.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Benchmark sample size; only valid together with --benchmark.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=f"Process a bounded sample (default {DEFAULT_BENCHMARK_LIMIT} items).",
    )
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.limit is not None and not args.benchmark:
        parser.error("--limit can only be used with --benchmark")
    return args


def load_ids(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "item_id" not in reader.fieldnames:
            raise ValueError(f"Item ID column not found in {path}")
        return [
            row["item_id"].strip()
            for row in reader
            if row["item_id"] and row["item_id"].strip()
        ]


def load_existing(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        return [], []
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Unexpected colour feature schema in {path}")
        records = [row for row in reader if row.get("item_id", "").strip()]
    ids = [row["item_id"].strip() for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate item IDs in existing colour features: {path}")
    return ids, records


def load_failures(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != ("item_id", "error"):
            raise ValueError(f"Unexpected failed-item schema in {path}")
        return {
            row["item_id"].strip(): {
                "item_id": row["item_id"].strip(),
                "error": row["error"],
            }
            for row in reader
            if row.get("item_id", "").strip()
        }


def make_record(item_id: str, colors: list[dict]) -> dict:
    if len(colors) != NUMBER_OF_COLORS:
        raise ValueError(
            f"Expected {NUMBER_OF_COLORS} colours for item {item_id}, got {len(colors)}"
        )
    record = {"item_id": item_id}
    for index, color in enumerate(colors, start=1):
        record[f"color_{index}_name"] = color["name"]
        record[f"color_{index}_hex"] = color["hex"]
        record[f"color_{index}_percentage"] = color["percentage"]
        record[f"color_{index}_hue"] = color["hsv"]["hue"]
        record[f"color_{index}_saturation"] = color["hsv"]["saturation"]
        record[f"color_{index}_value"] = color["hsv"]["value"]
    return record


def atomic_write_csv(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: list[dict],
) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_write_records(path: Path, records: list[dict]) -> None:
    atomic_write_csv(path, CSV_FIELDS, records)


def validate(records: list[dict], expected_ids: set[str]) -> dict:
    ids = [str(record["item_id"]).strip() for record in records]
    invalid_rows = []
    percentage_sum_errors = []
    for record in records:
        percentages = []
        valid_row = True
        for index in range(1, NUMBER_OF_COLORS + 1):
            hex_value = str(record.get(f"color_{index}_hex", ""))
            try:
                if len(hex_value) != 7 or not hex_value.startswith("#"):
                    raise ValueError("Invalid HEX format")
                int(hex_value[1:], 16)
            except ValueError:
                valid_row = False

            try:
                percentage = float(record[f"color_{index}_percentage"])
                hue = float(record[f"color_{index}_hue"])
                saturation = float(record[f"color_{index}_saturation"])
                value = float(record[f"color_{index}_value"])
                if not np.isfinite([percentage, hue, saturation, value]).all():
                    valid_row = False
                if not (0 <= percentage <= 100):
                    valid_row = False
                if not (0 <= hue <= 360 and 0 <= saturation <= 100 and 0 <= value <= 100):
                    valid_row = False
                percentages.append(percentage)
            except (KeyError, TypeError, ValueError):
                valid_row = False
        if len(percentages) != NUMBER_OF_COLORS or not 99.0 <= sum(percentages) <= 101.0:
            percentage_sum_errors.append(str(record.get("item_id", "")))
            valid_row = False
        if not valid_row:
            invalid_rows.append(str(record.get("item_id", "")))

    duplicates = len(ids) - len(set(ids))
    missing_ids = expected_ids - set(ids)
    unexpected_ids = set(ids) - expected_ids
    passed = not (
        duplicates
        or missing_ids
        or unexpected_ids
        or invalid_rows
        or percentage_sum_errors
    )
    return {
        "status": "passed" if passed else "failed",
        "record_count": len(records),
        "duplicate_item_ids": duplicates,
        "missing_expected_item_ids": len(missing_ids),
        "unexpected_item_ids": len(unexpected_ids),
        "invalid_colour_rows": len(invalid_rows),
        "percentage_sum_error_ids": percentage_sum_errors[:25],
        "invalid_colour_rows_sample": invalid_rows[:25],
    }


def extraction_method() -> dict:
    return {
        "algorithm": "sklearn.cluster.KMeans",
        "number_of_colors": NUMBER_OF_COLORS,
        "sample_max_pixels": MAX_KMEANS_PIXELS,
        "random_state": KMEANS_RANDOM_STATE,
        "n_init": KMEANS_N_INIT,
        "max_iter": KMEANS_MAX_ITER,
        "max_image_dimensions": list(MAX_IMAGE_SIZE),
        "fit_on_sample_only": True,
        "predict_on_all_resized_image_pixels": True,
        "small_unique_colour_strategy": (
            "Use unique RGB colours with exact pixel counts and zero-percentage "
            "padding when fewer than five unique colours exist."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    required_ids = set(load_ids(MANIFEST_PATH))
    existing_ids, records = load_existing(OUTPUT_DIR / "color_features.csv")
    unexpected_existing_ids = set(existing_ids) - required_ids
    if unexpected_existing_ids:
        raise ValueError(
            "Existing v2 checkpoint contains IDs outside the required manifest: "
            f"{sorted(unexpected_existing_ids)[:10]}"
        )

    record_by_id = {
        str(record["item_id"]).strip(): record
        for record in records
    }
    failures_by_id = load_failures(OUTPUT_DIR / "failed_items.csv")
    failures_by_id = {
        item_id: failure
        for item_id, failure in failures_by_id.items()
        if item_id in required_ids and item_id not in record_by_id
    }
    pending = sorted(
        required_ids - set(record_by_id),
        key=lambda value: (len(value), value),
    )
    effective_limit = (
        args.limit if args.limit is not None else DEFAULT_BENCHMARK_LIMIT
    ) if args.benchmark else None
    if effective_limit is not None:
        pending = pending[:effective_limit]

    started = time.monotonic()
    attempts_this_run = 0
    successes_this_run = 0
    manifest_path = OUTPUT_DIR / "processing_manifest.json"
    records_path = OUTPUT_DIR / "color_features.csv"
    failures_path = OUTPUT_DIR / "failed_items.csv"
    summary_path = OUTPUT_DIR / "processing_summary.json"
    run_mode = "benchmark" if args.benchmark else "full"

    print(
        f"Starting {run_mode} colour extraction: {len(pending)} pending IDs; "
        f"{len(record_by_id)} existing v2 records."
    )

    for item_id in pending:
        attempts_this_run += 1
        try:
            colors = extract_dominant_colors(
                str(IMAGE_DIR / f"{item_id}.jpg"),
                number_of_colors=NUMBER_OF_COLORS,
            )
            record_by_id[item_id] = make_record(item_id, colors)
            failures_by_id.pop(item_id, None)
            successes_this_run += 1
        except Exception as error:
            failures_by_id[item_id] = {
                "item_id": item_id,
                "error": f"{type(error).__name__}: {error}",
            }

        elapsed = time.monotonic() - started
        if attempts_this_run % PROGRESS_INTERVAL == 0:
            rate = attempts_this_run / elapsed if elapsed else 0.0
            print(
                f"Progress: {attempts_this_run}/{len(pending)} attempted; "
                f"{successes_this_run} successful this run; "
                f"{len(record_by_id)} total records; "
                f"{elapsed:.1f}s elapsed ({rate:.2f} items/s)."
            )

        should_checkpoint = (
            attempts_this_run % args.batch_size == 0
            or attempts_this_run == len(pending)
        )
        if should_checkpoint:
            ordered_records = [
                record_by_id[key]
                for key in sorted(record_by_id, key=lambda value: (len(value), value))
            ]
            atomic_write_records(records_path, ordered_records)
            atomic_write_csv(
                failures_path,
                ("item_id", "error"),
                [failures_by_id[key] for key in sorted(failures_by_id)],
            )
            progress = {
                "run_mode": run_mode,
                "benchmark_limit": effective_limit,
                "pending_at_start": len(pending),
                "processed_pending_this_run": attempts_this_run,
                "successful_this_run": successes_this_run,
                "total_record_count": len(record_by_id),
                "remaining_required_count": len(required_ids - set(record_by_id)),
                "failed_item_count": len(failures_by_id),
                "elapsed_seconds": elapsed,
            }
            atomic_write_json(manifest_path, progress)

    ordered_records = [
        record_by_id[key]
        for key in sorted(record_by_id, key=lambda value: (len(value), value))
    ]
    expected_ids = set(record_by_id) if args.benchmark else required_ids
    validation = validate(ordered_records, expected_ids)
    elapsed = time.monotonic() - started
    summary = {
        "run_mode": run_mode,
        "benchmark": args.benchmark,
        "benchmark_limit": effective_limit,
        "extraction_method": extraction_method(),
        "checkpoint_interval": args.batch_size,
        "pending_at_start": len(pending),
        "processed_attempts_this_run": attempts_this_run,
        "successful_this_run": successes_this_run,
        "total_record_count": len(ordered_records),
        "remaining_required_count": len(required_ids - set(record_by_id)),
        "failed_item_count": len(failures_by_id),
        "elapsed_seconds": elapsed,
        "validation": validation,
    }
    if not pending:
        atomic_write_records(records_path, ordered_records)
        atomic_write_csv(
            failures_path,
            ("item_id", "error"),
            [failures_by_id[key] for key in sorted(failures_by_id)],
        )
        atomic_write_json(
            manifest_path,
            {
                "run_mode": run_mode,
                "benchmark_limit": effective_limit,
                "pending_at_start": 0,
                "processed_pending_this_run": 0,
                "successful_this_run": 0,
                "total_record_count": len(record_by_id),
                "remaining_required_count": len(required_ids - set(record_by_id)),
                "failed_item_count": len(failures_by_id),
                "elapsed_seconds": elapsed,
            },
        )
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
