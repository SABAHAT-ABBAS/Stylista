import argparse
from collections import Counter
import csv
import hashlib
import json
import os
import tempfile
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError


ML_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ML_DIR / "datasets"
SOURCE_IMAGE_DIR = DATASET_DIR / "images"
OUTPUT_DIR = DATASET_DIR / "required_images"
ARCHIVE_PATH = Path(r"C:\PolyvoreImages\images.zip")
MANIFEST_PATH = DATASET_DIR / "required_images_manifest.csv"
SUMMARY_PATH = DATASET_DIR / "required_images_summary.json"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CHUNK_SIZE = 1024 * 1024
MANIFEST_FIELDS = (
    "item_id",
    "archive_path",
    "extracted_path",
    "extraction_status",
    "file_size_bytes",
    "image_width",
    "image_height",
    "error_message",
)
PIPELINE_ID = "stylista-required-polyvore-images-v1"


def load_required_ids(dataset_dir: Path = DATASET_DIR) -> set[str]:
    required_ids: set[str] = set()
    for split in SPLITS:
        split_path = dataset_dir / f"{split}.json"
        outfits = json.loads(split_path.read_text(encoding="utf-8"))
        for outfit in outfits:
            for item in outfit.get("items", []):
                item_id = str(item["item_id"]).strip()
                if not item_id or not item_id.isdecimal():
                    raise ValueError(f"Invalid Polyvore item ID {item_id!r} in {split_path}")
                required_ids.add(item_id)
    if not required_ids:
        raise ValueError("No item IDs found in the train/valid/test split files")
    return required_ids


def _safe_archive_member(member_name: str) -> tuple[str, str] | None:
    normalized_name = member_name.replace("\\", "/")
    pure_path = PurePosixPath(normalized_name)
    if (
        pure_path.is_absolute()
        or any(part in {"", ".", ".."} for part in pure_path.parts)
        or len(pure_path.parts) != 2
        or pure_path.parts[0] != "images"
        or normalized_name.startswith("__MACOSX/")
    ):
        return None
    basename = pure_path.name
    suffix = Path(basename).suffix.lower()
    item_id = Path(basename).stem
    if suffix not in IMAGE_EXTENSIONS or not item_id.isdecimal():
        return None
    return item_id, normalized_name


def build_archive_index(
    archive: zipfile.ZipFile, required_ids: set[str]
) -> tuple[dict[str, zipfile.ZipInfo], dict[str, list[str]]]:
    matches: dict[str, zipfile.ZipInfo] = {}
    duplicate_members: dict[str, list[str]] = defaultdict(list)
    for info in archive.infolist():
        if info.is_dir():
            continue
        parsed_member = _safe_archive_member(info.filename)
        if parsed_member is None:
            continue
        item_id, archive_path = parsed_member
        if item_id not in required_ids:
            continue
        if item_id in matches:
            duplicate_members[item_id].extend(
                [matches[item_id].filename, archive_path]
            )
            continue
        matches[item_id] = info
    for item_id, paths in duplicate_members.items():
        duplicate_members[item_id] = sorted(set(paths))
    return matches, dict(duplicate_members)


def _image_info(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    return width, height


def _is_valid_image(path: Path) -> tuple[bool, int | None, int | None, str]:
    try:
        width, height = _image_info(path)
        return True, width, height, ""
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        return False, None, None, str(error)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def hash_source_images(source_dir: Path = SOURCE_IMAGE_DIR) -> dict[str, str]:
    if not source_dir.is_dir():
        return {}
    return {
        path.name: _sha256(path)
        for path in sorted(source_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def _manifest_rows(
    required_ids: set[str],
    archive_matches: dict[str, zipfile.ZipInfo],
    duplicate_members: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for item_id in sorted(required_ids, key=lambda value: (len(value), value)):
        info = archive_matches.get(item_id)
        status = "pending"
        error_message = ""
        if item_id in duplicate_members:
            status = "failed"
            error_message = "Duplicate archive members: " + ";".join(
                duplicate_members[item_id]
            )
        elif info is None:
            status = "missing_archive"
            error_message = "No safe images/<item_id> image member found in archive"
        rows[item_id] = {
            "item_id": item_id,
            "archive_path": info.filename if info is not None else "",
            "extracted_path": "",
            "extraction_status": status,
            "file_size_bytes": "",
            "image_width": "",
            "image_height": "",
            "error_message": error_message,
        }
    return rows


def _read_resume_manifest(
    path: Path, expected_ids: set[str]
) -> dict[str, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError(f"Existing manifest has an unexpected schema: {path}")
        rows: dict[str, dict[str, Any]] = {}
        for row in reader:
            item_id = row["item_id"]
            if item_id in rows:
                raise ValueError(f"Duplicate item ID in existing manifest: {item_id}")
            rows[item_id] = row
    if set(rows) != expected_ids:
        raise ValueError(
            "Existing manifest IDs do not match current split IDs; "
            "refusing to resume with a different dataset"
        )
    return rows


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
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


def _write_archive_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
) -> tuple[int, int, int]:
    temporary_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.stem}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        byte_count = 0
        with os.fdopen(temporary_descriptor, "wb") as target:
            with archive.open(info, "r") as source:
                while chunk := source.read(CHUNK_SIZE):
                    target.write(chunk)
                    byte_count += len(chunk)
            target.flush()
            os.fsync(target.fileno())
        if byte_count != info.file_size:
            raise OSError(
                f"Archive member size mismatch: read {byte_count}, expected {info.file_size}"
            )
        width, height = _image_info(temporary_path)
        try:
            os.link(temporary_path, destination)
        except FileExistsError:
            raise
        return byte_count, width, height
    finally:
        temporary_path.unlink(missing_ok=True)


def _relative_output_path(path: Path) -> str:
    return str(path.relative_to(DATASET_DIR))


def _summary_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row["extraction_status"])] += 1
    return dict(sorted(counts.items()))


def _write_summary(
    rows: list[dict[str, Any]],
    source_hashes_before: dict[str, str],
    source_hashes_after: dict[str, str],
    *,
    dry_run: bool,
    limit: int | None,
    archive_path: Path,
    archive_image_count: int,
    duplicate_members: dict[str, list[str]],
    estimate_bytes: int,
) -> dict[str, Any]:
    source_changes = sorted(
        name
        for name in set(source_hashes_before) | set(source_hashes_after)
        if source_hashes_before.get(name) != source_hashes_after.get(name)
    )
    extracted_count = sum(row["extraction_status"] == "extracted" for row in rows)
    valid_count = sum(
        row["extraction_status"] in {"extracted", "already_exists"} for row in rows
    )
    payload: dict[str, Any] = {
        "pipeline_id": PIPELINE_ID,
        "archive_path": str(archive_path),
        "dry_run": dry_run,
        "limit": limit,
        "required_item_count": len(rows),
        "archive_image_member_count": archive_image_count,
        "matching_required_archive_image_count": len(rows)
        - sum(row["extraction_status"] == "missing_archive" for row in rows),
        "duplicate_required_item_archive_count": len(duplicate_members),
        "duplicate_required_item_archive_ids": duplicate_members,
        "extracted_count_this_run": extracted_count,
        "valid_image_count": valid_count,
        "status_counts": _summary_counts(rows),
        "missing_or_failed_count": sum(
            row["extraction_status"] in {"failed", "missing_archive", "existing_invalid"}
            for row in rows
        ),
        "pending_count": sum(
            row["extraction_status"] in {"pending", "not_selected"} for row in rows
        ),
        "all_required_images_valid": valid_count == len(rows),
        "estimated_uncompressed_bytes": estimate_bytes,
        "source_image_count_before": len(source_hashes_before),
        "source_image_count_after": len(source_hashes_after),
        "source_images_unchanged": not source_changes,
        "source_image_changes": source_changes,
        "outputs": {
            "image_directory": str(OUTPUT_DIR),
            "manifest": str(MANIFEST_PATH),
        },
    }
    if not dry_run:
        _atomic_write_json(SUMMARY_PATH, payload)
    return payload


def run_pipeline(
    *,
    dry_run: bool = False,
    limit: int | None = None,
    resume: bool = False,
    archive_path: Path = ARCHIVE_PATH,
    dataset_dir: Path = DATASET_DIR,
) -> dict[str, Any]:
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if not archive_path.is_file():
        raise FileNotFoundError(f"Image archive not found: {archive_path}")
    if dataset_dir != DATASET_DIR:
        raise ValueError("Custom dataset directories are supported only by the test helpers")
    if OUTPUT_DIR.is_symlink() or MANIFEST_PATH.is_symlink() or SUMMARY_PATH.is_symlink():
        raise ValueError("Refusing to use symlinked extraction outputs")

    required_ids = load_required_ids(dataset_dir)
    if resume:
        if not OUTPUT_DIR.is_dir() or not MANIFEST_PATH.is_file():
            raise FileNotFoundError(
                "Resume requires the extraction output directory and manifest from "
                "a previous pipeline run"
            )
        if SUMMARY_PATH.is_file():
            prior_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            if prior_summary.get("pipeline_id") != PIPELINE_ID:
                raise ValueError(f"Refusing to overwrite an unrecognized summary: {SUMMARY_PATH}")
        rows_by_id = _read_resume_manifest(MANIFEST_PATH, required_ids)
    elif dry_run:
        if OUTPUT_DIR.exists():
            raise FileExistsError(
                f"Output directory exists; pass --resume to inspect it: {OUTPUT_DIR}"
            )
        if MANIFEST_PATH.exists():
            raise FileExistsError(
                f"Manifest exists; pass --resume to inspect it: {MANIFEST_PATH}"
            )
        rows_by_id = {}
    else:
        for path in (OUTPUT_DIR, MANIFEST_PATH, SUMMARY_PATH):
            if path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing extraction output: {path}. "
                    "Use --resume only for outputs created by this pipeline."
                )
        rows_by_id = {}

    with zipfile.ZipFile(archive_path, "r") as archive:
        archive_matches, duplicate_members = build_archive_index(archive, required_ids)
        if resume:
            for item_id, row in rows_by_id.items():
                info = archive_matches.get(item_id)
                expected_archive_path = info.filename if info is not None else ""
                if row["archive_path"] != expected_archive_path:
                    raise ValueError(
                        f"Archive mapping changed for item {item_id}; refusing resume"
                    )
        else:
            rows_by_id = _manifest_rows(required_ids, archive_matches, duplicate_members)

        source_hashes_before = hash_source_images(SOURCE_IMAGE_DIR)
        existing_valid: set[str] = set()
        existing_invalid: set[str] = set()
        for item_id in required_ids:
            target = OUTPUT_DIR / f"{item_id}.jpg"
            if target.exists() or target.is_symlink():
                if target.is_symlink():
                    existing_invalid.add(item_id)
                    rows_by_id[item_id].update(
                        {
                            "extracted_path": _relative_output_path(target),
                            "extraction_status": "existing_invalid",
                            "file_size_bytes": "",
                            "image_width": "",
                            "image_height": "",
                            "error_message": "Existing symlink was preserved and not followed",
                        }
                    )
                    continue
                is_valid, width, height, error = _is_valid_image(target)
                if is_valid:
                    existing_valid.add(item_id)
                    row = rows_by_id[item_id]
                    row.update(
                        {
                            "extracted_path": _relative_output_path(target),
                            "extraction_status": "already_exists",
                            "file_size_bytes": str(target.stat().st_size),
                            "image_width": str(width),
                            "image_height": str(height),
                            "error_message": "",
                        }
                    )
                else:
                    existing_invalid.add(item_id)
                    rows_by_id[item_id].update(
                        {
                            "extracted_path": _relative_output_path(target),
                            "extraction_status": "existing_invalid",
                            "file_size_bytes": str(target.stat().st_size),
                            "image_width": "",
                            "image_height": "",
                            "error_message": f"Existing file was preserved and not overwritten: {error}",
                        }
                    )

        candidates = sorted(
            (
                item_id
                for item_id in required_ids
                if item_id in archive_matches
                and item_id not in duplicate_members
                and item_id not in existing_valid
                and item_id not in existing_invalid
            ),
            key=lambda value: (len(value), value),
        )
        available_candidates = candidates if limit is None else candidates[:limit]
        selected_ids = set(available_candidates)
        for item_id in candidates:
            if item_id not in selected_ids:
                rows_by_id[item_id]["extraction_status"] = "not_selected"

        planned_bytes = sum(archive_matches[item_id].file_size for item_id in available_candidates)
        if dry_run:
            for item_id in candidates:
                if item_id in selected_ids:
                    rows_by_id[item_id]["extraction_status"] = "pending"
            rows = list(rows_by_id.values())
            source_hashes_after = hash_source_images(SOURCE_IMAGE_DIR)
            actual_archive_image_count = sum(
                _safe_archive_member(info.filename) is not None
                for info in archive.infolist()
            )
            payload = _write_summary(
                rows,
                source_hashes_before,
                source_hashes_after,
                dry_run=True,
                limit=limit,
                archive_path=archive_path,
                archive_image_count=actual_archive_image_count,
                duplicate_members=duplicate_members,
                estimate_bytes=planned_bytes,
            )
            payload["planned_extraction_count"] = len(available_candidates)
            payload["existing_valid_output_count"] = len(existing_valid)
            payload["existing_invalid_output_count"] = len(existing_invalid)
            print(json.dumps(payload, indent=2))
            return payload

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if not resume:
            if MANIFEST_PATH.exists():
                raise FileExistsError(f"Refusing to overwrite manifest: {MANIFEST_PATH}")
            _atomic_write_csv(MANIFEST_PATH, list(rows_by_id.values()))

        completed = 0
        processed = 0
        for item_id in available_candidates:
            info = archive_matches[item_id]
            target = OUTPUT_DIR / f"{item_id}.jpg"
            try:
                byte_count, width, height = _write_archive_member(
                    archive, info, target
                )
                rows_by_id[item_id].update(
                    {
                        "extracted_path": _relative_output_path(target),
                        "extraction_status": "extracted",
                        "file_size_bytes": str(byte_count),
                        "image_width": str(width),
                        "image_height": str(height),
                        "error_message": "",
                    }
                )
                completed += 1
            except FileExistsError:
                is_valid, width, height, error = _is_valid_image(target)
                rows_by_id[item_id].update(
                    {
                        "extracted_path": _relative_output_path(target),
                        "extraction_status": "already_exists" if is_valid else "existing_invalid",
                        "file_size_bytes": str(target.stat().st_size),
                        "image_width": str(width) if width is not None else "",
                        "image_height": str(height) if height is not None else "",
                        "error_message": error,
                    }
                )
            except (
                OSError,
                ValueError,
                RuntimeError,
                EOFError,
                zlib.error,
                zipfile.BadZipFile,
                NotImplementedError,
                UnidentifiedImageError,
                Image.DecompressionBombError,
            ) as error:
                rows_by_id[item_id].update(
                    {
                        "extracted_path": "",
                        "extraction_status": "failed",
                        "file_size_bytes": "",
                        "image_width": "",
                        "image_height": "",
                        "error_message": f"{type(error).__name__}: {error}",
                    }
                )
                print(f"Failed item {item_id} ({info.filename}): {error}")
            processed += 1
            if processed % 1000 == 0:
                _atomic_write_csv(MANIFEST_PATH, list(rows_by_id.values()))
                print(f"Extracted {completed}/{len(available_candidates)} images")

        rows = list(rows_by_id.values())
        _atomic_write_csv(MANIFEST_PATH, rows)

        source_hashes_after = hash_source_images(SOURCE_IMAGE_DIR)
        actual_archive_image_count = sum(
            _safe_archive_member(info.filename) is not None
            for info in archive.infolist()
        )
        payload = _write_summary(
            rows,
            source_hashes_before,
            source_hashes_after,
            dry_run=False,
            limit=limit,
            archive_path=archive_path,
            archive_image_count=actual_archive_image_count,
            duplicate_members=duplicate_members,
            estimate_bytes=planned_bytes,
        )
        payload["completed_extractions_this_run"] = completed
        payload["existing_valid_output_count"] = len(existing_valid)
        payload["existing_invalid_output_count"] = len(existing_invalid)
        payload["validation"] = validate_manifest_and_images(
            rows, OUTPUT_DIR, required_ids
        )
        payload["all_required_images_valid"] = payload["validation"][
            "all_required_images_valid"
        ]
        _atomic_write_json(SUMMARY_PATH, payload)
        print(json.dumps(payload, indent=2))
        return payload


def validate_manifest_and_images(
    rows: list[dict[str, Any]],
    output_dir: Path = OUTPUT_DIR,
    required_ids: set[str] | None = None,
) -> dict[str, Any]:
    required = required_ids if required_ids is not None else {
        str(row["item_id"]) for row in rows
    }
    manifest_ids = [str(row["item_id"]) for row in rows]
    duplicate_ids = sorted(
        item_id for item_id, count in Counter(manifest_ids).items() if count > 1
    )
    missing_manifest_ids = sorted(required - set(manifest_ids))
    missing_files: list[str] = []
    unreadable_files: list[dict[str, str]] = []
    invalid_dimensions: list[dict[str, Any]] = []
    valid_files = 0
    for item_id in sorted(required):
        image_path = output_dir / f"{item_id}.jpg"
        if not image_path.is_file():
            missing_files.append(item_id)
            continue
        try:
            width, height = _image_info(image_path)
            valid_files += 1
            if width <= 0 or height <= 0:
                invalid_dimensions.append(
                    {"item_id": item_id, "width": width, "height": height}
                )
        except (
            OSError,
            ValueError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
        ) as error:
            unreadable_files.append(
                {"item_id": item_id, "error": f"{type(error).__name__}: {error}"}
            )
    return {
        "required_item_count": len(required),
        "manifest_row_count": len(manifest_ids),
        "duplicate_manifest_item_ids": duplicate_ids,
        "missing_manifest_item_ids": missing_manifest_ids,
        "valid_image_count": valid_files,
        "missing_image_count": len(missing_files),
        "missing_image_item_ids_sample": missing_files[:25],
        "unreadable_or_corrupt_image_count": len(unreadable_files),
        "unreadable_or_corrupt_images_sample": unreadable_files[:25],
        "invalid_dimension_count": len(invalid_dimensions),
        "invalid_dimensions_sample": invalid_dimensions[:25],
        "all_required_images_valid": (
            not duplicate_ids
            and not missing_manifest_ids
            and not missing_files
            and not unreadable_files
            and not invalid_dimensions
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely extract split-referenced Polyvore images from the ZIP archive."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned work without writing images or reports.",
    )
    group.add_argument(
        "--limit",
        type=int,
        help="Extract at most this many new images (for a bounded sample).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a previous run created by this script and update its manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_pipeline(dry_run=args.dry_run, limit=args.limit, resume=args.resume)


if __name__ == "__main__":
    main()
