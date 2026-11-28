import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping


ML_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ML_DIR / "datasets"
OUTPUT_DIR = DATASET_DIR / "derived_v2"
SPLITS = ("train", "valid", "test")
SOURCE_FILES = tuple(
    filename
    for split in SPLITS
    for filename in (f"{split}.json", f"compatibility_{split}.txt")
)

EXPECTED_SOURCE_SHA256 = {
    "train.json": "0a7c0f8dc60f420d133881f68fab7132966a09ed2102312e60ee603e96e4667c",
    "valid.json": "e3b3e2dca09333f84be8106d7922066c484605c301300314ae8e3c2ec46c7304",
    "test.json": "df650429c987d73b5d089f80f33ae33904dc03078d11091ca0f33f7c05bef076",
    "compatibility_train.txt": "4366744fe7f3416711aa58c169ba94ae415859a260124053ce6a424b43c562e0",
    "compatibility_valid.txt": "67739342a3cb0a0347c5bda688c989426203df9c0c690c33fa40b3d1c7af0966",
    "compatibility_test.txt": "7464ef2cd5502ae2e3ac7e80a0981da131137c52c9a191a93e5fb1bf08172c0e",
}

EXCLUSIONS: dict[str, list[dict[str, Any]]] = {
    "compatibility_valid.txt": [
        {
            "original_line_number": 2237,
            "label": 1,
            "references": [
                "203714166_1",
                "203714166_2",
                "203714166_3",
                "203714166_4",
                "203714166_5",
            ],
            "mapped_item_ids": [
                "163909255",
                "167125328",
                "142279484",
                "168399753",
                "171845208",
            ],
            "reason": "Exact positive compatibility sample already present in train at original line 15958.",
            "action": "Excluded from validation evaluation; source line retained as a blank line.",
        }
    ],
    "compatibility_test.txt": [
        {
            "original_line_number": 4967,
            "label": 1,
            "references": ["223229260_1", "223229260_2"],
            "mapped_item_ids": ["168382353", "212000739"],
            "reason": "Quarantined with original line 20112 because the exact references have opposing labels.",
            "action": "Excluded from test scoring; source line retained as a blank line.",
        },
        {
            "original_line_number": 20112,
            "label": 0,
            "references": ["223229260_1", "223229260_2"],
            "mapped_item_ids": ["168382353", "212000739"],
            "reason": "Quarantined with original line 4967 because the exact references have opposing labels.",
            "action": "Excluded from test scoring; source line retained as a blank line.",
        },
    ],
}


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _reference_mapping(outfit_path: Path) -> dict[str, str]:
    outfits = json.loads(outfit_path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for outfit in outfits:
        set_id = str(outfit["set_id"])
        for item in outfit.get("items", []):
            reference = f"{set_id}_{item['index']}"
            item_id = str(item["item_id"])
            prior_item_id = mapping.get(reference)
            if prior_item_id is not None and prior_item_id != item_id:
                raise ValueError(f"Conflicting source mapping for {reference}")
            mapping[reference] = item_id
    return mapping


def _line_ending(line: bytes) -> bytes:
    if line.endswith(b"\r\n"):
        return b"\r\n"
    if line.endswith(b"\n"):
        return b"\n"
    if line.endswith(b"\r"):
        return b"\r"
    return b""


def _filter_compatibility_file(
    source_path: Path,
    destination_path: Path,
    reference_mapping: dict[str, str],
    exclusions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    source_lines = source_path.read_bytes().splitlines(keepends=True)
    exclusions_by_line = {
        int(record["original_line_number"]): record for record in exclusions
    }
    if len(exclusions_by_line) != len(exclusions):
        raise ValueError(f"Duplicate exclusion line numbers for {source_path.name}")
    if any(line_number < 1 or line_number > len(source_lines) for line_number in exclusions_by_line):
        raise ValueError(f"Exclusion line is outside {source_path.name}")

    derived_lines = []
    exclusion_manifest = []
    for line_number, raw_line in enumerate(source_lines, start=1):
        expected = exclusions_by_line.get(line_number)
        if expected is None:
            derived_lines.append(raw_line)
            continue

        tokens = raw_line.decode("utf-8").strip().split()
        try:
            label = int(tokens[0]) if tokens else None
        except ValueError:
            label = None
        references = tokens[1:] if tokens else []
        if label != expected["label"] or references != expected["references"]:
            raise ValueError(
                f"Source record mismatch at {source_path.name}:{line_number}"
            )

        mapped_item_ids = [reference_mapping.get(reference) for reference in references]
        if (
            any(item_id is None for item_id in mapped_item_ids)
            or mapped_item_ids != expected["mapped_item_ids"]
        ):
            raise ValueError(
                f"Source item mapping mismatch at {source_path.name}:{line_number}"
            )

        derived_lines.append(_line_ending(raw_line))
        exclusion_manifest.append(
            {
                "source_file": source_path.name,
                **expected,
            }
        )

    if len(exclusion_manifest) != len(exclusions):
        raise ValueError(f"Not all exclusions were applied to {source_path.name}")
    destination_path.write_bytes(b"".join(derived_lines))
    return exclusion_manifest, len(source_lines)


def prepare_derived_v2(
    source_dir: Path = DATASET_DIR,
    output_dir: Path = OUTPUT_DIR,
    expected_source_hashes: Mapping[str, str] = EXPECTED_SOURCE_SHA256,
    exclusions: Mapping[str, list[dict[str, Any]]] = EXCLUSIONS,
) -> dict[str, Any]:
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite derived dataset: {output_dir}")
    if not output_dir.parent.is_dir():
        raise FileNotFoundError(f"Output parent directory does not exist: {output_dir.parent}")

    source_bytes: dict[str, bytes] = {}
    for filename in SOURCE_FILES:
        content = (source_dir / filename).read_bytes()
        expected_hash = expected_source_hashes.get(filename)
        if expected_hash is None or _sha256(content) != expected_hash:
            raise ValueError(f"Unexpected source dataset content: {filename}")
        source_bytes[filename] = content

    if set(exclusions) - {f"compatibility_{split}.txt" for split in SPLITS}:
        raise ValueError("Exclusions must target a split compatibility file")

    staging_dir = Path(
        tempfile.mkdtemp(prefix=".derived_v2.tmp-", dir=output_dir.parent)
    )
    try:
        file_manifest: dict[str, dict[str, Any]] = {}
        exclusion_manifest = []
        for split in SPLITS:
            outfit_filename = f"{split}.json"
            outfit_path = source_dir / outfit_filename
            outfit_content = source_bytes[outfit_filename]
            (staging_dir / outfit_filename).write_bytes(outfit_content)
            file_manifest[outfit_filename] = {
                "source_sha256": _sha256(outfit_content),
                "derived_sha256": _sha256(outfit_content),
            }

            compatibility_filename = f"compatibility_{split}.txt"
            compatibility_path = source_dir / compatibility_filename
            reference_mapping = (
                _reference_mapping(outfit_path)
                if exclusions.get(compatibility_filename)
                else {}
            )
            applied_exclusions, source_line_count = _filter_compatibility_file(
                compatibility_path,
                staging_dir / compatibility_filename,
                reference_mapping,
                exclusions.get(compatibility_filename, []),
            )
            exclusion_manifest.extend(applied_exclusions)
            derived_compatibility = (staging_dir / compatibility_filename).read_bytes()
            file_manifest[compatibility_filename] = {
                "source_sha256": _sha256(source_bytes[compatibility_filename]),
                "derived_sha256": _sha256(derived_compatibility),
                "source_physical_line_count": source_line_count,
                "derived_physical_line_count": len(
                    derived_compatibility.splitlines()
                ),
            }

        manifest = {
            "dataset_version": "derived_v2",
            "source_dataset": "datasets/",
            "source_files_unchanged": True,
            "compatibility_line_policy": (
                "Excluded records are blanked in derived compatibility files so retained "
                "records preserve their original physical line numbers."
            ),
            "split_usage": {
                "train": "Training only.",
                "valid": "Validation and model selection; excludes the known train duplicate.",
                "test": "Held out from training; disputed records are quarantined from scoring.",
            },
            "files": file_manifest,
            "exclusions": exclusion_manifest,
            "excluded_record_count": len(exclusion_manifest),
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        staging_dir.rename(output_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare_derived_v2(), indent=2, ensure_ascii=False))
