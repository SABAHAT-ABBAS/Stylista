import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

PREPROCESSING_DIR = Path(__file__).resolve().parents[1] / "preprocessing"
sys.path.insert(0, str(PREPROCESSING_DIR))

from prepare_derived_v2 import prepare_derived_v2  # noqa: E402


class PrepareDerivedV2Tests(unittest.TestCase):
    def _create_source_dataset(self, source_dir: Path) -> dict[str, str]:
        contents = {
            "train.json": b'[{"set_id":"train","items":[{"index":1,"item_id":"train-item"}]}]\n',
            "valid.json": b'[{"set_id":"valid","items":[{"index":1,"item_id":"valid-item"}]}]\n',
            "test.json": b'[{"set_id":"test","items":[{"index":1,"item_id":"test-item"}]}]\n',
            "compatibility_train.txt": b"1 train_1\n",
            "compatibility_valid.txt": b"1 valid_1\n0 valid_1\n",
            "compatibility_test.txt": b"1 test_1\n",
        }
        source_dir.mkdir()
        for filename, content in contents.items():
            (source_dir / filename).write_bytes(content)
        return {
            filename: hashlib.sha256(content).hexdigest()
            for filename, content in contents.items()
        }

    def test_creates_derived_copy_and_preserves_original_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "source"
            expected_hashes = self._create_source_dataset(source_dir)
            output_dir = root / "derived_v2"
            exclusions = {
                "compatibility_valid.txt": [
                    {
                        "original_line_number": 2,
                        "label": 0,
                        "references": ["valid_1"],
                        "mapped_item_ids": ["valid-item"],
                        "reason": "Synthetic test exclusion.",
                        "action": "Excluded for test.",
                    }
                ]
            }

            manifest = prepare_derived_v2(
                source_dir,
                output_dir,
                expected_hashes,
                exclusions,
            )

            self.assertEqual(
                (output_dir / "valid.json").read_bytes(),
                (source_dir / "valid.json").read_bytes(),
            )
            self.assertEqual(
                (output_dir / "compatibility_train.txt").read_bytes(),
                (source_dir / "compatibility_train.txt").read_bytes(),
            )
            self.assertEqual(
                (output_dir / "compatibility_valid.txt").read_bytes(),
                b"1 valid_1\n\n",
            )
            self.assertEqual(manifest["excluded_record_count"], 1)
            self.assertEqual(
                manifest["exclusions"][0]["original_line_number"],
                2,
            )
            self.assertEqual(
                json.loads((output_dir / "manifest.json").read_text())["dataset_version"],
                "derived_v2",
            )

    def test_existing_derived_target_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "derived_v2"
            output_dir.mkdir()
            sentinel = output_dir / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                prepare_derived_v2(
                    Path(temporary_directory) / "missing-source",
                    output_dir,
                )

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_mismatched_exclusion_fails_without_publishing_partial_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "source"
            expected_hashes = self._create_source_dataset(source_dir)
            output_dir = root / "derived_v2"
            invalid_exclusions = {
                "compatibility_valid.txt": [
                    {
                        "original_line_number": 2,
                        "label": 1,
                        "references": ["valid_1"],
                        "mapped_item_ids": ["valid-item"],
                        "reason": "Synthetic mismatch.",
                        "action": "Excluded for test.",
                    }
                ]
            }

            with self.assertRaisesRegex(ValueError, "Source record mismatch"):
                prepare_derived_v2(
                    source_dir,
                    output_dir,
                    expected_hashes,
                    invalid_exclusions,
                )

            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".derived_v2.tmp-*")), [])


if __name__ == "__main__":
    unittest.main()
