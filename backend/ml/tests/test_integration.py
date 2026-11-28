import csv
import json
import sys
import tempfile
import unittest
import weakref
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

FEATURES_DIR = Path(__file__).resolve().parents[1] / "features"
sys.path.insert(0, str(FEATURES_DIR))

from integration import (  # noqa: E402
    COLOR_FIELDS,
    DATASET_DIR,
    SPLIT_DATASET_DIR,
    _atomic_write_table,
    _iter_compatibility_rows,
    _iter_jsonl_records,
    _iter_outfit_rows,
    _json,
    _load_metadata,
    _read_features,
    _reject_duplicate_json_keys,
    _validate_csv,
    _validate_clip_artifacts,
    _validate_id_coverage,
    _write_clip_artifacts,
    _make_item_rows,
    aggregate_item_features,
    build_color_map,
    build_embedding_map,
    build_reference_mapping,
    ensure_output_target_available,
    ensure_output_target_safe,
    validate_embedding_values,
    build_integrated_features,
)


class IntegrationTests(unittest.TestCase):
    def test_integration_reads_versioned_split_dataset(self) -> None:
        self.assertEqual(SPLIT_DATASET_DIR, DATASET_DIR / "derived_v2")

    def test_blank_exclusion_lines_preserve_original_source_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "compatibility_valid.txt"
            path.write_text("1 set_1\n\n0 set_2\n", encoding="utf-8")

            records = list(_iter_jsonl_records(path))

        self.assertEqual(
            [record["source_line_number"] for record in records],
            [1, 3],
        )

    def test_reference_mappings_are_split_local(self) -> None:
        train_mapping = build_reference_mapping(
            [{"set_id": "set", "items": [{"index": 1, "item_id": "train-item"}]}]
        )
        valid_mapping = build_reference_mapping(
            [{"set_id": "set", "items": [{"index": 1, "item_id": "valid-item"}]}]
        )

        self.assertEqual(train_mapping["set_1"], "train-item")
        self.assertEqual(valid_mapping["set_1"], "valid-item")

    def test_embedding_join_uses_item_ids_not_feature_row_order(self) -> None:
        embedding_map = build_embedding_map(
            ["item-a", "item-b"],
            np.asarray(
                [
                    [1.0] + [0.0] * 511,
                    [0.0, 1.0] + [0.0] * 510,
                ],
                dtype=np.float32,
            ),
        )

        result = aggregate_item_features(
            ["item-b", "item-a"],
            embedding_map,
            {},
            {},
        )

        self.assertAlmostEqual(result["clip_mean_000"], 2**-0.5)
        self.assertAlmostEqual(result["clip_mean_001"], 2**-0.5)
        self.assertEqual(result["clip_pair_count"], 1)

    def test_embedding_map_rejects_duplicates_and_schema_mismatch(self) -> None:
        embedding = np.zeros((2, 512), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_embedding_map(["same", "same"], embedding)
        with self.assertRaisesRegex(ValueError, "do not align"):
            build_embedding_map(["only-one"], embedding)

    def test_embedding_values_must_be_finite_and_normalized(self) -> None:
        validate_embedding_values(
            np.asarray([[1.0] + [0.0] * 511], dtype=np.float32)
        )
        with self.assertRaisesRegex(ValueError, "non-normalized"):
            validate_embedding_values(np.zeros((1, 512), dtype=np.float32))
        invalid = np.asarray([[1.0] + [0.0] * 511], dtype=np.float32)
        invalid[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_embedding_values(invalid)

    def test_color_map_rejects_duplicate_ids_and_schema_mismatch(self) -> None:
        columns = ["item_id", *COLOR_FIELDS]
        frame = pd.DataFrame(
            [["duplicate"] + [""] * len(COLOR_FIELDS)] * 2,
            columns=columns,
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_color_map(frame)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            build_color_map(frame.drop(columns=["color_5_value"]))

    def test_color_frame_is_released_before_metadata_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_dir = root / "dataset"
            clip_dir = root / "clip"
            color_dir = root / "color"
            image_dir = dataset_dir / "required_images"
            for directory in (dataset_dir, clip_dir, color_dir, image_dir):
                directory.mkdir(parents=True, exist_ok=True)
            (clip_dir / "processing_summary.json").write_text("{}", encoding="utf-8")
            (color_dir / "processing_summary.json").write_text("{}", encoding="utf-8")
            (dataset_dir / "polyvore_item_metadata.json").write_text(
                "{}", encoding="utf-8"
            )

            frame_references = []
            json_results = [
                {
                    "validation": {
                        "status": "passed",
                        "embedding_count": 1,
                        "embedding_shape": [1, 512],
                    }
                },
                {
                    "validation": {
                        "status": "passed",
                        "record_count": 1,
                    }
                },
            ]
            metadata = {"item-a": {"semantic_category": "tops"}}

            def read_color_frame(*args, **kwargs):
                frame = pd.DataFrame(
                    [["item-a"] + [""] * len(COLOR_FIELDS)],
                    columns=["item_id", *COLOR_FIELDS],
                )
                frame_references.append(weakref.ref(frame))
                return frame

            def load_json(*args, **kwargs):
                return json_results.pop(0)

            def load_metadata(*args, **kwargs):
                self.assertTrue(frame_references)
                self.assertIsNone(frame_references[0]())
                return metadata, len(metadata)

            embeddings = np.zeros((1, 512), dtype=np.float32)
            embeddings[0, 0] = 1.0
            with (
                patch("integration.DATASET_DIR", dataset_dir),
                patch("integration.CLIP_DIR", clip_dir),
                patch("integration.COLOR_DIR", color_dir),
                patch(
                    "integration._read_item_ids",
                    side_effect=[["item-a"], ["item-a"]],
                ),
                patch("integration.np.load", return_value=embeddings) as load_npy,
                patch("integration.pd.read_csv", side_effect=read_color_frame),
                patch("integration.json.loads", side_effect=load_json),
                patch("integration._load_metadata", side_effect=load_metadata),
            ):
                features = _read_features()

        self.assertEqual(
            features[1],
            {"item-a": dict(zip(COLOR_FIELDS, [""] * len(COLOR_FIELDS)))},
        )
        self.assertEqual(features[2], metadata)
        self.assertTrue(np.array_equal(features[0]["item-a"], embeddings[0]))
        self.assertEqual(features[3], 1)
        self.assertEqual(features[4], ["item-a"])
        self.assertEqual(features[5], 1)
        self.assertEqual(features[6], {"item-a"})
        self.assertEqual(features[7], set())
        load_npy.assert_called_once_with(
            clip_dir / "clip_embeddings.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

    def test_incremental_metadata_matches_eager_parse_for_required_ids(self) -> None:
        serialized = (
            '{\n  "item\\u002da": {"semantic_category": "tops", "title": "Café"},\n'
            '  "metadata-only": {"semantic_category": "shoes"},\n'
            '  "item-b": {"semantic_category": "bottoms"}\n}\n'
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "metadata.json"
            path.write_text(serialized, encoding="utf-8")
            actual, metadata_count = _load_metadata(path, {"item-a", "item-b"})

        eager = json.loads(serialized, object_pairs_hook=_reject_duplicate_json_keys)
        expected = {
            item_id: record
            for item_id, record in eager.items()
            if item_id in {"item-a", "item-b"}
        }
        self.assertEqual(actual, expected)
        self.assertEqual(metadata_count, len(eager))

        embeddings = np.zeros((2, 512), dtype=np.float32)
        embeddings[0, 0] = 1.0
        embeddings[1, 1] = 1.0
        clip_by_id = build_embedding_map(["item-a", "item-b"], embeddings)
        self.assertEqual(
            aggregate_item_features(["item-a", "item-b"], clip_by_id, {}, actual),
            aggregate_item_features(["item-a", "item-b"], clip_by_id, {}, eager),
        )

    def test_incremental_metadata_rejects_duplicate_and_invalid_records(self) -> None:
        cases = (
            ('{"wanted": {}, "unused": {}, "unused": {}}', "Duplicate"),
            ('{"wanted": {}, "unused": {"title": "a", "title": "b"}}', "Duplicate"),
            ('{"wanted": []}', "mapping of item IDs to objects"),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "metadata.json"
            for content, message in cases:
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        _load_metadata(path, {"wanted"})

            path.write_text('{"wanted": {}} trailing', encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                _load_metadata(path, {"wanted"})

    def test_required_feature_ids_must_match_manifest(self) -> None:
        with self.assertRaisesRegex(ValueError, "1 missing, 1 unexpected"):
            _validate_id_coverage("CLIP", ["present", "extra"], {"present", "missing"})

    def test_item_rows_reference_clip_storage_without_expanding_vectors(self) -> None:
        clip_by_id = build_embedding_map(
            ["item-a"],
            np.asarray([[1.0] + [0.0] * 511], dtype=np.float32),
        )
        rows = _make_item_rows(
            {"item-a"},
            clip_by_id,
            {},
            {},
            {"item-a"},
            {"item-a": 0},
        )
        row = next(rows)
        self.assertEqual(row["clip_row"], 0)
        self.assertTrue(row["image_available"])
        self.assertFalse(any(f"clip_{index:03d}" in row for index in range(512)))

    def test_streamed_outfit_rows_match_eager_reference(self) -> None:
        embeddings = np.zeros((3, 512), dtype=np.float32)
        embeddings[0, 0] = 1.0
        embeddings[1, 1] = 1.0
        embeddings[2, 2] = 1.0
        clip_by_id = build_embedding_map(["a", "b", "c"], embeddings)
        metadata = {
            "a": {"semantic_category": "tops"},
            "b": {"semantic_category": "bottoms"},
            "c": {"semantic_category": "shoes"},
        }
        outfits = [
            {
                "set_id": "outfit-1",
                "items": [
                    {"index": 1, "item_id": "a"},
                    {"index": 2, "item_id": "b"},
                ],
            },
            {
                "set_id": "outfit-2",
                "items": [
                    {"index": 1, "item_id": "b"},
                    {"index": 2, "item_id": "c"},
                ],
            },
        ]
        expected = []
        for outfit in outfits:
            item_ids = [item["item_id"] for item in outfit["items"]]
            expected.append(
                {
                    "split": "train",
                    "set_id": outfit["set_id"],
                    "item_ids": _json(item_ids),
                    **aggregate_item_features(item_ids, clip_by_id, {}, metadata),
                }
            )

        outfit_ids: set[str] = set()
        referenced_ids: set[str] = set()
        actual = list(
            _iter_outfit_rows(
                outfits,
                "train",
                clip_by_id,
                {},
                metadata,
                outfit_ids,
                referenced_ids,
            )
        )
        self.assertEqual(actual, expected)
        self.assertEqual(outfit_ids, {"outfit-1", "outfit-2"})
        self.assertEqual(referenced_ids, {"a", "b", "c"})

    def test_streamed_compatibility_rows_match_eager_reference(self) -> None:
        embeddings = np.zeros((2, 512), dtype=np.float32)
        embeddings[0, 0] = 1.0
        embeddings[1, 1] = 1.0
        clip_by_id = build_embedding_map(["a", "b"], embeddings)
        reference_mapping = {
            "outfit-1_1": "a",
            "outfit-1_2": "b",
            "outfit-2_1": "missing-feature",
        }
        records = [
            {
                "source_line_number": 1,
                "label": 1,
                "label_raw": "1",
                "references": ["outfit-1_1", "outfit-1_2"],
                "record_valid": True,
                "invalid_reason": "",
            },
            {
                "source_line_number": 2,
                "label": 0,
                "label_raw": "0",
                "references": ["outfit-1_1", "missing_1"],
                "record_valid": True,
                "invalid_reason": "",
            },
            {
                "source_line_number": 3,
                "label": 1,
                "label_raw": "1",
                "references": ["outfit-2_1", "outfit-1_1"],
                "record_valid": True,
                "invalid_reason": "",
            },
        ]
        expected = []
        for record in records:
            references = record["references"]
            mapped_ids = [
                reference_mapping[reference]
                for reference in references
                if reference in reference_mapping
            ]
            missing_references = [
                reference
                for reference in references
                if reference not in reference_mapping
            ]
            features = aggregate_item_features(
                mapped_ids,
                clip_by_id,
                {},
                {},
                reference_count=len(references),
            )
            expected.append(
                {
                    "split": "valid",
                    "source_line_number": record["source_line_number"],
                    "label": record["label"],
                    "label_raw": record["label_raw"],
                    "record_valid": record["record_valid"],
                    "invalid_reason": record["invalid_reason"],
                    "item_references": _json(references),
                    "mapped_item_ids": _json(mapped_ids),
                    "missing_references": _json(missing_references),
                    "mapping_coverage": len(mapped_ids) / len(references),
                    "mapped_reference_count": len(mapped_ids),
                    "missing_reference_count": len(missing_references),
                    **features,
                }
            )

        referenced_ids: set[str] = set()
        stats: Counter[str] = Counter()
        missing_counts = {
            name: Counter() for name in ("clip", "color", "metadata")
        }
        missing_reference_sample: list[dict] = []
        actual = list(
            _iter_compatibility_rows(
                "valid",
                iter(records),
                reference_mapping,
                clip_by_id,
                {},
                {},
                referenced_ids,
                stats,
                missing_counts,
                missing_reference_sample,
            )
        )
        self.assertEqual(actual, expected)
        self.assertEqual(
            stats["processed_compatibility_record_count"],
            len(records),
        )
        self.assertEqual(stats["positive_record_count"], 2)
        self.assertEqual(stats["negative_record_count"], 1)
        self.assertEqual(stats["missing_compatibility_reference_count"], 1)
        self.assertEqual(
            missing_counts["clip"],
            Counter({"missing-feature": 1}),
        )
        for feature in ("color", "metadata"):
            self.assertEqual(
                missing_counts[feature],
                Counter({"a": 3, "b": 1, "missing-feature": 1}),
            )
        self.assertEqual(missing_reference_sample, [
            {"source_line_number": 2, "references": ["missing_1"]}
        ])
        self.assertEqual(referenced_ids, {"a", "b", "missing-feature"})

    def test_batched_csv_writer_matches_eager_output(self) -> None:
        rows = [{"row": index, "value": f"value-{index}"} for index in range(7)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            eager_path = Path(temporary_directory) / "eager.csv"
            batched_path = Path(temporary_directory) / "batched.csv"
            original_writerows = csv.DictWriter.writerows
            batch_sizes = []

            def record_batch_size(writer, batch):
                batch_sizes.append(len(batch))
                return original_writerows(writer, batch)

            with patch("integration.WRITE_BATCH_SIZE", 2):
                with patch("integration.csv.DictWriter.writerows", record_batch_size):
                    _atomic_write_table(eager_path, rows)
                    _atomic_write_table(batched_path, (row for row in rows))
            self.assertEqual(eager_path.read_bytes(), batched_path.read_bytes())
            self.assertTrue(batch_sizes)
            self.assertLessEqual(max(batch_sizes), 2)
            self.assertEqual(sum(batch_sizes), 12)

    def test_interrupted_atomic_write_preserves_previous_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "features.csv"
            output_path.write_text("previous contents\n", encoding="utf-8")

            def failing_rows():
                yield {"item_id": "first"}
                raise RuntimeError("simulated interrupted write")

            with self.assertRaisesRegex(RuntimeError, "simulated"):
                _atomic_write_table(output_path, failing_rows())
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "previous contents\n",
            )
            self.assertEqual(list(Path(temporary_directory).glob("*.tmp")), [])

    def test_clip_array_and_item_to_row_mapping_stay_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            source_path = output_dir / "source.npy"
            embeddings = np.zeros((2, 512), dtype=np.float32)
            embeddings[0, 0] = 1.0
            embeddings[1, 1] = 1.0
            np.save(source_path, embeddings, allow_pickle=False)

            _write_clip_artifacts(output_dir, source_path, ["item-a", "item-b"])
            _validate_clip_artifacts(output_dir, ["item-a", "item-b"])

            stored = np.load(output_dir / "clip_embeddings.npy", allow_pickle=False)
            self.assertTrue(np.array_equal(stored, embeddings))
            mapping = (output_dir / "clip_item_to_row.csv").read_text(
                encoding="utf-8"
            )
            self.assertIn("item-a,0", mapping)
            self.assertIn("item-b,1", mapping)

    def test_missing_features_remain_explicit(self) -> None:
        embedding_map = build_embedding_map(
            ["available"],
            np.asarray([[1.0] + [0.0] * 511], dtype=np.float32),
        )

        result = aggregate_item_features(
            ["available", "missing"],
            embedding_map,
            {},
            {},
        )

        self.assertEqual(result["missing_clip_item_ids"], '["missing"]')
        self.assertEqual(result["clip_item_count"], 1)
        self.assertEqual(result["visual_feature_coverage"], 0.5)
        self.assertFalse(result["visual_complete"])
        self.assertIsNone(result["color_compatibility_mean"])

    def test_existing_output_directory_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "existing"
            output_dir.mkdir()
            with self.assertRaises(FileExistsError):
                ensure_output_target_available(output_dir)

    def test_builder_rejects_existing_output_before_reading_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "existing"
            output_dir.mkdir()
            with patch("integration._read_features") as read_features:
                with self.assertRaises(FileExistsError):
                    build_integrated_features(output_dir)
            read_features.assert_not_called()

    def test_v1_and_extraction_directories_are_protected_targets(self) -> None:
        with self.assertRaisesRegex(ValueError, "protected data"):
            ensure_output_target_safe(FEATURES_DIR / "integrated_v1")
        with self.assertRaisesRegex(ValueError, "protected data"):
            ensure_output_target_safe(FEATURES_DIR / "clip_full_v1" / "new-output")

    def test_generated_csv_row_count_and_columns_are_checked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "features.csv"
            output_path.write_text("split,item_id\ntrain,1\n", encoding="utf-8")

            _validate_csv(output_path, 1, {"split", "item_id"})
            with self.assertRaises(ValueError):
                _validate_csv(output_path, 2, {"split", "item_id"})
            with self.assertRaises(ValueError):
                _validate_csv(output_path, 1, {"missing"})

            output_path.write_text("item_id,item_id\none,one\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate columns"):
                _validate_csv(output_path, 1, {"item_id"})


if __name__ == "__main__":
    unittest.main()
