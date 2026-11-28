import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

FEATURES_DIR = Path(__file__).resolve().parents[1] / "features"
sys.path.insert(0, str(FEATURES_DIR))

import extract_color_features_full as pipeline  # noqa: E402


def sample_colors() -> list[dict]:
    return [
        {
            "name": "Red",
            "hex": "#FF0000",
            "percentage": 20.0,
            "hsv": {"hue": 0.0, "saturation": 100.0, "value": 100.0},
        }
        for _ in range(5)
    ]


def write_manifest(path: Path, item_ids: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("item_id",))
        writer.writeheader()
        writer.writerows({"item_id": item_id} for item_id in item_ids)


class FullColorFeaturePipelineTests(unittest.TestCase):
    def test_v2_resume_skips_existing_ids_and_never_imports_v1_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            v2_dir = root / "features" / "color_full_v2"
            v2_dir.mkdir(parents=True)
            v1_dir = root / "features" / "color_full_v1"
            v1_dir.mkdir(parents=True)
            v1_file = v1_dir / "color_features.csv"
            v1_file.write_text("historical-v1-output\n", encoding="utf-8")
            original_v1_hash = hashlib.sha256(v1_file.read_bytes()).hexdigest()

            manifest = root / "manifest.csv"
            write_manifest(manifest, ["item-a", "item-b"])
            image_dir = root / "images"
            image_dir.mkdir()
            (image_dir / "item-b.jpg").write_bytes(b"test image placeholder")

            existing = pipeline.make_record("item-a", sample_colors())
            pipeline.atomic_write_records(v2_dir / "color_features.csv", [existing])

            with (
                mock.patch.object(pipeline, "OUTPUT_DIR", v2_dir),
                mock.patch.object(pipeline, "MANIFEST_PATH", manifest),
                mock.patch.object(pipeline, "IMAGE_DIR", image_dir),
                mock.patch.object(
                    pipeline, "extract_dominant_colors", return_value=sample_colors()
                ) as extract,
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "extract_color_features_full.py",
                        "--benchmark",
                        "--limit",
                        "2",
                        "--batch-size",
                        "1",
                    ],
                ),
            ):
                pipeline.main()

            with (v2_dir / "color_features.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                records = list(csv.DictReader(file))
            ids = [row["item_id"] for row in records]
            summary = json.loads(
                (v2_dir / "processing_summary.json").read_text(encoding="utf-8")
            )

            self.assertEqual(ids, ["item-a", "item-b"])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(extract.call_count, 1)
            self.assertEqual(summary["run_mode"], "benchmark")
            self.assertEqual(summary["successful_this_run"], 1)
            self.assertEqual(
                hashlib.sha256(v1_file.read_bytes()).hexdigest(),
                original_v1_hash,
            )

    def test_benchmark_defaults_to_100_items_and_full_mode_is_unbounded(self) -> None:
        ids = {f"item-{index:03d}" for index in range(150)}
        args = pipeline.parse_args(["--benchmark"])
        effective_limit = (
            args.limit if args.limit is not None else pipeline.DEFAULT_BENCHMARK_LIMIT
        )
        pending = sorted(ids)[:effective_limit]

        self.assertEqual(len(pending), 100)
        self.assertEqual(pipeline.parse_args([]).benchmark, False)
        with self.assertRaises(SystemExit):
            pipeline.parse_args(["--limit", "10"])


if __name__ == "__main__":
    unittest.main()
