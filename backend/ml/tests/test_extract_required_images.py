import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

PREPROCESSING_DIR = Path(__file__).resolve().parents[1] / "preprocessing"
sys.path.insert(0, str(PREPROCESSING_DIR))

from extract_required_images import (  # noqa: E402
    _safe_archive_member,
    _write_archive_member,
    build_archive_index,
    validate_manifest_and_images,
)


class RequiredImageExtractionTests(unittest.TestCase):
    def test_archive_path_filter_rejects_sidecars_and_traversal(self) -> None:
        self.assertEqual(
            _safe_archive_member("images/12345.jpg"),
            ("12345", "images/12345.jpg"),
        )
        self.assertIsNone(_safe_archive_member("__MACOSX/images/._12345.jpg"))
        self.assertIsNone(_safe_archive_member("images/../outside/12345.jpg"))
        self.assertIsNone(_safe_archive_member("images/not-an-id.jpg"))
        self.assertIsNone(_safe_archive_member("images/12345.txt"))

    def test_archive_index_only_returns_safe_required_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "images.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("images/12345.jpg", b"image")
                archive.writestr("__MACOSX/images/._12345.jpg", b"sidecar")
                archive.writestr("images/99999.jpg", b"not required")
            with zipfile.ZipFile(archive_path) as archive:
                matches, duplicates = build_archive_index(archive, {"12345"})

            self.assertEqual(list(matches), ["12345"])
            self.assertEqual(matches["12345"].filename, "images/12345.jpg")
            self.assertEqual(duplicates, {})

    def test_extraction_validates_before_no_overwrite_publish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "images.zip"
            source_path = root / "source.jpg"
            with Image.new("RGB", (32, 24), color="red") as image:
                image.save(source_path, format="JPEG")
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.write(source_path, "images/12345.jpg")

            destination = root / "required_images" / "12345.jpg"
            destination.parent.mkdir()
            with zipfile.ZipFile(archive_path) as archive:
                member = archive.getinfo("images/12345.jpg")
                byte_count, width, height = _write_archive_member(
                    archive, member, destination
                )

            self.assertEqual((width, height), (32, 24))
            self.assertEqual(destination.stat().st_size, byte_count)
            with zipfile.ZipFile(archive_path) as archive:
                with self.assertRaises(FileExistsError):
                    _write_archive_member(archive, member, destination)

            validation = validate_manifest_and_images(
                [{"item_id": "12345"}], destination.parent, {"12345"}
            )
            self.assertTrue(validation["all_required_images_valid"])
            self.assertEqual(validation["valid_image_count"], 1)

    def test_validator_reports_missing_and_duplicate_manifest_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            validation = validate_manifest_and_images(
                [{"item_id": "123"}, {"item_id": "123"}],
                Path(temporary_directory),
                {"123", "456"},
            )

            self.assertEqual(validation["duplicate_manifest_item_ids"], ["123"])
            self.assertEqual(validation["missing_manifest_item_ids"], ["456"])
            self.assertEqual(validation["missing_image_count"], 2)
            self.assertEqual(
                validation["missing_image_item_ids_sample"], ["123", "456"]
            )
            self.assertFalse(validation["all_required_images_valid"])


if __name__ == "__main__":
    unittest.main()
