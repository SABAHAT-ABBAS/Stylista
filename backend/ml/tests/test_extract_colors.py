import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PREPROCESSING_DIR = Path(__file__).resolve().parents[1] / "preprocessing"
sys.path.insert(0, str(PREPROCESSING_DIR))

from extract_colors import extract_dominant_colors  # noqa: E402


class DominantColorExtractionTests(unittest.TestCase):
    def _palette_image(self, path: Path, size: int = 250) -> None:
        palette = np.asarray(
            [
                [220, 30, 30],
                [30, 180, 50],
                [40, 60, 220],
                [230, 210, 20],
                [150, 40, 170],
            ],
            dtype=np.uint8,
        )
        y, x = np.indices((size, size))
        pixels = palette[(x + y) % len(palette)]
        Image.fromarray(pixels, mode="RGB").save(path)

    def test_returns_five_valid_colour_records_with_percentages_summing_to_100(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "palette.png"
            self._palette_image(path)

            colors = extract_dominant_colors(str(path))

        self.assertEqual(len(colors), 5)
        percentages = []
        for color in colors:
            self.assertEqual(set(color), {"rgb", "hex", "name", "hsv", "percentage"})
            self.assertEqual(len(color["rgb"]), 3)
            self.assertRegex(color["hex"], r"^#[0-9A-F]{6}$")
            self.assertTrue(np.isfinite(color["percentage"]))
            self.assertGreaterEqual(color["percentage"], 0)
            self.assertTrue(0 <= color["hsv"]["hue"] <= 360)
            self.assertTrue(0 <= color["hsv"]["saturation"] <= 100)
            self.assertTrue(0 <= color["hsv"]["value"] <= 100)
            percentages.append(color["percentage"])
        self.assertAlmostEqual(sum(percentages), 100.0, places=5)

    def test_sampled_kmeans_results_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "palette.png"
            self._palette_image(path)

            first = extract_dominant_colors(str(path))
            second = extract_dominant_colors(str(path))

        self.assertEqual(first, second)

    def test_images_with_fewer_than_five_unique_colours_are_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "two-colours.png"
            pixels = np.zeros((20, 20, 3), dtype=np.uint8)
            pixels[:, 10:] = [255, 255, 255]
            Image.fromarray(pixels, mode="RGB").save(path)

            colors = extract_dominant_colors(str(path))

        self.assertEqual(len(colors), 5)
        self.assertAlmostEqual(sum(color["percentage"] for color in colors), 100.0)
        self.assertTrue(all(color["percentage"] >= 0 for color in colors))


if __name__ == "__main__":
    unittest.main()
