import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.garment_extraction import extract_garment  # noqa: E402
from inference.inspiration_features import regions_from_masks  # noqa: E402


class InspirationRegionTests(unittest.TestCase):
    def test_upper_palette_uses_core_torso_without_lower_garment_pixels(self):
        image = Image.new("RGB", (100, 200), (235, 235, 235))
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 20, 89, 90), fill=(245, 205, 45))
        draw.rectangle((10, 100, 89, 189), fill=(20, 35, 70))
        foreground = np.zeros((200, 100), dtype=bool)
        foreground[20:91, 10:90] = True
        foreground[100:190, 10:90] = True
        upper = np.zeros_like(foreground)
        upper[20:91, 10:90] = True
        lower = np.zeros_like(foreground)
        lower[100:190, 10:90] = True

        regions, _ = regions_from_masks(
            image,
            foreground,
            upper_mask=upper,
            lower_mask=lower,
        )

        self.assertEqual("#F5CD2D", regions["upper"].palette[0].upper())
        self.assertNotEqual(
            regions["upper"].palette[0],
            regions["lower"].palette[0],
        )

    def test_parser_restores_light_fabric_missed_by_background_removal(self):
        source = Image.new("RGB", (100, 100), (248, 248, 248))
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        source.close()
        alpha = np.zeros((100, 100), dtype=np.float32)
        alpha[20:80, 50:80] = 1.0
        clothing = np.zeros((100, 100), dtype=bool)
        clothing[20:80, 20:80] = True

        with (
            patch("inference.garment_extraction._foreground_alpha", return_value=alpha),
            patch("inference.garment_extraction._clothing_mask", return_value=clothing),
        ):
            garment = extract_garment(buffer.getvalue(), "longTop")

        try:
            self.assertGreater(garment.getpixel((15, 30))[3], 200)
        finally:
            garment.close()


if __name__ == "__main__":
    unittest.main()
