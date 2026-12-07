import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.outfit_board import BACKGROUND, compose_board, _tight  # noqa: E402
from inference.outfit_composer import slot_for  # noqa: E402


class OutfitBoardTests(unittest.TestCase):
    def test_transparent_garments_are_categorized_and_composed_as_a_flat_lay(self):
        top = Image.new("RGBA", (100, 140), (0, 0, 0, 0))
        ImageDraw.Draw(top).rectangle((20, 15, 79, 94), fill=(210, 35, 52, 255))
        bottom = Image.new("RGBA", (100, 180), (0, 0, 0, 0))
        ImageDraw.Draw(bottom).rectangle((30, 10, 69, 169), fill=(34, 78, 165, 255))

        self.assertEqual("top", slot_for("Tops"))
        self.assertEqual("bottom", slot_for("Bottoms"))
        self.assertEqual((60, 80), _tight(top).size)

        board = compose_board([("Tops", top), ("Bottoms", bottom)])

        self.assertEqual((900, 1200), board.size)
        self.assertEqual(BACKGROUND, board.getpixel((60, 60)))
        self.assertEqual((210, 35, 52), board.getpixel((450, 500)))
        self.assertEqual((34, 78, 165), board.getpixel((450, 700)))

    def test_multi_piece_board_places_shoes_bags_accessories_and_scarves(self):
        palette = {
            "Tops": (210, 35, 52),
            "Bottoms": (34, 78, 165),
            "Shoes": (40, 150, 70),
            "Bags": (175, 115, 45),
            "Accessories": (145, 55, 155),
            "Scarves": (30, 145, 160),
        }
        pieces = [
            (category, Image.new("RGBA", (40, 60), color + (255,)))
            for category, color in palette.items()
        ]

        self.assertEqual("shoes", slot_for("Shoes"))
        self.assertEqual("bag", slot_for("Bags"))
        self.assertEqual("accessory", slot_for("Accessories"))
        self.assertEqual("hijab", slot_for("Scarves"))

        board = compose_board(pieces)
        pixels = set(board.getdata())
        for color in palette.values():
            self.assertIn(color, pixels)


if __name__ == "__main__":
    unittest.main()
