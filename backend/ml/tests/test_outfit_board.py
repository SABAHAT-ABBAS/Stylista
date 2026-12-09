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
            "Outerwear": (205, 115, 35),
            "Hijab": (130, 55, 155),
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
        self.assertEqual("layer", slot_for("Outerwear"))
        self.assertEqual("hijab", slot_for("Hijab"))
        self.assertEqual("bag", slot_for("Bags"))
        self.assertEqual("accessory", slot_for("Accessories"))
        self.assertEqual("hijab", slot_for("Scarves"))

        board = compose_board(pieces)
        pixels = set(board.getdata())
        for color in palette.values():
            self.assertTrue(
                any(max(abs(pixel[index] - color[index]) for index in range(3)) <= 10 for pixel in pixels),
                f"Expected a rendered color close to {color}",
            )

    def test_outerwear_layers_over_inner_top_and_bottom(self):
        red_top = Image.new("RGBA", (100, 140), (0, 0, 0, 0))
        ImageDraw.Draw(red_top).rectangle((15, 15, 84, 125), fill=(210, 35, 52, 255))
        blue_coat = Image.new("RGBA", (100, 150), (0, 0, 0, 0))
        ImageDraw.Draw(blue_coat).rectangle((8, 8, 91, 140), fill=(34, 78, 165, 255))
        black_bottom = Image.new("RGBA", (100, 180), (0, 0, 0, 0))
        ImageDraw.Draw(black_bottom).rectangle((25, 8, 74, 170), fill=(25, 25, 25, 255))

        board = compose_board([
            ("Tops", red_top),
            ("Bottoms", black_bottom),
            ("Outerwear", blue_coat),
        ])

        shirt_pixel = board.getpixel((450, 420))
        coat_pixel = board.getpixel((380, 420))
        self.assertLessEqual(max(abs(shirt_pixel[index] - (210, 35, 52)[index]) for index in range(3)), 15)
        self.assertEqual((34, 78, 165), coat_pixel)


if __name__ == "__main__":
    unittest.main()
