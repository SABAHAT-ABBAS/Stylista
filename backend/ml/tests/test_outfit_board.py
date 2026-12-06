import sys
import unittest
from pathlib import Path

from PIL import Image

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.outfit_board import compose_board, _grid_layout  # noqa: E402


class OutfitBoardTests(unittest.TestCase):
    def test_western_desi_layers_and_accessories_all_keep_separate_visible_cards(self):
        categories = [
            "Tops",
            "Bottoms",
            "Shoes",
            "Outerwear",
            "Dupatta",
            "Kurta (Men)",
            "Shalwar",
            "Khussa",
            "Accessories",
            "Bags",
        ]
        colors = [
            (210, 35, 52),
            (34, 78, 165),
            (235, 190, 40),
            (38, 135, 90),
            (130, 45, 155),
            (230, 105, 35),
            (30, 145, 165),
            (180, 90, 50),
            (80, 95, 110),
            (220, 115, 145),
        ]
        pieces = [
            (category, Image.new("RGBA", (90, 140), color + (255,)))
            for category, color in zip(categories, colors)
        ]

        board = compose_board(pieces)
        visible_colors = {
            color: count
            for count, color in (board.getcolors(board.width * board.height) or [])
        }

        for color in colors:
            self.assertGreater(visible_colors.get(color, 0), 1000)

        _, boxes = _grid_layout(len(pieces))
        self.assertEqual(len(pieces), len(boxes))
        for index, (left, top, right, bottom) in enumerate(boxes):
            self.assertGreater(right, left)
            self.assertGreater(bottom, top)
            for other_left, other_top, other_right, other_bottom in boxes[index + 1 :]:
                overlaps = (
                    left < other_right
                    and right > other_left
                    and top < other_bottom
                    and bottom > other_top
                )
                self.assertFalse(overlaps)


if __name__ == "__main__":
    unittest.main()
