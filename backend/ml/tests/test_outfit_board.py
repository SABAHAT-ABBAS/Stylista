import sys
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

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
        self.assertEqual("top", slot_for("Tops", "Button-down shirt"))
        self.assertEqual("layer", slot_for("Tops", "Knit sweater"))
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
        self.assertEqual("scarf", slot_for("Scarves"))
        self.assertEqual("scarf", slot_for("Accessories", "Wool muffler"))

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

        board = compose_board(
            [
                ("Tops", red_top),
                ("Bottoms", black_bottom),
                ("Outerwear", blue_coat),
            ],
            variation="open",
        )

        shirt_pixel = board.getpixel((450, 420))
        coat_pixel = board.getpixel((380, 420))
        self.assertLessEqual(max(abs(shirt_pixel[index] - (210, 35, 52)[index]) for index in range(3)), 15)
        self.assertEqual((34, 78, 165), coat_pixel)

    def test_editorial_board_wears_layers_hijab_and_muffler_with_the_base_outfit(self):
        shirt = Image.new("RGBA", (60, 100), (0, 0, 0, 0))
        ImageDraw.Draw(shirt).rectangle((12, 8, 47, 90), fill=(210, 35, 52, 255))
        jeans = Image.new("RGBA", (60, 120), (0, 0, 0, 0))
        ImageDraw.Draw(jeans).rectangle((15, 5, 44, 115), fill=(34, 78, 165, 255))
        jacket = Image.new("RGBA", (60, 105), (0, 0, 0, 0))
        ImageDraw.Draw(jacket).rectangle((5, 5, 54, 100), fill=(205, 115, 35, 255))
        hijab = Image.new("RGBA", (60, 70), (0, 0, 0, 0))
        ImageDraw.Draw(hijab).rectangle((5, 2, 54, 65), fill=(130, 55, 155, 255))
        muffler = Image.new("RGBA", (80, 35), (30, 145, 160, 255))

        board = compose_board([
            ("Tops", "Cotton shirt", shirt),
            ("Bottoms", "Jeans", jeans),
            ("Outerwear", "Light jacket", jacket),
            ("Hijab", "Everyday hijab", hijab),
            ("Accessories", "Wool muffler", muffler),
        ])

        def contains_color(color, box):
            x0, y0, x1, y1 = box
            return any(
                max(abs(pixel[channel] - color[channel]) for channel in range(3)) <= 10
                for pixel in board.crop(box).getdata()
            )

        def color_bounds(color):
            points = [
                (index % board.width, index // board.width)
                for index, pixel in enumerate(board.getdata())
                if max(abs(pixel[channel] - color[channel]) for channel in range(3)) <= 10
            ]
            self.assertTrue(points, f"Expected rendered color {color}")
            return (
                min(x for x, _ in points),
                min(y for _, y in points),
                max(x for x, _ in points) + 1,
                max(y for _, y in points) + 1,
            )

        self.assertTrue(contains_color((205, 115, 35), (250, 300, 650, 700)))
        self.assertTrue(contains_color((210, 35, 52), (350, 300, 550, 650)))
        self.assertTrue(contains_color((130, 55, 155), (150, 44, 750, 350)))
        self.assertTrue(contains_color((30, 145, 160), (150, 120, 750, 500)))
        hijab_bounds = color_bounds((130, 55, 155))
        muffler_bounds = color_bounds((30, 145, 160))
        self.assertLess(hijab_bounds[3], 380, "Hijab should stay near the head and shoulders.")
        self.assertLess(muffler_bounds[3], 430, "Muffler should stay near the neckline.")

    def test_blazer_and_cardigan_layer_over_the_shirt_in_wear_order(self):
        shirt = Image.new("RGBA", (70, 100), (0, 0, 0, 0))
        ImageDraw.Draw(shirt).rectangle((12, 8, 57, 92), fill=(210, 35, 52, 255))
        cardigan = Image.new("RGBA", (75, 110), (0, 0, 0, 0))
        ImageDraw.Draw(cardigan).rectangle((7, 5, 68, 105), fill=(35, 145, 75, 255))
        blazer = Image.new("RGBA", (80, 120), (0, 0, 0, 0))
        ImageDraw.Draw(blazer).rectangle((5, 5, 74, 115), fill=(34, 78, 165, 255))
        trousers = Image.new("RGBA", (70, 120), (0, 0, 0, 0))
        ImageDraw.Draw(trousers).rectangle((10, 5, 59, 115), fill=(30, 30, 30, 255))

        board = compose_board([
            ("Tops", "Cotton shirt", shirt),
            ("Bottoms", "Trousers", trousers),
            ("Tops", "Tailored blazer", blazer),
            ("Outerwear", "Soft cardigan", cardigan),
        ])
        main_outfit = board.crop((44, 44, 570, 1156))
        for color in ((210, 35, 52), (35, 145, 75), (34, 78, 165), (30, 30, 30)):
            self.assertTrue(
                any(
                    max(abs(pixel[channel] - color[channel]) for channel in range(3)) <= 10
                    for pixel in main_outfit.getdata()
                ),
                f"The layered outfit omitted garment color {color}",
            )

    def test_sweater_and_jacket_are_both_styled_when_no_regular_top_is_selected(self):
        sweater = Image.new("RGBA", (70, 100), (0, 0, 0, 0))
        ImageDraw.Draw(sweater).rectangle((5, 5, 64, 94), fill=(220, 40, 55, 255))
        jacket = Image.new("RGBA", (80, 110), (0, 0, 0, 0))
        ImageDraw.Draw(jacket).rectangle((5, 5, 74, 104), fill=(35, 75, 165, 255))
        trousers = Image.new("RGBA", (70, 130), (0, 0, 0, 0))
        ImageDraw.Draw(trousers).rectangle((10, 5, 59, 124), fill=(30, 120, 65, 255))

        board = compose_board([
            ("Tops", "Navy sweater", sweater),
            ("Outerwear", "Black jacket", jacket),
            ("Bottoms", "Wide-leg jeans", trousers),
        ])
        main_outfit = board.crop((44, 44, 570, 1156))

        def contains_color(image, color):
            return any(
                max(abs(pixel[channel] - color[channel]) for channel in range(3)) <= 10
                for pixel in image.getdata()
            )

        self.assertTrue(contains_color(main_outfit, (220, 40, 55)))
        self.assertTrue(contains_color(main_outfit, (35, 75, 165)))
        self.assertTrue(contains_color(main_outfit, (30, 120, 65)))

    def test_shalwar_starts_below_the_top_without_being_overlapped(self):
        blouse = Image.new("RGBA", (100, 140), (0, 0, 0, 0))
        ImageDraw.Draw(blouse).rectangle((10, 10, 89, 130), fill=(210, 35, 52, 255))
        shalwar = Image.new("RGBA", (100, 180), (0, 0, 0, 0))
        ImageDraw.Draw(shalwar).rectangle((20, 5, 79, 175), fill=(34, 78, 165, 255))

        board = compose_board([
            ("Tops", "Traditional blouse", blouse),
            ("Shalwar", "Pink shalwar", shalwar),
        ])

        self.assertEqual((210, 35, 52), board.getpixel((450, 500)))
        self.assertEqual((34, 78, 165), board.getpixel((450, 550)))

    def test_styling_variations_reuse_the_same_pieces_and_change_the_composition(self):
        shirt = Image.new("RGBA", (100, 140), (0, 0, 0, 0))
        ImageDraw.Draw(shirt).rectangle((20, 10, 79, 125), fill=(210, 35, 52, 255))
        jeans = Image.new("RGBA", (100, 180), (0, 0, 0, 0))
        ImageDraw.Draw(jeans).rectangle((25, 5, 74, 170), fill=(34, 78, 165, 255))
        coat = Image.new("RGBA", (100, 150), (0, 0, 0, 0))
        ImageDraw.Draw(coat).rectangle((10, 5, 89, 140), fill=(205, 115, 35, 255))
        pieces = [
            ("Tops", "Cotton top", shirt),
            ("Bottoms", "Wide-leg jeans", jeans),
            ("Outerwear", "Wool coat", coat),
        ]

        boards = {
            variation: compose_board(pieces, variation=variation)
            for variation in ("editorial", "layered", "open", "front-tuck")
        }
        for variation, board in boards.items():
            self.assertEqual((900, 1200), board.size, variation)
            for color in ((210, 35, 52), (34, 78, 165), (205, 115, 35)):
                self.assertTrue(
                    any(
                        max(abs(pixel[index] - color[index]) for index in range(3)) <= 15
                        for pixel in board.getdata()
                    ),
                    f"{variation} omitted selected garment color {color}",
                )

        for variation in ("layered", "open", "front-tuck"):
            self.assertIsNotNone(ImageChops.difference(boards["editorial"], boards[variation]).getbbox())

        open_overshirt = compose_board(
            [
                ("Tops", "Button-down shirt", coat),
                ("Tops", "Fitted tank", shirt),
                ("Bottoms", "Wide-leg jeans", jeans),
            ],
            variation="open",
        )
        regular_pairing = compose_board(
            [
                ("Tops", "Button-down shirt", coat),
                ("Tops", "Fitted tank", shirt),
                ("Bottoms", "Wide-leg jeans", jeans),
            ],
            variation="editorial",
        )
        self.assertIsNotNone(ImageChops.difference(open_overshirt, regular_pairing).getbbox())

if __name__ == "__main__":
    unittest.main()
