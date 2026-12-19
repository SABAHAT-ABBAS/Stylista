import sys
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.outfit_board import (  # noqa: E402
    BACKGROUND,
    _tight,
    compose_board,
)
from inference.outfit_composer import slot_for  # noqa: E402


def color_bounds(
    image: Image.Image,
    color: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    points = [
        (index % image.width, index // image.width)
        for index, pixel in enumerate(image.getdata())
        if max(abs(pixel[channel] - color[channel]) for channel in range(3)) <= 12
    ]
    if not points:
        raise AssertionError(f"Expected rendered color {color}")
    return (
        min(x for x, _ in points),
        min(y for _, y in points),
        max(x for x, _ in points) + 1,
        max(y for _, y in points) + 1,
    )


def pixel_matches(
    image: Image.Image,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> bool:
    return max(
        abs(channel - target)
        for channel, target in zip(image.getpixel((x, y)), color)
    ) <= 12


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
        self.assertEqual("layer", slot_for("Tops", "Hoodie"))
        self.assertEqual("layer", slot_for("Tops", "Sleeveless vest"))
        self.assertEqual("layer", slot_for("Tops", "Shrug"))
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
        self.assertEqual("scarf", slot_for("Accessories", "Printed shawl"))
        self.assertEqual("hijab", slot_for("Headwear"))

        board = compose_board(pieces)
        pixels = set(board.getdata())
        for color in palette.values():
            self.assertTrue(
                any(max(abs(pixel[index] - color[index]) for index in range(3)) <= 10 for pixel in pixels),
                f"Expected a rendered color close to {color}",
            )
        self.assertGreater(color_bounds(board, palette["Hijab"])[0], int(900 * 0.62))
        self.assertGreater(color_bounds(board, palette["Scarves"])[0], int(900 * 0.62))

    def test_tight_crop_includes_a_disconnected_collar_component(self):
        garment = Image.new("RGBA", (100, 140), (0, 0, 0, 0))
        draw = ImageDraw.Draw(garment)
        draw.rectangle((20, 25, 79, 125), fill=(240, 230, 210, 255))
        draw.rectangle((35, 5, 64, 18), fill=(240, 230, 210, 255))

        self.assertEqual((60, 121), _tight(garment).size)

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

    def test_coats_cardigans_blazers_and_jackets_share_open_layer_geometry(self):
        red = (210, 35, 52)
        blue = (34, 78, 165)
        shirt = Image.new("RGBA", (160, 220), (0, 0, 0, 0))
        ImageDraw.Draw(shirt).polygon(
            [(54, 18), (106, 18), (132, 42), (159, 68), (143, 125),
             (119, 108), (110, 208), (50, 208), (41, 108), (17, 125),
             (1, 68), (28, 42)],
            fill=red + (255,),
        )
        layer = Image.new("RGBA", (170, 210), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(
            [(57, 14), (113, 14), (139, 38), (169, 68), (151, 105),
             (128, 84), (121, 196), (49, 196), (42, 84), (19, 105),
             (1, 68), (31, 38)],
            fill=blue + (255,),
        )

        names = (
            "Black jacket",
            "Black coat",
            "Charcoal coat",
            "Off-white cardigan",
            "Tailored blazer",
        )
        boards = [
            compose_board([
                ("Tops", "Charcoal shirt", shirt),
                ("Outerwear", name, layer),
            ])
            for name in names
        ]
        reference = boards[0]
        for name, board in zip(names[1:], boards[1:]):
            self.assertIsNone(
                ImageChops.difference(reference, board).getbbox(),
                f"{name} must use the same aligned front-opening composition as a jacket.",
            )

        layer_box = color_bounds(reference, blue)
        chest_y = layer_box[1] + int((layer_box[3] - layer_box[1]) * 0.48)
        neckline_y = layer_box[1] + int((layer_box[3] - layer_box[1]) * 0.2)
        center_x = (layer_box[0] + layer_box[2]) // 2
        self.assertTrue(
            pixel_matches(reference, center_x, neckline_y, red),
            "The inner neckline should be visible inside the outerwear collar.",
        )
        visible_shirt_columns = [
            x
            for x in range(layer_box[0], layer_box[2])
            if pixel_matches(reference, x, chest_y, red)
        ]
        self.assertGreater(
            max(visible_shirt_columns) - min(visible_shirt_columns) + 1,
            int((layer_box[2] - layer_box[0]) * 0.25),
            "The inner shirt should show through a broad front opening, not a narrow strip.",
        )

        source_box = _tight(layer).getchannel("A").getbbox()
        source_ratio = (source_box[2] - source_box[0]) / (source_box[3] - source_box[1])
        rendered_ratio = (layer_box[2] - layer_box[0]) / (layer_box[3] - layer_box[1])
        self.assertAlmostEqual(
            rendered_ratio,
            source_ratio,
            delta=0.025,
            msg="Outerwear must retain its source aspect ratio.",
        )

    def test_full_body_underlayer_stays_continuous_through_the_outerwear_opening(self):
        red = (220, 210, 190)
        blue = (115, 105, 70)
        body = Image.new("RGBA", (180, 400), (0, 0, 0, 0))
        ImageDraw.Draw(body).polygon(
            [(65, 12), (115, 12), (145, 44), (175, 70), (150, 155),
             (120, 132), (112, 390), (68, 390), (60, 132), (30, 155),
             (5, 70), (35, 44)],
            fill=red + (255,),
        )
        coat = Image.new("RGBA", (190, 250), (0, 0, 0, 0))
        ImageDraw.Draw(coat).polygon(
            [(64, 10), (126, 10), (151, 42), (188, 78), (168, 122),
             (143, 98), (137, 238), (53, 238), (47, 98), (22, 122),
             (2, 78), (39, 42)],
            fill=blue + (255,),
        )

        board = compose_board([
            ("Dresses", "Black jumpsuit", body),
            ("Outerwear", "Charcoal coat", coat),
        ])
        body_box = color_bounds(board, red)
        coat_box = color_bounds(board, blue)
        center_x = (coat_box[0] + coat_box[2]) // 2
        for fraction in (0.25, 0.45, 0.65, 0.82):
            y = body_box[1] + int((body_box[3] - body_box[1]) * fraction)
            self.assertTrue(
                pixel_matches(board, center_x, y, red),
                f"The jumpsuit should stay visible and continuous at {fraction:.0%} of its length.",
            )
        self.assertGreater(
            body_box[3],
            coat_box[1],
            "The full-body garment must remain present beneath the coat through its hem.",
        )

    def test_long_coat_keeps_trousers_visible_through_open_front_and_shoes_present(self):
        sweater = Image.new("RGBA", (100, 150), (230, 230, 230, 255))
        trousers = Image.new("RGBA", (100, 180), (25, 70, 180, 255))
        coat = Image.new("RGBA", (110, 190), (115, 105, 70, 255))
        shoes = Image.new("RGBA", (100, 45), (145, 45, 50, 255))

        board = compose_board([
            ("Tops", "Wool sweater", sweater),
            ("Bottoms", "Wide-leg trousers", trousers),
            ("Outerwear", "Long wool coat", coat),
            ("Shoes", "Leather shoes", shoes),
        ])

        coat_box = color_bounds(board, (115, 105, 70))
        center_x = (coat_box[0] + coat_box[2]) // 2
        trouser_box = color_bounds(board, (25, 70, 180))
        visible_through_opening = any(
            pixel_matches(board, center_x, y, (25, 70, 180))
            for y in range(max(coat_box[1], trouser_box[1]), min(coat_box[3], trouser_box[3]))
        )
        self.assertTrue(
            visible_through_opening,
            "Trousers should show through the open coat center.",
        )
        shirt_box = color_bounds(board, (230, 230, 230))
        gap_y = (shirt_box[3] + trouser_box[1]) // 2
        self.assertTrue(
            pixel_matches(board, center_x, gap_y, (115, 105, 70)),
            "Keep the coat opaque where neither the shirt nor trousers provide an underlay.",
        )
        self.assertTrue(color_bounds(board, (145, 45, 50)))

    def test_short_coat_preserves_top_and_trouser_visibility(self):
        top = Image.new("RGBA", (100, 130), (210, 35, 52, 255))
        trousers = Image.new("RGBA", (100, 180), (34, 78, 165, 255))
        coat = Image.new("RGBA", (105, 145), (35, 115, 75, 255))

        board = compose_board([
            ("Tops", "Cotton top", top),
            ("Bottoms", "Straight trousers", trousers),
            ("Outerwear", "Short coat", coat),
        ])

        coat_box = color_bounds(board, (35, 115, 75))
        center_x = (coat_box[0] + coat_box[2]) // 2
        trouser_box = color_bounds(board, (34, 78, 165))
        self.assertTrue(
            any(
                pixel_matches(board, center_x, y, (34, 78, 165))
                for y in range(max(coat_box[1], trouser_box[1]), min(coat_box[3], trouser_box[3]))
            ),
            "The short coat should not cover trousers through its open center.",
        )
        self.assertTrue(color_bounds(board, (210, 35, 52)))

    def test_coat_scales_to_long_dress_without_hiding_its_open_center_or_hem(self):
        dress = Image.new("RGBA", (400, 900), (220, 210, 190, 255))
        coat = Image.new("RGBA", (360, 800), (115, 105, 70, 255))

        board = compose_board([
            ("Dresses", "Long striped dress", dress),
            ("Outerwear", "Beige coat", coat),
        ])

        dress_box = color_bounds(board, (220, 210, 190))
        coat_box = color_bounds(board, (115, 105, 70))
        self.assertGreater(
            coat_box[3] - coat_box[1],
            int((dress_box[3] - dress_box[1]) * 0.85),
            "The coat should scale up to suit a long dress underneath.",
        )
        self.assertTrue(
            any(
                pixel_matches(board, (coat_box[0] + coat_box[2]) // 2, y, (220, 210, 190))
                for y in range(coat_box[1], coat_box[3])
            ),
            "The dress should remain visible through the coat's open center.",
        )
        self.assertTrue(
            any(
                pixel_matches(board, (coat_box[0] + coat_box[2]) // 2, y, (220, 210, 190))
                for y in range(max(dress_box[1], dress_box[3] - 8), dress_box[3])
            ),
            "The dress must remain intact through its hem beneath the coat.",
        )

    def test_sweater_layer_keeps_shirt_collar_sleeves_and_hem_visible(self):
        shirt = Image.new("RGBA", (120, 180), (0, 0, 0, 0))
        shirt_draw = ImageDraw.Draw(shirt)
        shirt_draw.polygon(
            [(40, 18), (80, 18), (98, 36), (118, 45), (105, 105), (94, 95),
             (90, 170), (30, 170), (26, 95), (15, 105), (2, 45), (22, 36)],
            fill=(220, 80, 125, 255),
        )
        shirt_draw.polygon(
            [(43, 16), (60, 32), (77, 16), (70, 42), (50, 42)],
            fill=(220, 80, 125, 255),
        )

        sweater = Image.new("RGBA", (120, 180), (0, 0, 0, 0))
        ImageDraw.Draw(sweater).polygon(
            [(35, 24), (48, 24), (60, 43), (72, 24), (85, 24), (100, 43),
             (82, 61), (77, 150), (43, 150), (38, 61), (20, 43)],
            fill=(35, 55, 95, 255),
        )

        board = compose_board([
            ("Tops", "Button-down shirt", shirt),
            ("Tops", "Sleeveless sweater", sweater),
        ])

        shirt_box = color_bounds(board, (220, 80, 125))
        sweater_box = color_bounds(board, (35, 55, 95))
        self.assertLess(
            shirt_box[1],
            sweater_box[1],
            "The shirt collar should extend above the sweater.",
        )
        self.assertLess(
            shirt_box[0],
            sweater_box[0],
            "The shirt sleeves should show beside the sweater.",
        )
        self.assertGreater(
            shirt_box[2],
            sweater_box[2],
            "The shirt sleeves should show beside the sweater.",
        )
        self.assertGreater(
            shirt_box[3],
            sweater_box[3],
            "The shirt hem should extend below the sweater.",
        )

    def test_button_down_can_be_tucked_or_untucked_with_bottom(self):
        shirt = Image.new("RGBA", (100, 150), (190, 45, 65, 255))
        trousers = Image.new("RGBA", (100, 180), (35, 80, 170, 255))
        pieces = [
            ("Tops", "Button-down shirt", shirt),
            ("Bottoms", "Straight trousers", trousers),
        ]

        untucked = compose_board(pieces, variation="editorial")
        tucked = compose_board(pieces, variation="front-tuck")

        self.assertTrue(color_bounds(untucked, (190, 45, 65)))
        self.assertTrue(color_bounds(tucked, (190, 45, 65)))
        self.assertTrue(color_bounds(tucked, (35, 80, 170)))
        self.assertIsNotNone(ImageChops.difference(untucked, tucked).getbbox())

    def test_open_button_down_shows_inner_top_and_trousers(self):
        shirt = Image.new("RGBA", (100, 155), (35, 120, 75, 255))
        inner_top = Image.new("RGBA", (80, 115), (225, 175, 55, 255))
        trousers = Image.new("RGBA", (100, 180), (35, 80, 170, 255))

        board = compose_board([
            ("Tops", "Button-down shirt", shirt),
            ("Tops", "Fitted inner top", inner_top),
            ("Bottoms", "Wide-leg trousers", trousers),
        ], variation="open")

        shirt_box = color_bounds(board, (35, 120, 75))
        center_x = (shirt_box[0] + shirt_box[2]) // 2
        inner_box = color_bounds(board, (225, 175, 55))
        self.assertTrue(
            any(
                pixel_matches(board, center_x, y, (225, 175, 55))
                for y in range(max(shirt_box[1], inner_box[1]), min(shirt_box[3], inner_box[3]))
            ),
            "The inner top should remain visible through the open shirt front.",
        )
        self.assertTrue(color_bounds(board, (35, 80, 170)))

    def test_editorial_board_keeps_hijab_and_muffler_in_the_side_column(self):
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
        self.assertTrue(contains_color((210, 35, 52), (100, 300, 500, 700)))
        hijab_bounds = color_bounds((130, 55, 155))
        muffler_bounds = color_bounds((30, 145, 160))
        self.assertGreaterEqual(hijab_bounds[0], 582)
        self.assertGreaterEqual(muffler_bounds[0], 582)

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

    def test_regular_shirt_and_trousers_overlap_at_the_waist(self):
        shirt = Image.new("RGBA", (70, 140), (210, 35, 52, 255))
        trousers = Image.new("RGBA", (100, 180), (34, 78, 165, 255))

        board = compose_board([
            ("Tops", "Button-down shirt", shirt),
            ("Bottoms", "Straight trousers", trousers),
        ])

        shirt_box = color_bounds(board, (210, 35, 52))
        trouser_box = color_bounds(board, (34, 78, 165))
        self.assertLess(
            trouser_box[1],
            shirt_box[3],
            "The shirt hem and trouser waistband should overlap instead of leaving a gap.",
        )
        self.assertGreater(
            trouser_box[3],
            shirt_box[3],
            "The trousers should remain visible below the shirt.",
        )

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
