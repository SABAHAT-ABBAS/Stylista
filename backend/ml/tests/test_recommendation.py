import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.category_inference import resolve_categories, resolve_category  # noqa: E402
from inference.recommendation import (  # noqa: E402
    FeedbackProfile,
    PreferenceExample,
    WardrobeItem,
    generate_candidates,
    match_inspiration,
    normalize_occasion,
    recommend_outfits,
    zero_shot_category,
)
from inference.structural_validation import validate_outfit_structure  # noqa: E402


def _check(names, complete=False):
    return validate_outfit_structure(
        names, resolve_categories(names), require_complete=complete
    )


def _vec(index: int) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[index] = 1.0
    return v


def _item(
    item_id,
    category,
    index=None,
    color="#224488",
    formality=0,
    style=None,
):
    return WardrobeItem(
        item_id=item_id,
        category_name=category,
        label=f"{category} {item_id}",
        embedding=_vec(index if index is not None else item_id),
        color_hex=color,
        formality=formality,
        style_name=style,
    )


def _fake_predict(features):
    # Deterministic stand-in for LightGBM: higher clip similarity -> higher score.
    score = float(np.clip(0.5 + 0.5 * (features["clip_cosine_mean"] or 0.0), 0, 1))
    return {"compatibility_class": int(score >= 0.5), "score": score}


class StructuralValidationTests(unittest.TestCase):
    INVALID = [
        ["Saree", "Tops"],
        ["Saree", "Bottoms"],
        ["Gown", "Kurti", "Shalwar"],
        ["Lehenga", "Palazzo", "Saree Blouse"],
        ["Khussa", "Shoes", "Kurti", "Shalwar"],
        ["Dresses", "Bottoms"],
        ["Dresses", "Tops"],
        ["Dresses", "Dresses"],
        ["Shalwar Kameez", "Shalwar"],
        ["Shalwar Kameez", "Bottoms"],
        ["Shalwar Kameez", "Kurti"],
        ["Shalwar Kameez", "Dresses"],
        ["Tops", "Kurti", "Bottoms"],
        ["Kameez", "Tops"],
        ["Shalwar", "Bottoms", "Tops"],
        ["Shoes", "Shoes", "Tops", "Bottoms"],
        ["Shoes", "Bags"],
        ["Shoes"],
        ["Outerwear", "Outerwear", "Tops", "Bottoms"],
        ["Dupatta", "Dupatta", "Kameez", "Shalwar"],
        ["Bags", "Bags", "Dresses"],
    ]
    VALID = [
        ["Saree", "Saree Blouse"],
        ["Saree", "Saree Blouse", "Petticoat"],
        ["Gown", "Shalwar", "Dupatta"],
        ["Sherwani", "Shalwar", "Khussa"],
        ["Lehenga", "Saree Blouse", "Dupatta"],
        ["Kurta (Men)", "Shalwar", "Waistcoat"],
        ["Suit", "Tops"],
        ["Kurti", "Palazzo"],
        ["Tops", "Bottoms"],
        ["Tops", "Bottoms", "Shoes"],
        ["Tops", "Bottoms", "Outerwear"],
        ["Dresses", "Shoes"],
        ["Dresses", "Outerwear"],
        ["Shalwar Kameez", "Dupatta"],
        ["Shalwar Kameez", "Shoes"],
        ["Kurti", "Shalwar"],
        ["Kameez", "Shalwar", "Dupatta"],
        ["Kurti", "Bottoms", "Shoes"],
        ["Tops", "Shalwar"],
    ]

    def test_invalid_combinations_are_rejected(self):
        for names in self.INVALID:
            with self.subTest(names=names):
                self.assertFalse(_check(names)["is_valid"])

    def test_valid_combinations_pass(self):
        for names in self.VALID:
            with self.subTest(names=names):
                result = _check(names, complete=True)
                self.assertTrue(result["is_valid"], result["issues"])

    def test_partial_outfits_fail_only_when_complete_required(self):
        for names in (["Tops", "Shoes"], ["Bottoms", "Shoes"], ["Tops", "Outerwear"]):
            with self.subTest(names=names):
                self.assertTrue(_check(names)["is_valid"])
                self.assertFalse(_check(names, complete=True)["is_valid"])

    def test_ethnic_ensembles_allow_outerwear_but_reject_unrelated_tops(self):
        jacket = validate_outfit_structure(
            ["Sherwani", "Outerwear"],
            ["all-body", "outerwear"],
            item_labels=["Wool sherwani", "Tailored coat"],
            require_complete=True,
        )
        self.assertTrue(jacket["is_valid"], jacket["issues"])
        self.assertTrue(
            any("different fashion contexts" in warning for warning in jacket["warnings"])
        )

        casual_top = validate_outfit_structure(
            ["Lehenga", "Tops"],
            ["bottoms", "tops"],
            item_labels=["Lehenga", "Basic T-shirt"],
            item_styles=["festive", "casual"],
            item_formality=[2, 0],
        )
        self.assertFalse(casual_top["is_valid"])

        blouse = validate_outfit_structure(
            ["Lehenga", "Tops", "Dupatta"],
            ["bottoms", "tops", "scarves"],
            item_labels=["Lehenga", "Matching blouse", "Dupatta"],
            item_styles=["festive", "festive", "festive"],
            item_formality=[2, 2, 2],
            model_labels=[None, "WOMEN-Blouses_Shirts", None],
            require_complete=True,
        )
        self.assertTrue(blouse["is_valid"], blouse["issues"])


class RecommendationTests(unittest.TestCase):
    def test_every_candidate_is_structurally_valid_and_from_wardrobe(self):
        wardrobe = [
            _item(1, "Tops"), _item(2, "Tops"), _item(3, "Bottoms"),
            _item(4, "Shalwar"), _item(5, "Dresses"), _item(6, "Shoes"),
            _item(7, "Shalwar Kameez"), _item(8, "Dupatta"), _item(9, "Outerwear"),
            _item(10, "Kurti"), _item(11, "Bags"),
        ]
        ids = {item.item_id for item in wardrobe}
        candidates, _ = generate_candidates(wardrobe)
        self.assertGreater(len(candidates), 10)
        for candidate in candidates:
            combo = candidate["items"]
            names = [item.category_name for item in combo]
            self.assertIn(len(combo), (2, 3, 4))
            self.assertTrue(set(i.item_id for i in combo) <= ids)
            self.assertTrue(_check(names, complete=True)["is_valid"], names)

    def test_not_enough_clothes_returns_helpful_message(self):
        result = recommend_outfits([_item(1, "Tops"), _item(2, "Shoes")], _fake_predict)
        self.assertEqual([], result["recommendations"])
        self.assertIn("bottom", result["message"].lower())

        result = recommend_outfits([_item(1, "Bottoms")], _fake_predict)
        self.assertIn("top", result["message"].lower())

    def test_disliked_outfit_is_suppressed_when_neutral_outfits_exist(self):
        wardrobe = [_item(1, "Tops", 0), _item(2, "Bottoms", 0), _item(3, "Bottoms", 5)]
        result = recommend_outfits(wardrobe, _fake_predict, piece_counts=[2])
        top = result["recommendations"][0]
        self.assertEqual([1, 2], top["item_ids"])  # identical embeddings rank first

        feedback = FeedbackProfile(disliked={frozenset({1, 2})})
        result = recommend_outfits(
            wardrobe, _fake_predict, feedback=feedback, piece_counts=[2]
        )
        self.assertEqual([1, 2], top["item_ids"])
        self.assertNotEqual(
            [1, 2], result["recommendations"][0]["item_ids"],
            "An exact dislike should move below neutral valid alternatives.",
        )
        self.assertNotIn([1, 2], [r["item_ids"] for r in result["recommendations"]])
        self.assertTrue(result["recommendations"])
        self.assertTrue(all(
            _check([item.category_name for item in wardrobe if item.item_id in r["item_ids"]],
                   complete=True)["is_valid"]
            for r in result["recommendations"]
        ))

    def test_preferences_adapt_progressively_without_hard_exclusion(self):
        wardrobe = [
            _item(1, "Tops", 0, color="#AA2222"),
            _item(2, "Tops", 1, color="#AA2222"),
            _item(3, "Bottoms", 0, color="#224488"),
            _item(4, "Bottoms", 2, color="#224488"),
        ]
        def rank_of(result, ids):
            return next(r["rank_score"] for r in result["recommendations"] if r["item_ids"] == ids)

        before = recommend_outfits(
            wardrobe, _fake_predict, piece_counts=[2], max_results=20
        )
        example = PreferenceExample(
            item_key=frozenset({1, 3}),
            liked=True,
            categories=frozenset({"tops", "bottoms"}),
            colors=frozenset({"#aa2222", "#224488"}),
            template="Top + bottom (+ layer)",
            outfit_style="western",
        )
        once = recommend_outfits(
            wardrobe, _fake_predict,
            feedback=FeedbackProfile(preference_examples=[example]),
            piece_counts=[2], max_results=20,
        )
        repeated = recommend_outfits(
            wardrobe, _fake_predict,
            feedback=FeedbackProfile(preference_examples=[
                example,
                PreferenceExample(
                    item_key=frozenset({2, 3}), liked=True,
                    categories=example.categories, colors=example.colors,
                    template=example.template, outfit_style=example.outfit_style,
                ),
                PreferenceExample(
                    item_key=frozenset({1, 4}), liked=True,
                    categories=example.categories, colors=example.colors,
                    template=example.template, outfit_style=example.outfit_style,
                ),
            ]),
            piece_counts=[2], max_results=20,
        )

        base_score = rank_of(before, [1, 3])
        once_score = rank_of(once, [1, 3])
        repeated_score = rank_of(repeated, [1, 3])
        self.assertGreater(once_score, base_score)
        self.assertGreater(repeated_score, once_score)
        self.assertLessEqual(repeated_score - base_score, 0.45)
        self.assertIn([1, 3], [r["item_ids"] for r in repeated["recommendations"]])

    def test_occasion_changes_ranking(self):
        wardrobe = [
            _item(1, "Tops", 0), _item(2, "Bottoms", 0),
            _item(3, "Kurti", 1), _item(4, "Shalwar", 1),
        ]

        def text_embedder(prompts):
            return np.stack([_vec(1) for _ in prompts])  # "festive" lives on axis 1

        plain = recommend_outfits(wardrobe, _fake_predict, piece_counts=[2])
        festive = recommend_outfits(
            wardrobe, _fake_predict, occasion="Festive",
            text_embedder=text_embedder, piece_counts=[2],
        )
        self.assertEqual([3, 4], festive["recommendations"][0]["item_ids"])
        self.assertNotEqual(
            [r["item_ids"] for r in plain["recommendations"]],
            [r["item_ids"] for r in festive["recommendations"]],
        )

    def test_inspiration_reports_only_closest_matches(self):
        wardrobe = [_item(1, "Tops", 0), _item(2, "Tops", 3), _item(3, "Bottoms", 4)]
        result = match_inspiration(_vec(0), wardrobe)
        tops = next(g for g in result["groups"] if g["category"] == "tops")
        self.assertTrue(tops["has_close_match"])
        self.assertEqual(1, tops["matches"][0]["item_id"])
        self.assertEqual([1], [match["item_id"] for match in tops["matches"]])
        self.assertNotIn("bottoms", [group["category"] for group in result["groups"]])
        self.assertTrue(all(
            match["similarity"] >= 0.55
            for group in result["groups"]
            for match in group["matches"]
        ))
        self.assertEqual([1, 3], result["suggested_outfit_item_ids"])

    def test_inspiration_caps_closest_matches_per_slot_and_total(self):
        wardrobe = [
            *[_item(item_id, "Tops", 0) for item_id in range(1, 6)],
            *[_item(item_id, "Bottoms", 0) for item_id in range(6, 11)],
            *[_item(item_id, "Scarves", 0) for item_id in range(11, 16)],
            _item(16, "Dresses", 0),
        ]
        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(0),
                "lower": _vec(0),
                "finishing": _vec(0),
            },
            inspiration_region_palettes={
                "upper": ("#224488",),
                "lower": ("#224488",),
                "finishing": ("#224488",),
                "whole": ("#224488",),
            },
        )
        matches = [match for group in result["groups"] for match in group["matches"]]
        self.assertLessEqual(len(matches), 8)
        self.assertLessEqual(
            sum(
                len(group["matches"])
                for group in result["groups"]
                if group["category"] in {"tops", "outerwear"}
            ),
            3,
        )
        self.assertTrue(all(match["match_type"] == "close_match" for match in matches))

    def test_layering_detection_compares_regions_with_layer_prompts(self):
        from inference.inspiration_features import detect_layering_slots

        prompt_embeddings = np.asarray([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ], dtype=np.float32)

        self.assertEqual(
            ("outerwear",),
            detect_layering_slots(
                np.asarray([1.0, 0.0], dtype=np.float32),
                prompt_embeddings,
            ),
        )

    def test_detected_outerwear_layer_is_required_when_a_close_wardrobe_match_exists(self):
        wardrobe = [
            WardrobeItem(
                item_id=61,
                category_name="Tops",
                label="Ivory shirt",
                embedding=_vec(1),
                color_hex="#F5F5F0",
                style_name="western",
            ),
            WardrobeItem(
                item_id=62,
                category_name="Bottoms",
                label="Navy trousers",
                embedding=_vec(2),
                color_hex="#193796",
                style_name="western",
            ),
            WardrobeItem(
                item_id=63,
                category_name="Tops",
                label="Ivory cardigan",
                embedding=_vec(1),
                color_hex="#F5F5F0",
                style_name="western",
            ),
        ]
        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(1),
                "lower": _vec(2),
            },
            inspiration_region_palettes={
                "upper": ("#F5F5F0",),
                "lower": ("#193796",),
            },
            inspiration_silhouette="separates",
            inspiration_style="western",
            inspiration_layering_slots=("outerwear",),
        )

        self.assertEqual({61, 62, 63}, set(result["suggested_outfit_item_ids"]))
        self.assertEqual(["outerwear"], result["detected_layering_slots"])
        self.assertEqual([], result["missing_layering_slots"])

    def test_low_quality_reference_and_clashing_pair_are_not_suggested(self):
        wardrobe = [
            _item(71, "Tops", 1, "#FF0000", style="western"),
            _item(72, "Bottoms", 2, "#00FF00", style="western"),
        ]
        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(0),
                "lower": _vec(0),
            },
            inspiration_region_palettes={
                "whole": ("#000000",),
                "upper": ("#000000",),
                "lower": ("#000000",),
            },
            inspiration_silhouette="separates",
            inspiration_style="western",
        )

        self.assertEqual([], result["suggested_outfit_item_ids"])

    def test_inspiration_uses_dominant_color_to_break_clip_ties(self):
        wardrobe = [
            _item(1, "Tops", index=0, color="#C81E28"),
            _item(2, "Tops", index=0, color="#224488"),
        ]

        result = match_inspiration(
            _vec(0), wardrobe, inspiration_color_hex="#C81E28"
        )

        self.assertEqual(1, result["groups"][0]["matches"][0]["item_id"])

    def test_inspiration_scores_outerwear_against_upper_region(self):
        wardrobe = [
            _item(51, "Outerwear", index=1, color="#C81E28", style="western"),
            _item(52, "Outerwear", index=0, color="#228844", style="western"),
        ]

        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(1),
                "finishing": _vec(0),
            },
            inspiration_region_palettes={
                "upper": ("#C81E28",),
                "finishing": ("#228844",),
            },
            inspiration_silhouette="separates",
            inspiration_style="western",
        )

        outerwear = next(
            group for group in result["groups"] if group["category"] == "outerwear"
        )
        self.assertEqual(51, outerwear["matches"][0]["item_id"])

    def test_inspiration_assembles_the_closest_style_palette_and_formality(self):
        wardrobe = [
            _item(1, "Tops", 0, "#C81E28", formality=2, style="desi"),
            _item(2, "Bottoms", 1, "#8B1E2D", formality=2, style="desi"),
            _item(3, "Tops", 5, "#224488", formality=0, style="western"),
            _item(4, "Bottoms", 6, "#111111", formality=0, style="western"),
        ]

        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_color_hexes=["#C81E28", "#8B1E2D"],
            inspiration_formality=2.5,
            inspiration_style="desi",
        )

        self.assertEqual({1, 2}, set(result["suggested_outfit_item_ids"]))

    def test_fusion_inspiration_can_keep_a_visual_match_rejected_by_default_rules(self):
        shirt = WardrobeItem(
            item_id=71,
            category_name="Tops",
            label="Western button-down shirt",
            embedding=_vec(1),
            color_hex="#F5F5F0",
            style_name="western",
        )
        shalwar = WardrobeItem(
            item_id=72,
            category_name="Shalwar",
            label="Traditional shalwar",
            embedding=_vec(2),
            color_hex="#193796",
            style_name="desi",
        )

        result = match_inspiration(
            _vec(0),
            [shirt, shalwar],
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(1),
                "lower": _vec(2),
            },
            inspiration_region_palettes={
                "upper": ("#F5F5F0",),
                "lower": ("#193796",),
            },
            inspiration_silhouette="separates",
            inspiration_style="fusion",
        )

        self.assertEqual({71, 72}, set(result["suggested_outfit_item_ids"]))

    def test_inspiration_ranks_slot_swaps_by_region_and_valid_outfit_fit(self):
        wardrobe = [
            _item(1, "Tops", 0, "#C81E28", style="western"),
            _item(2, "Tops", 1, "#F5F5F0", style="western"),
            _item(3, "Bottoms", 2, "#193796", style="western"),
        ]

        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(1),
                "lower": _vec(2),
            },
            inspiration_region_palettes={
                "upper": ("#F5F5F0",),
                "lower": ("#193796",),
            },
            inspiration_silhouette="separates",
            inspiration_style="western",
        )

        self.assertEqual({2, 3}, set(result["suggested_outfit_item_ids"]))
        tops = next(group for group in result["groups"] if group["category"] == "tops")
        self.assertEqual(2, tops["matches"][0]["item_id"])
        self.assertEqual([2], [match["item_id"] for match in tops["matches"]])

    def test_inspiration_surfaces_exact_multicolor_shirt_after_three_candidates(self):
        wardrobe = [
            _item(index, "Tops", 1, color, style="western")
            for index, color in (
                (1, "#C81E28"),
                (2, "#224488"),
                (3, "#228844"),
                (4, "#111111"),
            )
        ]
        exact_shirt = WardrobeItem(
            item_id=5,
            category_name="Shirt",
            label="Ivory shirt",
            embedding=_vec(0),
            color_hex="#111111",
            color_name="Black",
            db_color="Ivory / black",
            style_name="western",
            color_palette_hexes=("#F5F5F0", "#111111"),
            color_palette_names=("White", "Black"),
            color_palette_rgb=((245, 245, 240), (17, 17, 17)),
            color_palette_weights=(0.85, 0.15),
        )
        bottom = _item(6, "Bottoms", 2, "#193796", style="western")
        wardrobe.extend((exact_shirt, bottom))

        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(0),
                "lower": _vec(2),
            },
            inspiration_region_palettes={
                "upper": ("#F5F5F0",),
                "lower": ("#193796",),
            },
            inspiration_region_palette_names={
                "upper": ("White",),
                "lower": ("Blue",),
            },
            inspiration_region_palette_weights={
                "upper": (1.0,),
                "lower": (1.0,),
            },
            inspiration_silhouette="separates",
            inspiration_style="western",
        )

        tops = next(group for group in result["groups"] if group["category"] == "tops")
        self.assertEqual(5, tops["matches"][0]["item_id"])
        self.assertIn(5, [match["item_id"] for match in tops["matches"]])
        self.assertEqual("close_match", tops["matches"][0]["match_type"])
        self.assertIn(5, result["suggested_outfit_item_ids"])

    def test_dominant_yellow_upper_color_prefers_yellow_shirt_to_charcoal_blouse(self):
        yellow_shirt = WardrobeItem(
            item_id=1,
            category_name="Tops",
            label="Yellow shirt",
            embedding=_vec(0),
            color_hex="#F5CD2D",
            color_name="Yellow",
            db_color="Yellow",
            model_label="WOMEN-Blouses_Shirts",
        )
        charcoal_blouse = WardrobeItem(
            item_id=2,
            category_name="Tops",
            label="Charcoal blouse",
            embedding=_vec(0),
            color_hex="#454545",
            color_name="Charcoal",
            db_color="charcoal",
            model_label="WOMEN-Sweatshirts_Hoodies",
        )
        jeans = WardrobeItem(
            item_id=3,
            category_name="Bottoms",
            label="Navy jeans",
            embedding=_vec(1),
            color_hex="#14233D",
            color_name="Navy",
            db_color="navy",
            model_label="jeans",
        )

        result = match_inspiration(
            _vec(0),
            [yellow_shirt, charcoal_blouse, jeans],
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(0),
                "lower": _vec(1),
            },
            inspiration_region_palettes={
                "upper": ("#F5CD2D",),
                "lower": ("#14233D",),
            },
            inspiration_region_palette_names={
                "upper": ("Yellow",),
                "lower": ("Navy",),
            },
            inspiration_region_palette_weights={
                "upper": (1.0,),
                "lower": (1.0,),
            },
            inspiration_structure="two-piece",
            inspiration_garments={"top": "shirt", "bottom": "jeans"},
        )

        tops = next(group for group in result["groups"] if group["category"] == "tops")
        self.assertEqual(1, tops["matches"][0]["item_id"])

    def test_inspiration_ranks_visual_color_match_ahead_of_style_and_formality(self):
        wardrobe = [
            *(
                _item(
                    item_id,
                    "Tops",
                    index=item_id,
                    color=color,
                    formality=3,
                    style="desi",
                )
                for item_id, color in (
                    (1, "#C81E28"),
                    (2, "#224488"),
                    (3, "#228844"),
                    (4, "#111111"),
                    (5, "#D87820"),
                )
            ),
            WardrobeItem(
                item_id=6,
                category_name="Shirt",
                label="Exact ivory shirt",
                embedding=_vec(0),
                color_hex="#F5F5F0",
                color_name="White",
                style_name="western",
                formality=0,
            ),
            _item(7, "Bottoms", index=2, color="#193796", style="desi"),
        ]

        with self.assertLogs("inference.recommendation", level="DEBUG") as logs:
            result = match_inspiration(
                _vec(0),
                wardrobe,
                inspiration_region_embeddings={
                    "whole": _vec(0),
                    "upper": _vec(0),
                    "lower": _vec(2),
                },
                inspiration_region_palettes={
                    "upper": ("#F5F5F0",),
                    "lower": ("#193796",),
                },
                inspiration_silhouette="separates",
                inspiration_formality=3,
                inspiration_style="fusion",
            )

        tops = next(group for group in result["groups"] if group["category"] == "tops")
        self.assertEqual(6, tops["matches"][0]["item_id"])
        self.assertLessEqual(len(tops["matches"]), 3)
        self.assertIn(6, result["suggested_outfit_item_ids"])
        self.assertIn("Inspiration wardrobe top-5", "\n".join(logs.output))

    def test_inspiration_matches_upper_and_lower_regions_not_background_palette(self):
        from PIL import Image

        from inference.inspiration_features import regions_from_masks

        pixels = np.full((100, 60, 3), (30, 180, 40), dtype=np.uint8)
        pixels[15:48, 18:42] = (245, 245, 240)
        pixels[48:92, 18:42] = (25, 55, 150)
        foreground = np.zeros((100, 60), dtype=bool)
        upper = np.zeros_like(foreground)
        lower = np.zeros_like(foreground)
        foreground[15:92, 18:42] = True
        upper[15:48, 18:42] = True
        lower[48:92, 18:42] = True
        image = Image.fromarray(pixels, "RGB")
        try:
            regions, silhouette = regions_from_masks(
                image, foreground, upper_mask=upper, lower_mask=lower,
            )
        finally:
            image.close()
            for region in regions.values():
                region.image.close()

        self.assertEqual("separates", silhouette)
        self.assertNotIn("#1EB428", regions["whole"].palette)
        self.assertNotIn("#1EB428", regions["upper"].palette)
        self.assertNotIn("#1EB428", regions["lower"].palette)

        wardrobe = [
            _item(11, "Tops", 1, "#F5F5F0"),
            _item(12, "Bottoms", 2, "#193796"),
            _item(13, "Tops", 3, "#C81E28"),
            _item(14, "Bottoms", 4, "#238C28"),
        ]
        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(1),
                "lower": _vec(2),
            },
            inspiration_region_palettes={
                "whole": ("#F5F5F0", "#193796"),
                "upper": ("#F5F5F0",),
                "lower": ("#193796",),
            },
            inspiration_silhouette=silhouette,
        )

        self.assertEqual({11, 12}, set(result["suggested_outfit_item_ids"]))

    def test_full_body_mask_preserves_pastel_clothing_and_ignores_small_mislabelled_piece(self):
        from PIL import Image

        from inference.inspiration_features import regions_from_masks

        pixels = np.full((220, 180, 3), (35, 35, 35), dtype=np.uint8)
        pixels[20:200, 20:120] = (238, 230, 215)
        pixels[55:130, 132:165] = (190, 115, 125)
        foreground = np.zeros((220, 180), dtype=bool)
        lower = np.zeros_like(foreground)
        lower[65:73, 142:150] = True
        full = np.zeros_like(foreground)
        full[20:200, 20:120] = True
        image = Image.fromarray(pixels, "RGB")
        try:
            regions, silhouette = regions_from_masks(
                image,
                foreground,
                lower_mask=lower,
                full_mask=full,
            )
        finally:
            image.close()

        try:
            self.assertEqual("full_body", silhouette)
            self.assertIn("#EEE6D7", regions["whole"].palette)
            self.assertIn("#BE737D", regions["whole"].palette)
            self.assertIn("#BE737D", regions["finishing"].palette)
            self.assertNotIn("#BE737D", regions["lower"].palette)
            self.assertAlmostEqual(
                1.0,
                sum(regions["whole"].palette_weights),
                places=5,
            )
        finally:
            for region in regions.values():
                region.image.close()

    def test_inspiration_finishing_slot_matches_separate_accessory_palette(self):
        wardrobe = [
            _item(41, "Scarves", 0, "#BE737D"),
            _item(42, "Scarves", 0, "#888F85"),
        ]
        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "finishing": _vec(0),
            },
            inspiration_region_palettes={
                "whole": ("#888F85",),
                "finishing": ("#BE737D",),
            },
            inspiration_region_palette_weights={
                "whole": (1.0,),
                "finishing": (1.0,),
            },
        )

        scarf_group = next(
            group for group in result["groups"] if group["category"] == "scarves"
        )
        self.assertEqual(41, scarf_group["matches"][0]["item_id"])

    def test_inspiration_prefers_matching_finishing_piece_without_diluting_core_match(self):
        wardrobe = [
            _item(51, "Shalwar Kameez", 0, "#888F85", formality=2, style="desi"),
            _item(52, "Dupatta", 0, "#BE737D", formality=2, style="desi"),
            _item(53, "Dupatta", 0, "#888F85", formality=2, style="desi"),
        ]
        with patch("inference.recommendation.MAX_CANDIDATES", 1):
            result = match_inspiration(
                _vec(0),
                wardrobe,
                inspiration_region_embeddings={
                    "whole": _vec(0),
                    "finishing": _vec(0),
                },
                inspiration_region_palettes={
                    "whole": ("#888F85",),
                    "finishing": ("#BE737D",),
                },
                inspiration_region_palette_weights={
                    "whole": (1.0,),
                    "finishing": (1.0,),
                },
                inspiration_silhouette="full_body",
                inspiration_style="desi",
            )

        self.assertEqual({51, 52}, set(result["suggested_outfit_item_ids"]))

    def test_inspiration_palette_weights_favor_dominant_role_colors(self):
        wardrobe = [
            _item(31, "Tops", 0, "#EEE9DF"),
            _item(32, "Tops", 0, "#D81B60"),
            _item(33, "Bottoms", 1, "#222222"),
        ]
        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_region_embeddings={
                "whole": _vec(0),
                "upper": _vec(0),
                "lower": _vec(1),
            },
            inspiration_region_palettes={
                "whole": ("#EEE9DF", "#D81B60", "#222222"),
                "upper": ("#EEE9DF", "#D81B60"),
                "lower": ("#222222",),
            },
            inspiration_region_palette_weights={
                "whole": (0.65, 0.05, 0.30),
                "upper": (0.95, 0.05),
                "lower": (1.0,),
            },
            inspiration_silhouette="separates",
        )

        top_group = next(group for group in result["groups"] if group["category"] == "tops")
        self.assertEqual(31, top_group["matches"][0]["item_id"])
        self.assertIn(31, result["suggested_outfit_item_ids"])
        self.assertIn(33, result["suggested_outfit_item_ids"])

    def test_inspiration_clip_preprocessing_preserves_portrait_frame(self):
        import torch
        from PIL import Image

        from inference.clip_inference import extract_clip_embeddings_from_images

        class FakeProcessor:
            sizes = []

            def __call__(self, *, images, return_tensors):
                self.sizes = [image.size for image in images]
                return {"pixel_values": torch.ones((len(images), 3, 224, 224))}

        class FakeVisionModel:
            def __call__(self, *, pixel_values):
                return type(
                    "VisionOutput",
                    (),
                    {"pooler_output": torch.ones((len(pixel_values), 512))},
                )()

        class FakeModel:
            vision_model = FakeVisionModel()

            @staticmethod
            def visual_projection(pooled):
                return pooled

        processor = FakeProcessor()
        image = Image.new("RGB", (300, 700), "white")
        try:
            with patch(
                "inference.clip_inference._load_clip",
                return_value=(processor, FakeModel()),
            ):
                embeddings = extract_clip_embeddings_from_images(
                    [image],
                    preserve_frame=True,
                )
        finally:
            image.close()

        self.assertEqual([(700, 700)], processor.sizes)
        self.assertEqual((1, 512), embeddings.shape)

    def test_inspiration_clip_preprocessing_trims_transparent_cutout_padding(self):
        import torch
        from PIL import Image, ImageDraw

        from inference.clip_inference import extract_clip_embeddings_from_images

        class FakeProcessor:
            sizes = []

            def __call__(self, *, images, return_tensors):
                self.sizes = [image.size for image in images]
                return {"pixel_values": torch.ones((len(images), 3, 224, 224))}

        class FakeVisionModel:
            def __call__(self, *, pixel_values):
                return type(
                    "VisionOutput",
                    (),
                    {"pooler_output": torch.ones((len(pixel_values), 512))},
                )()

        class FakeModel:
            vision_model = FakeVisionModel()

            @staticmethod
            def visual_projection(pooled):
                return pooled

        processor = FakeProcessor()
        image = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((80, 10, 119, 89), fill=(180, 40, 50, 255))
        try:
            with patch(
                "inference.clip_inference._load_clip",
                return_value=(processor, FakeModel()),
            ):
                embeddings = extract_clip_embeddings_from_images(
                    [image],
                    preserve_frame=True,
                    trim_transparent=True,
                )
        finally:
            image.close()

        self.assertEqual([(80, 80)], processor.sizes)
        self.assertEqual((1, 512), embeddings.shape)

    def test_full_body_inspiration_prefers_matching_garment_silhouette(self):
        wardrobe = [
            _item(21, "Dresses", 0, "#B52B36", formality=2),
            _item(22, "Tops", 0, "#B52B36", formality=2),
            _item(23, "Bottoms", 0, "#B52B36", formality=2),
            _item(24, "Bottoms", 0, "#111111", formality=0),
        ]

        result = match_inspiration(
            _vec(0),
            wardrobe,
            inspiration_color_hexes=("#B52B36",),
            inspiration_region_embeddings={"whole": _vec(0)},
            inspiration_region_palettes={"whole": ("#B52B36",)},
            inspiration_silhouette="full_body",
            inspiration_formality=2,
        )

        self.assertIn(21, result["suggested_outfit_item_ids"])
        self.assertNotIn(24, result["suggested_outfit_item_ids"])

    def test_occasion_normalization_is_case_and_alias_insensitive(self):
        for value in ("CASUAL", " wedding ", "FUNERAL", "Janaza"):
            normalized = normalize_occasion(value)
            expected = "Funeral" if value.lower().strip() == "janaza" else value.strip().title()
            self.assertEqual(expected, normalized)

    def test_zero_shot_category_picks_closest_prompt(self):
        names = ["Tops", "Shoes", "Kurti"]

        def text_embedder(prompts):
            return np.stack([_vec(i) for i in range(len(prompts))])

        ranked = zero_shot_category(_vec(2), names, text_embedder)
        self.assertEqual("Kurti", ranked[0]["category_name"])
        self.assertAlmostEqual(1.0, sum(r["confidence"] for r in ranked), places=5)


class TemplateRecommenderTests(unittest.TestCase):
    def _w(self, item_id, category, model_label=None, color="#224488", busy=0.2, formality=0, index=None):
        return WardrobeItem(
            item_id=item_id, category_name=category, label=f"{category} {item_id}",
            embedding=_vec(index if index is not None else item_id), color_hex=color,
            model_label=model_label, busy=busy, formality=formality,
        )

    def test_three_by_three_wardrobe_returns_diverse_outfits(self):
        wardrobe = [
            *(self._w(item_id, "Tops", index=item_id) for item_id in range(1, 4)),
            *(self._w(item_id, "Bottoms", index=item_id) for item_id in range(4, 7)),
        ]

        result = recommend_outfits(
            wardrobe, _fake_predict, max_results=5, piece_counts=[2]
        )
        recommendations = result["recommendations"]
        top_ids = {item.item_id for item in wardrobe[:3]}
        bottom_ids = {item.item_id for item in wardrobe[3:]}

        self.assertEqual(5, len(recommendations))
        self.assertEqual(5, len({frozenset(outfit["item_ids"]) for outfit in recommendations}))
        core_signatures = {
            frozenset(
                item_id
                for item_id, category in zip(outfit["item_ids"], outfit["categories"])
                if category in ("tops", "bottoms", "all-body")
            )
            for outfit in recommendations
        }
        self.assertEqual(len(recommendations), len(core_signatures))
        used_ids = [item_id for outfit in recommendations for item_id in outfit["item_ids"]]
        for item_id in top_ids | bottom_ids:
            self.assertLessEqual(used_ids.count(item_id), 2)
        self.assertEqual(top_ids, set(used_ids) & top_ids)
        self.assertEqual(bottom_ids, set(used_ids) & bottom_ids)

    def test_five_tops_and_four_bottoms_are_exposed_across_recommendations(self):
        tops = [self._w(item_id, "Tops", index=0) for item_id in range(1, 6)]
        bottoms = [self._w(item_id, "Bottoms", index=0) for item_id in range(6, 10)]
        wardrobe = [*tops, *bottoms]

        result = recommend_outfits(
            wardrobe, _fake_predict, max_results=8, piece_counts=[2]
        )

        used_ids = {
            item_id for entry in result["recommendations"] for item_id in entry["item_ids"]
        }
        self.assertEqual({item.item_id for item in tops}, used_ids & {
            item.item_id for item in tops
        })
        self.assertEqual({item.item_id for item in bottoms}, used_ids & {
            item.item_id for item in bottoms
        })

    def test_six_tops_and_five_bottoms_are_exposed_across_recommendations(self):
        tops = [self._w(item_id, "Tops", index=0) for item_id in range(1, 7)]
        bottoms = [self._w(item_id, "Bottoms", index=0) for item_id in range(7, 12)]

        result = recommend_outfits(
            [*tops, *bottoms], _fake_predict, max_results=8, piece_counts=[2]
        )
        outfits = result["recommendations"]
        used_ids = {item_id for entry in outfits for item_id in entry["item_ids"]}

        self.assertEqual(8, len(outfits))
        self.assertEqual({item.item_id for item in tops}, used_ids & {
            item.item_id for item in tops
        })
        self.assertEqual({item.item_id for item in bottoms}, used_ids & {
            item.item_id for item in bottoms
        })
        self.assertEqual(
            len(outfits), len({frozenset(entry["item_ids"]) for entry in outfits})
        )

    def test_variation_seed_is_reproducible_and_changes_tied_recommendations(self):
        wardrobe = [
            *(self._w(item_id, "Tops", index=0) for item_id in range(1, 4)),
            *(self._w(item_id, "Bottoms", index=0) for item_id in range(4, 7)),
        ]

        def recommend(seed):
            return recommend_outfits(
                wardrobe, _fake_predict, max_results=1, piece_counts=[2],
                variation_seed=seed,
            )["recommendations"][0]["item_ids"]

        self.assertEqual(recommend(41), recommend(41))
        self.assertNotEqual(recommend(41), recommend(42))

    def test_refresh_rotates_through_unseen_cores_and_styles_before_repeating(self):
        wardrobe = [
            *(self._w(item_id, "Tops", "WOMEN-Blouses_Shirts", formality=2, index=0)
              for item_id in range(1, 6)),
            *(self._w(item_id, "Bottoms", "WOMEN-Pants", formality=2, index=0)
              for item_id in range(6, 11)),
            *(self._w(item_id, "Kurti", "women_kurta", formality=2, index=1)
              for item_id in range(11, 14)),
            *(self._w(item_id, "Shalwar", "leggings_and_salwars", formality=2, index=1)
              for item_id in range(14, 17)),
            self._w(17, "Outerwear", "WOMEN-Jackets_Coats", formality=2, index=2),
        ]

        def recommend(history=(), max_results=1):
            return recommend_outfits(
                wardrobe,
                _fake_predict,
                occasion="Wedding",
                max_results=max_results,
                piece_counts=[2, 3],
                recently_shown=history,
            )["recommendations"]

        first = recommend()
        second = recommend([
            {"item_ids": entry["item_ids"], "style": entry["style"]}
            for entry in first
        ])
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertNotEqual(
            frozenset(first[0]["item_ids"]),
            frozenset(second[0]["item_ids"]),
        )
        narrow_wardrobe = [self._w(30, "Tops"), self._w(31, "Bottoms")]
        only_outfit = recommend_outfits(
            narrow_wardrobe, _fake_predict, occasion="Casual", piece_counts=[2]
        )["recommendations"]
        repeated = recommend_outfits(
            narrow_wardrobe,
            _fake_predict,
            occasion="Casual",
            piece_counts=[2],
            recently_shown=[
                {"item_ids": entry["item_ids"], "style": entry["style"]}
                for entry in only_outfit
            ],
        )["recommendations"]
        self.assertEqual(1, len(only_outfit))
        self.assertEqual([], repeated)

    def test_suggestions_rank_different_garments_for_casual_and_formal(self):
        from inference.recommendation import _target_formality

        wardrobe = [
            *(self._w(item_id, "Tops", color="#AA2222", formality=0, index=0)
              for item_id in range(1, 4)),
            *(self._w(
                item_id, "Tops", model_label="WOMEN-Blouses_Shirts",
                color="#AA2222", formality=2, index=1,
            )
              for item_id in range(4, 6)),
            *(self._w(item_id, "Bottoms", color="#224488", formality=0, index=0)
              for item_id in range(6, 8)),
            *(self._w(
                item_id, "Bottoms", model_label="WOMEN-Pants",
                color="#224488", formality=2, index=1,
            )
              for item_id in range(8, 10)),
        ]

        def occasion_embeddings(prompts):
            axis = 0 if "casual" in prompts[0].lower() else 1
            return np.stack([_vec(axis)])

        casual = recommend_outfits(
            wardrobe, _fake_predict, occasion="Casual",
            text_embedder=occasion_embeddings, max_results=6, piece_counts=[2],
        )["recommendations"]
        formal = recommend_outfits(
            wardrobe, _fake_predict, occasion="Formal",
            text_embedder=occasion_embeddings, max_results=6, piece_counts=[2],
        )["recommendations"]

        self.assertNotEqual(
            [frozenset(entry["item_ids"]) for entry in casual],
            [frozenset(entry["item_ids"]) for entry in formal],
        )
        self.assertTrue(set(casual[0]["item_ids"]) & {1, 2, 3})
        self.assertTrue(set(casual[0]["item_ids"]) & {6, 7})
        self.assertTrue(set(formal[0]["item_ids"]) & {4, 5})
        self.assertTrue(set(formal[0]["item_ids"]) & {8, 9})
        self.assertEqual(1.0, _target_formality("Work"))
        self.assertEqual(1.5, _target_formality("Party/Event"))
        self.assertEqual(0.5, _target_formality("Travel"))

    def test_wedding_and_formal_prioritize_suitable_core_items(self):
        from inference.recommendation import _target_formality, occasion_kind

        wardrobe = [
            self._w(1, "Tops", "WOMEN-Tees_Tanks", formality=0, index=0),
            self._w(2, "Tops", "WOMEN-Blouses_Shirts", formality=0, index=0),
            self._w(3, "Bottoms", "WOMEN-Denim", formality=0, index=0),
            self._w(4, "Bottoms", "WOMEN-Pants", formality=0, index=0),
            self._w(5, "Kurti", "women_kurta", formality=2, index=1),
            self._w(6, "Shalwar", "leggings_and_salwars", formality=2, index=1),
            self._w(7, "Dupatta", "dupattas", formality=2, index=1),
            self._w(8, "Tops", "WOMEN-Blouses_Shirts", formality=1, index=1),
            self._w(9, "Bottoms", "WOMEN-Pants", formality=1, index=1),
        ]

        casual = recommend_outfits(
            wardrobe, _fake_predict, occasion="Casual", max_results=6,
        )["recommendations"]
        wedding = recommend_outfits(
            wardrobe, _fake_predict, occasion="Wedding", max_results=20,
        )["recommendations"]
        formal = recommend_outfits(
            wardrobe, _fake_predict, occasion="Formal", max_results=20,
        )["recommendations"]

        self.assertTrue(casual)
        self.assertTrue(wedding)
        self.assertTrue(formal)
        self.assertNotEqual(
            {frozenset(entry["item_ids"]) for entry in casual},
            {frozenset(entry["item_ids"]) for entry in wedding},
        )
        for recommendations in (casual, wedding):
            core_signatures = {
                frozenset(
                    item_id for item_id, category in zip(
                        entry["item_ids"], entry["categories"]
                    )
                    if category in ("tops", "bottoms", "all-body")
                )
                for entry in recommendations
            }
            self.assertEqual(len(recommendations), len(core_signatures))
        self.assertTrue(all(
            not ({5, 6, 7} & set(entry["item_ids"])) for entry in casual
        ))
        self.assertTrue(all(
            not ({8, 9} <= set(entry["item_ids"])) for entry in casual
        ))
        self.assertTrue(any({5, 6} <= set(entry["item_ids"]) for entry in wedding))
        self.assertTrue(all(
            not ({8, 9} <= set(entry["item_ids"])) for entry in wedding
        ))
        wedding_priority = next(
            entry for entry in wedding if {5, 6} <= set(entry["item_ids"])
        )
        self.assertTrue(all(
            not ({1, 3} <= set(entry["item_ids"])) for entry in wedding
        ))

        formal_priority = next(
            entry for entry in formal if {8, 9} <= set(entry["item_ids"])
        )
        self.assertTrue(all(
            not ({1, 3} <= set(entry["item_ids"])) for entry in formal
        ))
        self.assertEqual(2.5, _target_formality("WEDDING"))
        self.assertEqual("desi", occasion_kind("wedding"))

    def test_core_combinations_are_generated_before_finishing_piece_variants(self):
        tops = [self._w(item_id, "Tops") for item_id in range(1, 6)]
        bottoms = [self._w(item_id, "Bottoms") for item_id in range(6, 10)]
        finishing = [
            self._w(item_id, category)
            for category, start in (("Shoes", 10), ("Bags", 30), ("Accessories", 50))
            for item_id in range(start, start + 20)
        ]

        candidates, _ = generate_candidates(
            [*tops, *bottoms, *finishing], piece_counts=[2, 3, 4]
        )

        core_pairs = {
            frozenset(item.item_id for item in candidate["items"])
            for candidate in candidates
            if len(candidate["items"]) == 2
            and all(item.category_name in ("Tops", "Bottoms") for item in candidate["items"])
        }
        self.assertEqual(5 * 4, len(core_pairs))

    def test_recommendations_add_available_shoes_bags_and_accessories(self):
        wardrobe = [
            self._w(1, "Tops"),
            self._w(2, "Bottoms"),
            self._w(3, "Shoes"),
            self._w(4, "Bags"),
            self._w(5, "Accessories"),
        ]

        candidates, _ = generate_candidates(wardrobe, piece_counts=[3])
        category_sets = [
            {item.category_name.lower() for item in candidate["items"]}
            for candidate in candidates
        ]

        self.assertTrue(any("shoes" in categories for categories in category_sets))
        self.assertTrue(any("bags" in categories for categories in category_sets))
        self.assertTrue(any("accessories" in categories for categories in category_sets))
        recommendations = recommend_outfits(
            wardrobe, _fake_predict, max_results=1, variation_seed=17,
        )["recommendations"]
        self.assertEqual(1, len(recommendations))
        categories = set(recommendations[0]["categories"])
        self.assertTrue({"shoes", "tops", "bottoms"} <= categories)
        self.assertTrue(categories.intersection({"bags", "accessories", "scarves"}))

    def test_only_disliked_valid_combination_is_not_recommended(self):
        wardrobe = [self._w(1, "Tops"), self._w(2, "Bottoms")]
        disliked = recommend_outfits(
            wardrobe,
            _fake_predict,
            feedback=FeedbackProfile(disliked={frozenset({1, 2})}),
            piece_counts=[2],
        )

        self.assertEqual([], disliked["recommendations"])
        self.assertFalse(disliked["has_more"])

    def test_disliked_item_set_is_demoted_below_neutral_outfits_for_occasion(self):
        wardrobe = [
            *(self._w(item_id, "Tops", index=0, color="#AA2222") for item_id in range(1, 4)),
            *(self._w(item_id, "Bottoms", index=0, color="#224488") for item_id in range(4, 7)),
        ]
        baseline = recommend_outfits(
            wardrobe, _fake_predict, occasion="Casual",
            max_results=6, piece_counts=[2],
        )
        target = baseline["recommendations"][0]

        updated = recommend_outfits(
            wardrobe, _fake_predict, occasion="Casual",
            feedback=FeedbackProfile(disliked={frozenset(target["item_ids"])}),
            max_results=6, piece_counts=[2],
        )
        keys = [frozenset(entry["item_ids"]) for entry in updated["recommendations"]]

        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotEqual(frozenset(target["item_ids"]), keys[0])
        self.assertNotIn(frozenset(target["item_ids"]), keys)
        self.assertTrue(all(entry["style"] == "western" for entry in updated["recommendations"]))

    def test_desi_ensembles_are_generated(self):
        wardrobe = [
            self._w(1, "Saree", "saree", "#C81E28", 0.8, 2),
            self._w(2, "Saree Blouse", "blouse", "#C8A550", 0.3, 2),
            self._w(3, "Lehenga", "lehenga", "#B01E50", 0.9, 3),
            self._w(4, "Dupatta", "dupattas", "#F5F5F0", 0.2, 2),
            self._w(5, "Kurti", "women_kurta", "#EB78A5", 0.7, 1),
            self._w(6, "Shalwar", "leggings_and_salwars", "#F5F5F0", 0.1, 1),
            self._w(7, "Khussa", "mojaris_women", "#C8A550", 0.5, 2),
        ]
        result = recommend_outfits(wardrobe, _fake_predict, max_results=20)
        templates = {r["template"] for r in result["recommendations"]}
        self.assertIn("Saree + blouse", templates)
        self.assertIn("Lehenga + blouse + dupatta", templates)
        self.assertIn("Kurta + bottom (+ dupatta)", templates)
        for r in result["recommendations"]:
            names = [i.split(" ")[0] for i in r["labels"]]
            self.assertTrue(r["reasons"])
            self.assertTrue(_check([n if n != "Saree" else "Saree" for n in
                [next(w.category_name for w in wardrobe if w.item_id == i) for i in r["item_ids"]]],
                complete=True)["is_valid"])

    def test_model_label_used_only_when_it_agrees_with_category(self):
        from inference.recommendation import role_and_label

        kurta = self._w(1, "Kurta (Men)", "kurta_men")
        self.assertEqual("m_kurta", role_and_label(kurta)[0])
        edited = self._w(2, "Shalwar", "women_kurta")  # user corrected the category
        self.assertEqual("bottom_salwar", role_and_label(edited)[0])

    def test_occasion_prefers_matching_formality(self):
        wardrobe = [
            self._w(1, "Tops", "WOMEN-Tees_Tanks", formality=0, index=0),
            self._w(2, "Bottoms", "WOMEN-Denim", formality=0, index=0),
            self._w(3, "Kurti", "women_kurta", formality=2, index=0),
            self._w(4, "Shalwar", "leggings_and_salwars", formality=2, index=0),
        ]
        casual = recommend_outfits(wardrobe, _fake_predict, occasion="University", piece_counts=[2])
        festive = recommend_outfits(wardrobe, _fake_predict, occasion="Festive", piece_counts=[2])
        self.assertEqual([1, 2], casual["recommendations"][0]["item_ids"])
        self.assertEqual([3, 4], festive["recommendations"][0]["item_ids"])

    def test_wedding_surfaces_all_dresses_and_lehengas(self):
        from dataclasses import replace

        dresses = [
            self._w(item_id, "Dresses", "WOMEN-Dresses", formality=2, index=item_id)
            for item_id in range(1, 6)
        ]
        lehengas = [
            self._w(item_id, "Lehenga", "gowns", formality=2, index=item_id)
            for item_id in range(10, 14)
        ]
        blouse = self._w(20, "Tops", "WOMEN-Blouses_Shirts", formality=1)
        blouse = replace(blouse, label="Formal blouse (Tops)")
        dupatta = self._w(21, "Dupatta", "dupattas", formality=2)
        shoes = self._w(22, "Shoes", "mojaris_women", formality=1)
        bag = self._w(23, "Bags", "bags", formality=1)

        result = recommend_outfits(
            [*dresses, *lehengas, blouse, dupatta, shoes, bag],
            _fake_predict,
            occasion="Wedding",
            max_results=20,
        )
        shown_ids = {
            item_id for entry in result["recommendations"] for item_id in entry["item_ids"]
        }

        self.assertTrue({item.item_id for item in dresses} <= shown_ids)
        self.assertTrue({item.item_id for item in lehengas} <= shown_ids)
        self.assertTrue(all(22 in entry["item_ids"] for entry in result["recommendations"]))
        self.assertTrue(any(21 in entry["item_ids"] for entry in result["recommendations"]))
        self.assertTrue(any(23 in entry["item_ids"] for entry in result["recommendations"]))


class OccasionPriorityTests(unittest.TestCase):
    def _item(self, item_id, category, label, formality, style):
        return WardrobeItem(
            item_id=item_id,
            category_name=category,
            label=label,
            embedding=_vec(0),
            color_hex="#8B1E2D",
            formality=formality,
            style_name=style,
        )

    def test_wedding_prioritizes_owned_sari_over_a_casual_outfit(self):
        wardrobe = [
            self._item(1, "Saree / Sari", "Red wedding sari", 3, "desi"),
            self._item(2, "Saree Blouse", "Embroidered blouse", 2, "desi"),
            self._item(3, "Tops", "Basic cotton tee", 0, "western"),
            self._item(4, "Bottoms", "Everyday jeans", 0, "western"),
        ]

        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Wedding",
            max_results=10,
            piece_counts=[2],
        )["recommendations"]

        self.assertTrue(result)
        self.assertEqual({1, 2}, set(result[0]["item_ids"]))
        self.assertTrue(all(not {3, 4}.issubset(entry["item_ids"]) for entry in result))
        owned_ids = {item.item_id for item in wardrobe}
        outfit_keys = [frozenset(entry["item_ids"]) for entry in result]
        self.assertEqual(len(outfit_keys), len(set(outfit_keys)))
        self.assertTrue(all(set(entry["item_ids"]) <= owned_ids for entry in result))
        for entry in result:
            categories = [
                next(item.category_name for item in wardrobe if item.item_id == item_id)
                for item_id in entry["item_ids"]
            ]
            self.assertTrue(_check(categories, complete=True)["is_valid"])

        disliked = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Wedding",
            feedback=FeedbackProfile(disliked={frozenset({1, 2})}),
            max_results=10,
            piece_counts=[2],
        )["recommendations"]
        self.assertNotIn([1, 2], [entry["item_ids"] for entry in disliked])

    def test_strict_event_pages_return_only_eligible_unique_looks(self):
        wedding_items = [
            self._item(item_id, "Saree", f"Wedding saree {item_id}", 3, "festive")
            for item_id in range(1, 7)
        ] + [
            self._item(item_id, "Saree Blouse", f"Embroidered blouse {item_id}", 2, "festive")
            for item_id in range(101, 107)
        ] + [
            self._item(201, "Tops", "Basic everyday shirt", 0, "casual"),
            self._item(202, "Bottoms", "Everyday jeans", 0, "casual"),
            self._item(203, "Tops", "Graphic hoodie", 0, "casual"),
        ]
        first_page = recommend_outfits(
            wedding_items, _fake_predict, occasion="Wedding",
            max_results=5, piece_counts=[2], variation_seed=1,
        )
        self.assertEqual(5, len(first_page["recommendations"]))
        self.assertTrue(all(
            any(item_id in entry["item_ids"] for item_id in range(1, 7))
            for entry in first_page["recommendations"]
        ))
        self.assertTrue(all(
            set(entry["item_ids"]).isdisjoint({201, 202, 203})
            for entry in first_page["recommendations"]
        ))
        self.assertTrue(first_page["has_more"])

        second_page = recommend_outfits(
            wedding_items, _fake_predict, occasion="Wedding",
            max_results=5, piece_counts=[2], variation_seed=2,
            recently_shown=[
                {"item_ids": entry["item_ids"], "style": entry["style"]}
                for entry in first_page["recommendations"]
            ],
        )
        first_keys = {
            frozenset(entry["item_ids"]) for entry in first_page["recommendations"]
        }
        second_keys = {
            frozenset(entry["item_ids"]) for entry in second_page["recommendations"]
        }
        self.assertTrue(second_keys)
        self.assertLessEqual(len(second_keys), 5)
        self.assertTrue(first_keys.isdisjoint(second_keys))
        self.assertTrue(all(
            any(item_id in entry["item_ids"] for item_id in range(1, 7))
            for entry in second_page["recommendations"]
        ))
        self.assertTrue(all(
            set(entry["item_ids"]).isdisjoint({201, 202, 203})
            for entry in second_page["recommendations"]
        ))

        formal_items = [
            self._item(item_id, "Formal Shirt", f"Tailored formal shirt {item_id}", 2, "formal")
            for item_id in range(301, 307)
        ] + [
            self._item(item_id, "Formal Pants", f"Tailored formal trousers {item_id}", 2, "formal")
            for item_id in range(401, 407)
        ] + [
            self._item(501, "Tops", "Basic cotton tee", 0, "casual"),
            self._item(502, "Bottoms", "Casual jeans", 0, "casual"),
        ]
        formal = recommend_outfits(
            formal_items, _fake_predict, occasion="Formal",
            max_results=5, piece_counts=[2],
        )["recommendations"]
        self.assertEqual(5, len(formal))
        self.assertTrue(all(
            set(entry["item_ids"]).isdisjoint({501, 502}) for entry in formal
        ))
        self.assertTrue(all(
            any(item_id in entry["item_ids"] for item_id in range(301, 307))
            and any(item_id in entry["item_ids"] for item_id in range(401, 407))
            for entry in formal
        ))

        party_items = [
            self._item(item_id, "Party Top", f"Embellished party top {item_id}", 2, "party")
            for item_id in range(601, 607)
        ] + [
            self._item(item_id, "Party Skirt", f"Sequin party skirt {item_id}", 2, "party")
            for item_id in range(701, 707)
        ] + [
            self._item(801, "Tops", "Basic cotton tee", 0, "casual"),
            self._item(802, "Bottoms", "Everyday jeans", 0, "casual"),
        ]
        party = recommend_outfits(
            party_items, _fake_predict, occasion="Party",
            max_results=5, piece_counts=[2],
        )["recommendations"]
        self.assertEqual(5, len(party))
        self.assertTrue(all(
            set(entry["item_ids"]).isdisjoint({801, 802}) for entry in party
        ))
        self.assertTrue(all(
            any(item_id in entry["item_ids"] for item_id in range(601, 607))
            and any(item_id in entry["item_ids"] for item_id in range(701, 707))
            for entry in party
        ))

        insufficient = recommend_outfits(
            wedding_items[:2], _fake_predict, occasion="Wedding",
            max_results=5, piece_counts=[2],
        )["recommendations"]
        self.assertLess(len(insufficient), 5)

    def test_wedding_sari_survives_exposure_balancing_in_a_large_wardrobe(self):
        saree_id = 901
        shoes_id = 902
        wardrobe = [
            self._item(
                item_id, "Tops", f"Embroidered formal blouse {item_id}", 2, "western"
            )
            for item_id in range(1, 41)
        ]
        wardrobe.extend(
            self._item(
                item_id, "Bottoms", f"Tailored formal trousers {item_id}", 2, "western"
            )
            for item_id in range(41, 81)
        )
        wardrobe.extend([
            self._item(saree_id, "Saree", "Maroon bridal saree", 3, "desi"),
            self._item(shoes_id, "Shoes", "Formal wedding shoes", 2, "desi"),
        ])

        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Wedding",
            max_results=5,
            piece_counts=[2],
        )
        recommendations = result["recommendations"]
        owned_ids = {item.item_id for item in wardrobe}

        self.assertLessEqual(len(recommendations), 5)
        self.assertTrue(recommendations)
        self.assertTrue(any(saree_id in entry["item_ids"] for entry in recommendations))
        self.assertTrue(all(set(entry["item_ids"]) <= owned_ids for entry in recommendations))
        self.assertEqual(
            len(recommendations),
            len({frozenset(entry["item_ids"]) for entry in recommendations}),
        )

        rejected = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Wedding",
            feedback=FeedbackProfile(disliked={frozenset({saree_id, shoes_id})}),
            max_results=5,
            piece_counts=[2],
        )
        self.assertNotIn(
            frozenset({saree_id, shoes_id}),
            {frozenset(entry["item_ids"]) for entry in rejected["recommendations"]},
        )

    def test_wedding_uses_available_festive_items_without_saree_or_lehenga(self):
        wardrobe = [
            self._item(
                11,
                "Formal / Embroidered Shalwar Kameez",
                "Embroidered shalwar kameez",
                2,
                "desi",
            ),
            self._item(
                12,
                "Wedding-appropriate Dupatta",
                "Matching embroidered dupatta",
                2,
                "desi",
            ),
            self._item(13, "Khussa", "Festive khussa", 2, "desi"),
        ]

        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Wedding",
            max_results=10,
            piece_counts=[2, 3],
        )["recommendations"]

        self.assertTrue(result)
        self.assertTrue(any(11 in entry["item_ids"] for entry in result))
        self.assertTrue(any(12 in entry["item_ids"] for entry in result))
        self.assertTrue(all(
            not ({"saree", "lehenga"} & set(entry["categories"]))
            for entry in result
        ))
        owned_ids = {item.item_id for item in wardrobe}
        self.assertTrue(all(set(entry["item_ids"]) <= owned_ids for entry in result))

    def test_formal_prioritizes_formal_items_and_excludes_casual_outfits(self):
        wardrobe = [
            self._item(21, "Formal Shirt", "Tailored formal shirt", 2, "formal"),
            self._item(22, "Formal Skirts", "Embroidered formal skirt", 2, "formal"),
            self._item(23, "Tailored Trousers", "Tailored formal trousers", 2, "formal"),
            self._item(24, "Tops", "Basic cotton tee", 0, "casual"),
            self._item(25, "Bottoms", "Everyday jeans", 0, "casual"),
        ]

        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=10,
            piece_counts=[2],
        )["recommendations"]

        self.assertTrue(result)
        self.assertTrue({22, 23} & set(result[0]["item_ids"]))
        self.assertTrue(all(
            not {24, 25}.issubset(entry["item_ids"]) for entry in result
        ))
        self.assertEqual("bottoms", resolve_category("Formal Skirts"))
        self.assertEqual("bottoms", resolve_category("Tailored Trousers"))

    def test_formal_accepts_elegant_skirt_and_trouser_looks_but_rejects_printed_tops(self):
        wardrobe = [
            self._item(201, "Formal Skirt", "Plain tailored skirt", 1, "formal"),
            self._item(202, "Tops", "Elegant sophisticated blouse", 1, "elegant"),
            self._item(203, "Formal Trousers", "Tailored formal trousers", 1, "formal"),
            self._item(204, "Tops", "Plain sophisticated shirt", 1, "formal"),
            self._item(205, "Tops", "Floral formal shirt", 2, "formal"),
            self._item(206, "Tops", "Printed casual shirt", 2, "formal"),
            self._item(207, "Formal Pants", "Plain formal pants", 1, "formal"),
        ]
        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=20,
            piece_counts=[2],
        )["recommendations"]
        keys = {frozenset(entry["item_ids"]) for entry in recommendations}

        self.assertIn(frozenset({201, 202}), keys)
        self.assertIn(frozenset({203, 204}), keys)
        self.assertTrue(all(
            205 not in entry["item_ids"] and 206 not in entry["item_ids"]
            for entry in recommendations
        ))

    def test_formal_rejects_heavily_patterned_top_without_print_metadata(self):
        trousers = self._item(
            211, "Formal Trousers", "Tailored formal trousers", 1, "formal"
        )
        patterned_top = WardrobeItem(
            item_id=212,
            category_name="Tops",
            label="Blue blouse",
            embedding=_vec(0),
            color_hex="#224488",
            busy=0.85,
            formality=2,
            style_name="formal",
        )
        plain_top = self._item(
            213, "Tops", "Plain sophisticated blouse", 1, "formal"
        )
        recommendations = recommend_outfits(
            [trousers, patterned_top, plain_top],
            _fake_predict,
            occasion="Formal",
            max_results=20,
            piece_counts=[2],
        )["recommendations"]

        outfit_keys = {
            frozenset(entry["item_ids"]) for entry in recommendations
        }
        self.assertIn(frozenset({211, 213}), outfit_keys)
        self.assertTrue(all(
            212 not in entry["item_ids"] for entry in recommendations
        ))

    def test_formal_rejects_bridal_and_heavily_festive_outfits(self):
        wardrobe = [
            self._item(214, "Formal Skirt", "Tailored black skirt", 1, "formal"),
            self._item(215, "Tops", "Plain formal blouse", 1, "formal"),
            self._item(216, "Tops", "Bridal embroidered blouse", 2, "bridal"),
        ]
        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=20,
            piece_counts=[2],
        )["recommendations"]

        self.assertTrue(recommendations)
        self.assertTrue(all(
            216 not in entry["item_ids"] for entry in recommendations
        ))

    def test_formal_excludes_traditional_garments_even_when_marked_formal(self):
        wardrobe = [
            self._item(301, "Kameez", "Formal maroon kameez", 1, "formal"),
            self._item(302, "Kurti", "Formal black kurti", 1, "formal"),
            self._item(303, "Shalwar Kameez", "Formal shalwar kameez", 1, "formal"),
            self._item(304, "Formal Trousers", "Tailored formal trousers", 1, "formal"),
            self._item(305, "Tops", "Elegant formal blouse", 1, "formal"),
            WardrobeItem(
                item_id=306,
                category_name="Tops",
                label="Elegant formal blouse",
                embedding=_vec(306),
                color_hex="#224488",
                model_label="women_kurta",
                formality=1,
                style_name="formal",
            ),
            self._item(307, "Formal Skirt", "Tailored formal skirt", 1, "formal"),
        ]

        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=10,
            piece_counts=[2],
        )
        recommendations = result["recommendations"]
        keys = {frozenset(entry["item_ids"]) for entry in recommendations}

        self.assertTrue(recommendations)
        self.assertTrue(all(
            not {301, 302, 303, 306}.intersection(entry["item_ids"])
            for entry in recommendations
        ))
        self.assertIn(frozenset({304, 305}), keys)
        self.assertIn(frozenset({307, 305}), keys)

        traditional_only = recommend_outfits(
            [wardrobe[0], wardrobe[3]],
            _fake_predict,
            occasion="Formal",
            max_results=5,
            piece_counts=[2],
        )
        self.assertEqual([], traditional_only["recommendations"])
        self.assertEqual(
            "No suitable formal combinations are available in your wardrobe.",
            traditional_only["message"],
        )

    def test_formal_includes_semi_formal_skirt_and_blouse_looks_with_variety(self):
        wardrobe = [
            WardrobeItem(
                item_id=item_id,
                category_name="Bottoms",
                label=f"{name} (Bottoms)",
                embedding=_vec(item_id % 512),
                color_hex=color,
                model_label="WOMEN-Skirts",
                busy=0.2,
                formality=formality,
                style_name=style,
            )
            for item_id, name, color, formality, style in (
                (6107, "Beige skirt", "#D7C8A7", 2, "semi-formal"),
                (6108, "Off-white skirt", "#EAE3D2", 2, "semi-formal"),
                (6109, "Black skirt", "#202020", 2, "festive"),
            )
        ]
        wardrobe.extend([
            WardrobeItem(
                item_id=6111,
                category_name="Tops",
                label="Navy blouse (Tops)",
                embedding=_vec(6111 % 512),
                color_hex="#17233D",
                model_label="MEN-Sweatshirts_Hoodies",
                busy=0.2,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=4063,
                category_name="Tops",
                label="Grey blouse (Tops)",
                embedding=_vec(4063 % 512),
                color_hex="#8A927D",
                model_label="WOMEN-Blouses_Shirts",
                busy=0.2,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=4064,
                category_name="Tops",
                label="Off-white blouse (Tops)",
                embedding=_vec(4064 % 512),
                color_hex="#E5DDC9",
                model_label="WOMEN-Blouses_Shirts",
                busy=0.2,
                formality=0,
                style_name="casual",
            ),
            *(
                WardrobeItem(
                    item_id=item_id,
                    category_name="Formal Trousers",
                    label=f"Tailored formal trousers {item_id}",
                    embedding=_vec(item_id % 512),
                    color_hex=color,
                    model_label="WOMEN-Pants",
                    busy=0.2,
                    formality=1,
                    style_name="semi-formal",
                )
                for item_id, color in (
                    (6114, "#302C29"),
                    (6135, "#98999A"),
                    (6136, "#464841"),
                )
            ),
        ])

        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=5,
            piece_counts=[2],
        )["recommendations"]
        keys = {frozenset(entry["item_ids"]) for entry in recommendations}
        skirt_ids = {6107, 6108, 6109}
        trouser_ids = {6114, 6135, 6136}
        top_ids = {6111, 4063, 4064}

        self.assertEqual(5, len(recommendations), recommendations)
        self.assertTrue(any(
            set(entry["item_ids"]) & skirt_ids
            and set(entry["item_ids"]) & top_ids
            for entry in recommendations
        ))
        self.assertTrue(any(
            6111 in entry["item_ids"] for entry in recommendations
        ))
        self.assertTrue(any(
            set(entry["item_ids"]) & trouser_ids
            and set(entry["item_ids"]) & top_ids
            for entry in recommendations
        ))
        self.assertEqual(5, len(keys))
        self.assertTrue(all(
            len(set(entry["item_ids"]) & (skirt_ids | trouser_ids)) == 1
            for entry in recommendations
        ))
        self.assertTrue(all(
            6109 not in entry["item_ids"] for entry in recommendations
        ))
        self.assertGreaterEqual(
            len({
                item_id
                for entry in recommendations
                for item_id in set(entry["item_ids"]) & top_ids
            }),
            3,
        )
        self.assertGreaterEqual(
            len({
                item_id
                for entry in recommendations
                for item_id in set(entry["item_ids"]) & (skirt_ids | trouser_ids)
            }),
            3,
        )

    def test_formal_mixes_suits_with_semi_formal_skirt_and_trouser_looks(self):
        def wardrobe_item(
            item_id, category, label, model_label=None, style="semi-formal",
            formality=1,
        ):
            return WardrobeItem(
                item_id=item_id,
                category_name=category,
                label=label,
                embedding=_vec(item_id % 512),
                color_hex="#8B1E2D",
                model_label=model_label,
                busy=0.1,
                formality=formality,
                style_name=style,
            )

        wardrobe = [
            wardrobe_item(6201, "Suit", "Navy formal suit", "MEN-Suiting"),
            wardrobe_item(6202, "Formal Shirt", "White formal shirt"),
            wardrobe_item(
                6203, "Bottoms", "Plain black skirt", "WOMEN-Skirts",
            ),
            wardrobe_item(
                6204, "Tops", "Elegant blouse", "WOMEN-Blouses_Shirts",
            ),
            wardrobe_item(6205, "Formal Pants", "Tailored formal trousers"),
            wardrobe_item(
                6206, "Suit", "Bridal red suit", "MEN-Suiting",
                style="bridal", formality=3,
            ),
            wardrobe_item(
                6207, "Suit", "Festive embellished suit", "MEN-Suiting",
                style="festive", formality=2,
            ),
            wardrobe_item(
                6208, "Suit", "Casual lounge suit", "MEN-Suiting",
                style="casual", formality=0,
            ),
        ]

        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=6,
            piece_counts=[2],
        )["recommendations"]
        keys = {frozenset(entry["item_ids"]) for entry in recommendations}

        self.assertIn(frozenset({6201, 6202}), keys)
        self.assertIn(frozenset({6203, 6204}), keys)
        self.assertIn(frozenset({6204, 6205}), keys)
        self.assertTrue(all(
            6206 not in entry["item_ids"]
            and 6207 not in entry["item_ids"]
            and 6208 not in entry["item_ids"]
            for entry in recommendations
        ))

    def test_formal_excludes_festive_silk_skirts_and_keeps_formal_silk_skirts(self):
        silk_skirt = self._item(651, "Bottoms", "Black silk skirt", 2, "festive")
        blouse = self._item(652, "Tops", "Elegant formal blouse", 1, "formal")
        trousers = self._item(
            653, "Formal Trousers", "Tailored formal trousers", 1, "formal"
        )
        formal_silk_skirt = self._item(
            657, "Bottoms", "Black satin skirt", 1, "semi-formal"
        )
        festive_top = self._item(
            654, "Tops", "Festive embroidered top", 2, "festive"
        )
        embellished_skirt = WardrobeItem(
            item_id=655,
            category_name="Bottoms",
            label="Embellished skirt",
            embedding=_vec(143),
            color_hex="#8A1020",
            busy=0.85,
            formality=2,
            style_name="festive",
        )
        qameez = self._item(656, "Kameez", "Formal maroon kameez", 1, "formal")

        recommendations = recommend_outfits(
            [
                silk_skirt, blouse, trousers, formal_silk_skirt, festive_top,
                embellished_skirt, qameez,
            ],
            _fake_predict,
            occasion="Formal",
            max_results=10,
            piece_counts=[2],
        )["recommendations"]
        keys = {frozenset(entry["item_ids"]) for entry in recommendations}

        self.assertNotIn(frozenset({651, 652}), keys)
        self.assertIn(frozenset({657, 652}), keys)
        self.assertIn(frozenset({652, 653}), keys)
        self.assertTrue(all(
            651 not in entry["item_ids"]
            and 654 not in entry["item_ids"]
            and 655 not in entry["item_ids"]
            and 656 not in entry["item_ids"]
            for entry in recommendations
        ))

    def test_formal_excludes_festive_and_wedding_items_at_all_stages(self):
        def wardrobe_item(
            item_id, category, label, model_label, style, formality, busy=0.3,
        ):
            return WardrobeItem(
                item_id=item_id,
                category_name=category,
                label=label,
                embedding=_vec(item_id % 512),
                color_hex="#8B1E2D",
                model_label=model_label,
                style_name=style,
                formality=formality,
                busy=busy,
            )

        wardrobe = [
            wardrobe_item(
                6107, "Bottoms", "Beige skirt (Bottoms)", "WOMEN-Skirts",
                "Semi formal", 2, busy=0.0,
            ),
            wardrobe_item(
                6109, "Bottoms", "Black skirt (Bottoms)", "WOMEN-Skirts",
                "festive", 2, busy=0.0,
            ),
            wardrobe_item(
                6114, "Bottoms", "Black trousers (Bottoms)", "WOMEN-Pants",
                "Semi formal", 1,
            ),
            wardrobe_item(
                4064, "Tops", "Off-white blouse (Tops)", "WOMEN-Blouses_Shirts",
                "casual", 0,
            ),
            wardrobe_item(
                6117, "Saree", "Beige saree (Saree)", "saree", "bridal", 3,
            ),
            wardrobe_item(
                6128, "Saree", "Maroon saree (Saree)", "saree", "festive", 2,
            ),
            wardrobe_item(
                6126, "Lehenga", "Cream saree (Lehenga)", "saree", "festive", 2,
            ),
            wardrobe_item(
                3035, "Kameez", "Maroon kameez (Kameez)", "women_kurta",
                "casual", 0,
            ),
            wardrobe_item(
                6129, "Tops", "Blue sari (Tops)", "saree", "festive", 2,
            ),
            wardrobe_item(
                7001, "Tops", "Bridal blouse (Tops)", "WOMEN-Blouses_Shirts",
                "festive", 2,
            ),
            wardrobe_item(
                7002, "Bottoms", "Wedding satin skirt (Bottoms)", "WOMEN-Skirts",
                "festive", 2,
            ),
            wardrobe_item(
                7003, "Bottoms", "Black satin skirt (Bottoms)", "WOMEN-Skirts",
                "bridal", 3,
            ),
            wardrobe_item(
                7004, "Tops", "Heavily embroidered blouse (Tops)",
                "WOMEN-Blouses_Shirts", "festive", 2, busy=0.85,
            ),
            wardrobe_item(
                7005, "Festive", "Black silk skirt (Festive)", "WOMEN-Skirts",
                "semi-formal", 1,
            ),
            wardrobe_item(
                7006, "WeddingWear", "Black formal dress (WeddingWear)",
                "WOMEN-Dresses", "formal", 1,
            ),
            wardrobe_item(
                7007, "Tops", "Elegant bridal blouse (Tops)",
                "WOMEN-Blouses_Shirts", "formal", 1,
            ),
            wardrobe_item(
                7008, "Outerwear", "Formal blazer (Outerwear)",
                "WOMEN-Jackets_Coats", "festive", 2,
            ),
        ]

        with patch(
            "inference.recommendation.generate_candidates",
            wraps=generate_candidates,
        ) as candidate_generator:
            recommendations = recommend_outfits(
                wardrobe,
                _fake_predict,
                occasion="Formal",
                max_results=20,
                piece_counts=[2],
            )["recommendations"]
        outfit_keys = [frozenset(entry["item_ids"]) for entry in recommendations]
        forbidden_ids = {
            6109, 6117, 6128, 6126, 3035, 6129, 7001, 7002, 7003, 7004,
            7005, 7006, 7007, 7008,
        }

        self.assertIn(frozenset({6107, 4064}), outfit_keys)
        self.assertIn(frozenset({6114, 4064}), outfit_keys)
        self.assertTrue(all(
            not forbidden_ids.intersection(entry["item_ids"])
            for entry in recommendations
        ))
        candidate_items = candidate_generator.call_args.args[0]
        self.assertTrue(all(
            item.item_id not in forbidden_ids for item in candidate_items
        ))
        self.assertEqual(len(outfit_keys), len(set(outfit_keys)))
        fallback_recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Formal",
            max_results=20,
            piece_counts=[2],
            strict_occasion=False,
        )["recommendations"]
        self.assertTrue(all(
            not forbidden_ids.intersection(entry["item_ids"])
            for entry in fallback_recommendations
        ))
        excluded_only = recommend_outfits(
            [next(item for item in wardrobe if item.item_id == item_id)
             for item_id in (7001, 7002)],
            _fake_predict,
            occasion="Formal",
            max_results=5,
            piece_counts=[2],
            strict_occasion=False,
        )
        self.assertEqual([], excluded_only["recommendations"])
        self.assertEqual(
            "No suitable formal combinations are available in your wardrobe.",
            excluded_only["message"],
        )

    def test_funeral_accepts_actual_simple_clothes_with_casual_collection_tags(self):
        wardrobe = [
            WardrobeItem(
                item_id=4063,
                category_name="Tops",
                label="Grey kameez (Tops)",
                embedding=_vec(4063 % 512),
                color_hex="#777777",
                color_name="Grey",
                model_label="women_kurta",
                busy=0.0,
                formality=0,
                style_name="casual",
            ),
            WardrobeItem(
                item_id=6114,
                category_name="Bottoms",
                label="Black trousers (Bottoms)",
                embedding=_vec(6114 % 512),
                color_hex="#171717",
                color_name="Black",
                model_label="WOMEN-Pants",
                busy=0.0,
                formality=1,
                style_name="semi-formal",
            ),
            WardrobeItem(
                item_id=3039,
                category_name="Kameez",
                label="Black kameez (Kameez)",
                embedding=_vec(3039 % 512),
                color_hex="#171717",
                color_name="Black",
                busy=0.0,
                formality=0,
                style_name="Casual",
            ),
            WardrobeItem(
                item_id=3031,
                category_name="Bags",
                label="Black handbag (Bags)",
                embedding=_vec(3031 % 512),
                color_hex="#171717",
                color_name="Black",
                busy=0.0,
                formality=0,
                style_name="casual",
            ),
        ]

        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Funeral",
            max_results=10,
            piece_counts=[2],
        )["recommendations"]

        self.assertTrue(recommendations)
        self.assertTrue(any(
            {4063, 6114} <= set(entry["item_ids"])
            for entry in recommendations
        ))
        self.assertTrue(all(
            3031 not in entry["item_ids"]
            and set(entry["item_ids"]) <= {4063, 6114, 3039}
            for entry in recommendations
        ))

    def test_party_wear_prioritizes_suitable_bottoms_and_excludes_casual_outfits(self):
        wardrobe = [
            self._item(31, "Party Top", "Embellished party top", 2, "party"),
            self._item(32, "Party Skirts", "Satin party skirt", 2, "party"),
            self._item(33, "Dress Pants", "Formal dress pants", 2, "formal"),
            self._item(34, "Party Dress", "Elegant party dress", 2, "party"),
            self._item(35, "Tops", "Basic cotton tee", 0, "casual"),
            self._item(36, "Bottoms", "Everyday jeans", 0, "casual"),
            self._item(37, "Tops", "Elegant smart casual blouse", 1, "smart casual"),
            self._item(38, "Formal Trousers", "Tailored formal trousers", 1, "formal"),
        ]

        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Party Wear",
            max_results=5,
            piece_counts=[2],
        )["recommendations"]

        self.assertTrue(result)
        self.assertTrue(all(
            not {35, 36}.issubset(entry["item_ids"]) for entry in result
        ))
        self.assertEqual("Party", normalize_occasion("Party Wear"))
        owned_ids = {item.item_id for item in wardrobe}
        self.assertTrue(all(set(entry["item_ids"]) <= owned_ids for entry in result))
        self.assertTrue(any(
            {37, 38} <= set(entry["item_ids"]) for entry in result
        ), "A practical, elegant party combination should remain eligible.")
        self.assertTrue(any(
            {31, 33} <= set(entry["item_ids"]) for entry in result
        ), "Glamorous party combinations should remain eligible.")

    def test_funeral_recommendations_use_simple_core_items_without_extras(self):
        def black_item(item_id, category, label):
            return WardrobeItem(
                item_id, category, label, _vec(item_id), "#171717",
                color_name="Black", formality=1, style_name="formal",
            )

        wardrobe = [
            black_item(41, "Kameez", "Plain black kameez"),
            black_item(42, "Bottoms", "Plain black trousers"),
            black_item(43, "Shoes", "Black formal shoes"),
            black_item(44, "Bags", "Black evening bag"),
            black_item(45, "Accessories", "Simple necklace"),
            black_item(46, "Dupatta", "Black embroidered dupatta"),
            black_item(47, "Tops", "Black reading glasses"),
            black_item(48, "Bottoms", "Plain black cap"),
            black_item(49, "Tops", "Black wristwatch"),
            black_item(50, "Tops", "Black sunglasses"),
            black_item(51, "Bottoms", "Plain black handbag"),
        ]
        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Funeral",
            max_results=5,
            piece_counts=[2, 3, 4],
        )["recommendations"]
        self.assertTrue(result)
        self.assertTrue(all(
            set(entry["item_ids"]) <= {41, 42}
            and {41, 42} <= set(entry["item_ids"])
            for entry in result
        ))

        unsuitable = [
            self._item(51, "Tops", "Bright partywear blouse", 2, "party"),
            self._item(52, "Bottoms", "Gold glitter skirt", 3, "bridal"),
        ]
        for strict in (True, False):
            with self.subTest(strict=strict):
                self.assertEqual(
                    [],
                    recommend_outfits(
                        unsuitable, _fake_predict, occasion="Funeral",
                        max_results=5, piece_counts=[2], strict_occasion=strict,
                    )["recommendations"],
                )

    def test_funeral_clothing_only_pages_do_not_require_accessories(self):
        wardrobe = [
            WardrobeItem(
                item_id=item_id,
                category_name=category,
                label=label,
                embedding=_vec(0),
                color_hex="#171717",
                color_name="Black",
                formality=1,
                style_name="formal",
            )
            for item_id, category, label in (
                (61, "Tops", "Plain black formal kameez"),
                (62, "Tops", "Simple charcoal kameez"),
                (63, "Tops", "Plain navy shirt"),
                (64, "Bottoms", "Black formal trousers"),
                (65, "Bottoms", "Charcoal shalwar"),
                (66, "Bottoms", "Navy trousers"),
            )
        ]

        first_page = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Funeral",
            max_results=2,
            piece_counts=[2],
        )
        self.assertEqual(2, len(first_page["recommendations"]))
        self.assertTrue(first_page["has_more"])
        self.assertTrue(all(
            len(entry["item_ids"]) == 2
            and set(entry["item_ids"]) <= {61, 62, 63, 64, 65, 66}
            for entry in first_page["recommendations"]
        ))

        second_page = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Funeral",
            max_results=2,
            piece_counts=[2],
            recently_shown=[
                {"item_ids": entry["item_ids"], "style": entry["style"]}
                for entry in first_page["recommendations"]
            ],
        )
        first_keys = {
            frozenset(entry["item_ids"])
            for entry in first_page["recommendations"]
        }
        second_keys = {
            frozenset(entry["item_ids"])
            for entry in second_page["recommendations"]
        }
        self.assertTrue(second_page["recommendations"])
        self.assertTrue(first_keys.isdisjoint(second_keys))
        self.assertTrue(all(
            len(entry["item_ids"]) == 2
            for entry in second_page["recommendations"]
        ))

    def test_funeral_returns_a_modest_one_piece_without_accessories(self):
        dress = WardrobeItem(
            item_id=67,
            category_name="Dresses",
            label="Plain black modest abaya",
            embedding=_vec(67),
            color_hex="#171717",
            color_name="Black",
            formality=1,
            style_name="formal",
        )
        accessories = [
            self._item(68, "Bags", "Black handbag", 1, "formal"),
            self._item(69, "Shoes", "Black formal shoes", 1, "formal"),
            self._item(70, "Accessories", "Black glasses", 1, "formal"),
        ]

        def unexpected_model_call(_features):
            raise AssertionError("One-piece recommendations have no pairwise model features.")

        result = recommend_outfits(
            [dress, *accessories], unexpected_model_call,
            occasion="Funeral",
            max_results=5,
            piece_counts=[2],
        )

        self.assertEqual([[67]], [
            entry["item_ids"] for entry in result["recommendations"]
        ])
        self.assertIsNone(result["recommendations"][0]["model_class"])
        self.assertIsNone(result["recommendations"][0]["model_probability"])
        self.assertFalse(result["has_more"])

    def test_funeral_one_piece_and_clothing_combinations_use_supported_scoring(self):
        dress = WardrobeItem(
            item_id=71,
            category_name="Dresses",
            label="Plain navy modest abaya",
            embedding=_vec(71),
            color_hex="#202840",
            color_name="Navy",
            formality=1,
            style_name="formal",
        )
        top = WardrobeItem(
            item_id=72,
            category_name="Kameez",
            label="Plain grey kameez",
            embedding=_vec(72),
            color_hex="#777777",
            color_name="Grey",
            formality=1,
            style_name="formal",
        )
        bottom = WardrobeItem(
            item_id=73,
            category_name="Bottoms",
            label="Plain black trousers",
            embedding=_vec(73),
            color_hex="#191919",
            color_name="Black",
            formality=1,
            style_name="formal",
        )

        result = recommend_outfits(
            [dress, top, bottom],
            _fake_predict,
            occasion="Funeral",
            max_results=10,
            piece_counts=[2],
        )

        one_piece = next(
            entry for entry in result["recommendations"]
            if entry["item_ids"] == [dress.item_id]
        )
        clothing_pair = next(
            entry for entry in result["recommendations"]
            if {top.item_id, bottom.item_id} <= set(entry["item_ids"])
        )
        self.assertIsNone(one_piece["model_probability"])
        self.assertIsNotNone(clothing_pair["model_probability"])

    def test_party_combines_formal_and_wedding_inspired_combinations(self):
        wardrobe = [
            self._item(221, "Formal Trousers", "Tailored formal trousers", 1, "formal"),
            self._item(222, "Tops", "Elegant blouse", 1, "elegant"),
            self._item(223, "Lehenga", "Embroidered festive lehenga", 3, "festive"),
            self._item(224, "Tops", "Embroidered choli", 2, "festive"),
        ]
        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Party",
            max_results=10,
            piece_counts=[2],
        )["recommendations"]
        keys = {frozenset(entry["item_ids"]) for entry in recommendations}

        self.assertIn(frozenset({221, 222}), keys)
        self.assertIn(frozenset({223, 224}), keys)

    def test_category_aliases_preserve_pakistani_garment_recognition(self):
        from inference.category_inference import resolve_category

        expected = {
            "Saree / Sari": "all-body",
            "Sharara": "bottoms",
            "Gharara": "bottoms",
            "Kurti": "tops",
            "Kameez": "tops",
            "Shalwar": "bottoms",
            "Wedding Dupatta": "scarves",
        }
        for category, resolved in expected.items():
            with self.subTest(category=category):
                self.assertEqual(resolved, resolve_category(category))


class OccasionLearningTests(unittest.TestCase):
    def _w(self, item_id, category, label, color, formality=1, index=None):
        return WardrobeItem(item_id, category, f"{category} {item_id}",
                            _vec(index if index is not None else item_id), color,
                            model_label=label, formality=formality)

    def _wardrobe(self):
        return [
            self._w(1, "Tops", "WOMEN-Blouses_Shirts", "#1E5096", 0, index=0),
            self._w(2, "Bottoms", "WOMEN-Pants", "#202020", 0, index=0),
            self._w(3, "Kurti", "women_kurta", "#C81E28", 2, index=1),
            self._w(4, "Shalwar", "leggings_and_salwars", "#F5F5F0", 2, index=1),
            self._w(5, "Tops", "WOMEN-Tees_Tanks", "#F5F5F0", 0, index=2),
        ]

    def test_festive_custom_occasion_prefers_desi_only(self):
        from inference.recommendation import occasion_kind

        self.assertEqual("desi", occasion_kind("Mehndi night"))
        self.assertEqual("casual", occasion_kind("Travel"))
        for occasion in ("Festive", "Mehndi night", "Eid"):
            result = recommend_outfits(self._wardrobe(), _fake_predict, occasion=occasion, piece_counts=[2])
            self.assertTrue(result["recommendations"])
            self.assertTrue(all(r["style"] != "western" for r in result["recommendations"]), occasion)

    def test_strong_western_likes_cannot_override_desi_occasion_filter(self):
        wardrobe = self._wardrobe()
        plain = recommend_outfits(wardrobe, _fake_predict, piece_counts=[2])
        western = [entry for entry in plain["recommendations"] if entry["style"] == "western"]
        self.assertTrue(western)
        examples = [
            PreferenceExample(
                item_key=frozenset(entry["item_ids"]),
                liked=True,
                categories=frozenset(entry["categories"]),
                template=entry["template"],
                outfit_style=entry["style"],
            )
            for entry in western
        ] * 20
        result = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Festive",
            feedback=FeedbackProfile(preference_examples=examples),
            piece_counts=[2],
        )
        self.assertTrue(result["recommendations"])
        self.assertTrue(all(entry["style"] != "western" for entry in result["recommendations"]))

    def test_not_for_occasion_generalises_to_similar_outfits(self):
        from inference.recommendation import OccasionVote

        wardrobe = self._wardrobe()
        before = recommend_outfits(wardrobe, _fake_predict, occasion="Brunch", piece_counts=[2])
        western = [r for r in before["recommendations"] if r["style"] == "western"]
        self.assertGreaterEqual(len(western), 2)
        rejected = western[0]
        votes = [OccasionVote("Brunch", frozenset(rejected["item_ids"]), False,
                              rejected["template"], rejected["style"], rejected["category_key"])]
        after = recommend_outfits(wardrobe, _fake_predict, occasion="Brunch", piece_counts=[2],
                                  feedback=FeedbackProfile(occasion_votes=votes))
        ids = [r["item_ids"] for r in after["recommendations"]]
        self.assertNotIn(rejected["item_ids"], ids)  # that exact outfit is gone
        self.assertEqual("desi", after["recommendations"][0]["style"])  # similar ones sink
        # Other occasions are unaffected.
        other = recommend_outfits(wardrobe, _fake_predict, occasion="Travel", piece_counts=[2],
                                  feedback=FeedbackProfile(occasion_votes=votes))
        self.assertIn(rejected["item_ids"], [r["item_ids"] for r in other["recommendations"]])

    def test_funeral_aliases_prefer_sober_attire_and_keep_feedback_occasion_scoped(self):
        from inference.recommendation import (
            OccasionVote,
            _occasion_scores,
            _target_formality,
            normalize_occasion,
        )

        wardrobe = [
            WardrobeItem(
                1, "Tops", "White formal kameez", _vec(0), "#F4F2E8",
                color_name="White", formality=1, style_name="formal",
            ),
            WardrobeItem(
                2, "Tops", "Black formal kameez", _vec(1), "#171717",
                color_name="Black", formality=1, style_name="formal",
            ),
            WardrobeItem(
                3, "Bottoms", "Black formal trousers", _vec(2), "#181818",
                color_name="Black", formality=1, style_name="formal",
            ),
            WardrobeItem(
                4, "Bottoms", "Cream formal trousers", _vec(3), "#F1E8D8",
                color_name="Cream", formality=1, style_name="formal",
            ),
            WardrobeItem(
                5, "Tops", "Bright red partywear top", _vec(4), "#FF1010",
                color_name="Bright Red", busy=0.95, formality=2,
                style_name="partywear",
            ),
            WardrobeItem(
                6, "Bottoms", "Gold glitter bridal skirt", _vec(5), "#FFD700",
                color_name="Gold", busy=1.0, formality=3, style_name="bridal",
            ),
            WardrobeItem(
                7, "Shoes", "Black casual sneakers", _vec(6), "#111111",
                color_name="Black", formality=0, style_name="casual",
            ),
            WardrobeItem(
                8, "Shoes", "Black formal flats", _vec(7), "#111111",
                color_name="Black", formality=1, style_name="formal",
            ),
        ]
        self.assertEqual("Funeral", normalize_occasion("Janaza"))
        self.assertEqual("Funeral", normalize_occasion("memorial service"))
        self.assertEqual(1.0, _target_formality("condolence"))

        prompts = []

        def funeral_embedder(values):
            prompts.extend(values)
            return np.stack([_vec(6) for _ in values])

        _occasion_scores([[wardrobe[0], wardrobe[2]]], "janaza", funeral_embedder)
        self.assertTrue(prompts[0].startswith("a respectful funeral"))

        baseline = recommend_outfits(
            wardrobe, _fake_predict, occasion="Funeral", max_results=20,
            piece_counts=[2, 3],
        )["recommendations"]
        self.assertTrue(baseline)
        self.assertTrue(all(
            not ({5, 6} & set(entry["item_ids"])) for entry in baseline
        ))
        self.assertTrue(all(
            set(entry["item_ids"]) <= {1, 2, 3, 4}
            for entry in baseline
        ))

        target = baseline[0]
        vote = OccasionVote(
            "Funeral", frozenset(target["item_ids"]), False,
            target["template"], target["style"], target["category_key"],
        )
        funeral_again = recommend_outfits(
            wardrobe, _fake_predict, occasion="memorial",
            feedback=FeedbackProfile(occasion_votes=[vote]),
            max_results=20, piece_counts=[2, 3],
        )["recommendations"]
        neutral = recommend_outfits(
            wardrobe, _fake_predict,
            feedback=FeedbackProfile(occasion_votes=[vote]),
            max_results=20, piece_counts=[2],
        )["recommendations"]
        self.assertNotIn(target["item_ids"], [entry["item_ids"] for entry in funeral_again])
        self.assertIn(target["item_ids"], [entry["item_ids"] for entry in neutral])

    def test_funeral_excludes_muted_festive_ensembles_when_sober_options_exist(self):
        wardrobe = [
            WardrobeItem(
                1, "Tops", "Black formal kameez", _vec(0), "#171717",
                color_name="Black", formality=1, style_name="formal",
            ),
            WardrobeItem(
                2, "Bottoms", "Black formal trousers", _vec(1), "#181818",
                color_name="Black", formality=1, style_name="formal",
            ),
            WardrobeItem(
                3, "Lehenga", "Grey wedding lehenga", _vec(2), "#555555",
                color_name="Grey", busy=0.3, formality=2, style_name="festive",
            ),
            WardrobeItem(
                4, "Dresses", "Black embroidered wedding gown", _vec(3), "#202020",
                color_name="Black", busy=0.4, formality=2, style_name="festive",
            ),
            WardrobeItem(
                5, "Shoes", "Black formal shoes", _vec(4), "#111111",
                color_name="Black", formality=1, style_name="formal",
            ),
        ]
        recommendations = recommend_outfits(
            wardrobe,
            _fake_predict,
            occasion="Funeral",
            max_results=20,
            piece_counts=[2, 3],
        )["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(all(
            not ({3, 4} & set(entry["item_ids"]))
            for entry in recommendations
        ))

    def test_funeral_excludes_western_tops_skirts_and_busy_prints(self):
        simple_kameez = WardrobeItem(
            1001, "Kameez", "Plain black short kameez", _vec(1), "#171717",
            color_name="Black", busy=0.0, formality=0, style_name="casual",
        )
        plain_trousers = WardrobeItem(
            1002, "Bottoms", "Black trousers", _vec(2), "#171717",
            color_name="Black", model_label="WOMEN-Pants",
            busy=0.0, formality=1, style_name="semi-formal",
        )
        western_top = WardrobeItem(
            1003, "Tops", "Grey blouse", _vec(3), "#777777",
            color_name="Grey", model_label="WOMEN-Blouses_Shirts",
            busy=0.0, formality=0, style_name="casual",
        )
        printed_kurti = WardrobeItem(
            1004, "Kurti", "Brown kurti", _vec(4), "#5E4638",
            color_name="Brown", busy=0.445, formality=0, style_name="casual",
        )
        skirt = WardrobeItem(
            1005, "Bottoms", "Off-white skirt", _vec(5), "#E8E4DA",
            color_name="Off-white", model_label="WOMEN-Skirts",
            busy=0.672, formality=0, style_name="casual",
        )

        result = recommend_outfits(
            [simple_kameez, plain_trousers, western_top, printed_kurti, skirt],
            _fake_predict,
            occasion="Funeral",
            max_results=10,
            piece_counts=[2],
        )["recommendations"]

        self.assertEqual(
            {frozenset({simple_kameez.item_id, plain_trousers.item_id})},
            {frozenset(entry["item_ids"]) for entry in result},
        )

    def test_make_outfit_allows_outerwear_over_lehenga_with_context_warning(self):
        from inference.outfit_generator import (
            _enrich_core_combo,
            _is_valid_combo,
            score_combo_rules,
        )

        lehenga = WardrobeItem(
            1, "Lehenga", "Grey lehenga", _vec(0), "#555555",
            formality=2, style_name="festive",
        )
        blouse = WardrobeItem(
            2, "Tops", "Matching blouse", _vec(1), "#555555",
            model_label="WOMEN-Blouses_Shirts",
            formality=2,
            style_name="festive",
        )
        jacket = WardrobeItem(
            3, "Outerwear", "Black jacket", _vec(2), "#111111",
            formality=1, style_name="formal",
        )
        self.assertTrue(
            _is_valid_combo(
                (lehenga, blouse, jacket),
                require_complete=True,
            )
        )
        enriched = _enrich_core_combo(
            (lehenga, blouse),
            {"outerwear": [jacket]},
            need_variations=True,
        )
        layered = [combo for combo in enriched if jacket in combo]
        self.assertTrue(layered)
        self.assertTrue(
            any(
                "outer layer and main outfit" in reason
                for reason in score_combo_rules(layered[0])[1]
            )
        )

    def test_item_level_dislike_excludes_recommendations_using_that_item(self):
        wardrobe = [
            WardrobeItem(1, "Tops", "Top 1", _vec(0), "#224488"),
            WardrobeItem(2, "Tops", "Top 2", _vec(1), "#224488"),
            WardrobeItem(3, "Bottoms", "Bottom 1", _vec(2), "#224488"),
            WardrobeItem(4, "Bottoms", "Bottom 2", _vec(3), "#224488"),
        ]
        baseline = recommend_outfits(
            wardrobe, _fake_predict, piece_counts=[2], max_results=20,
            variation_seed=1,
        )["recommendations"]
        target = next(entry for entry in baseline if 1 in entry["item_ids"])
        penalized = recommend_outfits(
            wardrobe,
            _fake_predict,
            feedback=FeedbackProfile(item_dislikes={1}),
            piece_counts=[2],
            max_results=20,
            variation_seed=1,
        )["recommendations"]
        self.assertNotIn(
            frozenset(target["item_ids"]),
            {frozenset(entry["item_ids"]) for entry in penalized},
        )
        self.assertTrue(all(1 not in entry["item_ids"] for entry in penalized))

    def test_general_dislike_is_not_an_occasion_exclusion(self):
        from inference.recommendation import OccasionVote

        wardrobe = self._wardrobe()
        baseline = recommend_outfits(
            wardrobe, _fake_predict, occasion="Travel", piece_counts=[2],
        )
        target = next(entry for entry in baseline["recommendations"] if entry["style"] == "western")
        key = frozenset(target["item_ids"])
        general_result = recommend_outfits(
            wardrobe, _fake_predict, occasion="Travel", piece_counts=[2],
            feedback=FeedbackProfile(disliked={key}),
        )
        self.assertNotIn(
            target["item_ids"],
            [entry["item_ids"] for entry in general_result["recommendations"]],
        )
        self.assertTrue(general_result["recommendations"])

        occasion_mismatch = FeedbackProfile(occasion_votes=[
            OccasionVote(
                "Travel", key, False, target["template"], target["style"],
                target["category_key"],
            )
        ])
        same_occasion = recommend_outfits(
            wardrobe, _fake_predict, occasion="Travel", piece_counts=[2],
            feedback=occasion_mismatch,
        )
        self.assertNotIn(
            target["item_ids"],
            [entry["item_ids"] for entry in same_occasion["recommendations"]],
        )
        different_occasion = recommend_outfits(
            wardrobe, _fake_predict, occasion="Brunch", piece_counts=[2],
            feedback=occasion_mismatch,
        )
        self.assertIn(
            target["item_ids"],
            [entry["item_ids"] for entry in different_occasion["recommendations"]],
        )


class GarmentClassifierTests(unittest.TestCase):
    def setUp(self):
        try:
            import torchvision  # noqa: F401
        except ImportError:
            self.skipTest("torchvision not installed")

    def test_model_loads_and_returns_valid_categories(self):
        import tempfile
        from PIL import Image
        from inference.garment_classifier import CLASS_TO_CATEGORY, classify, pad_to_square

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.png"
            Image.new("RGB", (120, 300), (200, 30, 60)).save(path)
            prediction = classify([path])[0]
            square = pad_to_square(Image.open(path))
        self.assertEqual((224, 224), square.size)
        self.assertEqual(square.getpixel((0, 0)), (255, 255, 255))
        self.assertIn(prediction.model_label, CLASS_TO_CATEGORY)
        self.assertEqual(CLASS_TO_CATEGORY[prediction.model_label][0], prediction.category_name)
        self.assertTrue(0 < prediction.category_confidence <= 1.0001)
        total = sum(c for _, c in prediction.category_alternatives)
        self.assertLessEqual(total, 1.0001)

    def test_every_model_category_validates(self):
        from inference.category_inference import resolve_category
        from inference.garment_classifier import MODEL_CATEGORIES

        for name in MODEL_CATEGORIES:
            with self.subTest(name=name):
                resolve_category(name)


if __name__ == "__main__":
    unittest.main()
