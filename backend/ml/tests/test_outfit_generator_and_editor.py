import sys
import unittest
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.category_inference import resolve_categories  # noqa: E402
from inference.outfit_editor import edit_outfit_with_instruction, parse_edit_instruction  # noqa: E402
from inference.outfit_generator import (  # noqa: E402
    generate_outfits_from_selection,
    score_combo_rules,
)
from inference.predictor import predict as real_lightgbm_predict  # noqa: E402
from inference.recommendation import FeedbackProfile, WardrobeItem  # noqa: E402
from inference.structural_validation import validate_outfit_structure  # noqa: E402


def _vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def _item(
    item_id: int,
    category: str,
    name: str,
    color_hex: str,
    color_name: str,
    *,
    formality: int = 0,
    busy: float = 0.2,
    model_label: str | None = None,
    style_name: str | None = None,
    seed: int | None = None,
) -> WardrobeItem:
    return WardrobeItem(
        item_id=item_id,
        category_name=category,
        label=f"{name} ({category})",
        embedding=_vec(seed if seed is not None else item_id + 10),
        color_hex=color_hex,
        color_name=color_name,
        model_label=model_label,
        busy=busy,
        formality=formality,
        db_color=color_name,
        style_name=style_name,
    )


def _fake_predict(features):
    score = float(np.clip(0.55 + 0.35 * (features["clip_cosine_mean"] or 0.0), 0.0, 1.0))
    return {"compatibility_class": int(score >= 0.5), "score": score}


class SelectionOutfitGeneratorTests(unittest.TestCase):
    def _sample_wardrobe(self):
        return [
            _item(1, "Kameez", "Black Kameez", "#181818", "black", formality=1, model_label="women_kurta"),
            _item(2, "Bottoms", "Beige Trousers", "#D2BE9B", "beige", formality=1, model_label="WOMEN-Pants"),
            _item(3, "Bottoms", "White Trousers", "#F5F5F0", "white", formality=1, model_label="WOMEN-Pants"),
            _item(4, "Bottoms", "Blue Jeans", "#284B8C", "blue", formality=0, model_label="WOMEN-Denim"),
            _item(5, "Dupatta", "Maroon Dupatta", "#731423", "maroon", formality=1, model_label="dupattas"),
            _item(6, "Bags", "Tan Tote Bag", "#B88C5A", "brown", formality=1),
            _item(7, "Shoes", "Beige Khussa", "#D2BE9B", "beige", formality=1, model_label="mojaris_women"),
            _item(8, "Shoes", "White Sneakers", "#F4F4F0", "white", formality=0),
            _item(9, "Accessories", "Gold Watch", "#C8A550", "gold", formality=1),
        ]

    def test_disliked_generated_outfit_is_suppressed_when_alternatives_exist(self):
        wardrobe = [
            _item(1, "Tops", "Red Top", "#C81E28", "red"),
            _item(2, "Bottoms", "Black Trousers", "#181818", "black"),
            _item(3, "Bottoms", "White Trousers", "#F5F5F0", "white"),
        ]
        baseline = generate_outfits_from_selection(
            [1], wardrobe, _fake_predict, max_results=5
        )
        self.assertEqual(2, len(baseline["outfits"]))
        target = baseline["outfits"][0]
        feedback = FeedbackProfile(disliked={frozenset(target["item_ids"])})

        updated = generate_outfits_from_selection(
            [1], wardrobe, _fake_predict, feedback=feedback, max_results=5
        )
        self.assertNotIn(
            set(target["item_ids"]),
            [set(outfit["item_ids"]) for outfit in updated["outfits"]],
        )
        self.assertNotEqual(
            set(target["item_ids"]),
            set(updated["outfits"][0]["item_ids"]),
            "The exact disliked outfit should move below its neutral alternative.",
        )
        self.assertEqual(1, len(updated["outfits"]))

    def test_selected_bare_pair_is_styled_with_available_shoes_and_accessories(self):
        wardrobe = [
            _item(1, "Tops", "Blue Shirt", "#284B8C", "blue"),
            _item(2, "Bottoms", "Black Pants", "#181818", "black"),
            _item(3, "Shoes", "White Sneakers", "#F5F5F0", "white"),
            _item(4, "Bags", "Tan Tote", "#B88C5A", "brown"),
            _item(5, "Accessories", "Gold Watch", "#C8A550", "gold"),
        ]

        result = generate_outfits_from_selection(
            [1, 2], wardrobe, _fake_predict, max_results=6
        )

        outfits = result["outfits"]
        self.assertTrue(any(3 in outfit["item_ids"] for outfit in outfits))
        self.assertTrue(any(4 in outfit["item_ids"] or 5 in outfit["item_ids"] for outfit in outfits))
        self.assertTrue(all({1, 2} <= set(outfit["item_ids"]) for outfit in outfits))

    def test_single_item_generates_multiple_diverse_complete_outfits(self):
        wardrobe = self._sample_wardrobe()
        result = generate_outfits_from_selection(
            [1], wardrobe, _fake_predict, max_results=5
        )
        outfits = result["outfits"]
        self.assertGreaterEqual(len(outfits), 3)

        seen_sets = set()
        bottoms_used = set()
        for idx, outfit in enumerate(outfits, start=1):
            self.assertEqual(idx, outfit["outfit_number"])
            # Always retains originally selected black kameez
            self.assertIn(1, outfit["item_ids"])
            self.assertEqual([1], outfit["selected_item_ids"])
            # Must be a complete outfit (not just the 1 selected item!)
            self.assertGreaterEqual(outfit["piece_count"], 2)
            self.assertTrue(len(outfit["added_item_ids"]) >= 1)
            # Structurally valid complete outfit
            cats = [
                next(w.category_name for w in wardrobe if w.item_id == item_id)
                for item_id in outfit["item_ids"]
            ]
            check = validate_outfit_structure(
                cats, resolve_categories(cats), require_complete=True
            )
            self.assertTrue(check["is_valid"], check["issues"])
            # No duplicate combinations
            combo_key = frozenset(outfit["item_ids"])
            self.assertNotIn(combo_key, seen_sets)
            seen_sets.add(combo_key)
            for b_id in (2, 3, 4):
                if b_id in outfit["item_ids"]:
                    bottoms_used.add(b_id)

        # Visually different outfits using different bottoms
        self.assertGreaterEqual(len(bottoms_used), 3)

    def test_generator_uses_garment_type_and_cultural_context(self):
        examples = [
            (
                _item(21, "Tops", "Western button-down shirt", "#203050", "navy"),
                _item(22, "Bottoms", "Blue jeans", "#203050", "navy"),
            ),
            (
                _item(23, "Kurti", "Traditional cotton kurti", "#203050", "navy"),
                _item(24, "Shalwar", "Matching shalwar", "#203050", "navy"),
            ),
            (
                _item(25, "Tops", "Everyday T-shirt", "#203050", "navy"),
                _item(26, "Bottoms", "Casual jeans", "#203050", "navy"),
            ),
            (
                _item(
                    27, "Tops", "Formal shirt", "#203050", "navy",
                    formality=3, style_name="Formal",
                ),
                _item(
                    28, "Bottoms", "Formal trousers", "#203050", "navy",
                    formality=3, style_name="Formal",
                ),
            ),
        ]

        for top, bottom in examples:
            with self.subTest(top=top.label, bottom=bottom.label):
                result = generate_outfits_from_selection(
                    [top.item_id], [top, bottom], _fake_predict, max_results=3
                )
                self.assertTrue(result["outfits"])
                self.assertTrue(
                    all(top.item_id in outfit["item_ids"] for outfit in result["outfits"])
                )
                self.assertTrue(
                    all(
                        top.item_id in outfit["selected_item_ids"]
                        and bottom.item_id in outfit["item_ids"]
                        for outfit in result["outfits"]
                    )
                )

    def test_numeric_formality_softly_ranks_outfits_without_overriding_type_rules(self):
        casual_top = _item(
            61, "Tops", "Everyday T-shirt", "#203050", "navy", formality=0
        )
        casual_bottom = _item(
            62, "Bottoms", "Casual jeans", "#181818", "black", formality=0
        )
        bridal_top = _item(
            63, "Tops", "Everyday T-shirt", "#203050", "navy", formality=3,
            seed=casual_top.item_id + 10,
        )

        matched_score, _, _ = score_combo_rules([casual_top, casual_bottom])
        mismatched_score, _, _ = score_combo_rules([bridal_top, casual_bottom])
        self.assertGreater(matched_score, mismatched_score)

        compatible_pairing = validate_outfit_structure(
            ["Tops", "Bottoms"],
            ["tops", "bottoms"],
            item_labels=["Western button-down shirt", "Blue jeans"],
            item_formality=[0, 3],
        )
        self.assertTrue(compatible_pairing["is_valid"])

    def test_western_button_down_rejects_traditional_bottom_but_uses_jeans(self):
        shirt = _item(31, "Tops", "Western button-down shirt", "#181818", "black")
        shalwar = _item(32, "Shalwar", "Black shalwar", "#181818", "black")
        jeans = _item(33, "Bottoms", "Black jeans", "#181818", "black")

        unsuitable = generate_outfits_from_selection(
            [shirt.item_id, shalwar.item_id],
            [shirt, shalwar],
            _fake_predict,
        )
        self.assertEqual([], unsuitable["outfits"])
        self.assertIn("not a suitable default match", unsuitable["message"])

        generated = generate_outfits_from_selection(
            [shirt.item_id],
            [shirt, shalwar, jeans],
            _fake_predict,
            max_results=4,
        )
        self.assertTrue(generated["outfits"])
        self.assertTrue(
            all(
                shirt.item_id in outfit["item_ids"]
                and jeans.item_id in outfit["item_ids"]
                and shalwar.item_id not in outfit["item_ids"]
                for outfit in generated["outfits"]
            )
        )

    def test_classifier_labels_drive_real_recommendations_across_garment_types(self):
        shirt = _item(
            51, "Tops", "Plain top", "#181818", "black",
            model_label="MEN-Shirts_Polos",
        )
        shalwar = _item(
            52, "Bottoms", "Plain bottom", "#181818", "black",
            model_label="leggings_and_salwars",
        )
        jeans = _item(
            53, "Bottoms", "Casual bottom", "#181818", "black",
            model_label="WOMEN-Denim",
        )
        western_result = generate_outfits_from_selection(
            [shirt.item_id],
            [shirt, shalwar, jeans],
            real_lightgbm_predict,
            max_results=4,
        )
        self.assertTrue(western_result["outfits"])
        self.assertTrue(all(
            shirt.item_id in outfit["item_ids"]
            and shirt.item_id in outfit["selected_item_ids"]
            and jeans.item_id in outfit["item_ids"]
            and shalwar.item_id not in outfit["item_ids"]
            for outfit in western_result["outfits"]
        ))

        model_driven_pairs = [
            (
                _item(
                    54, "Tops", "Embellished tunic", "#284B8C", "blue",
                    formality=3, model_label="women_kurta",
                ),
                _item(
                    55, "Bottoms", "Traditional bottom", "#284B8C", "blue",
                    model_label="leggings_and_salwars",
                ),
            ),
            (
                _item(
                    56, "Tops", "Printed top", "#284B8C", "blue",
                    model_label="WOMEN-Tees_Tanks",
                ),
                _item(
                    57, "Bottoms", "Casual bottom", "#284B8C", "blue",
                    model_label="WOMEN-Shorts",
                ),
            ),
            (
                _item(
                    58, "Tops", "Office shirt", "#284B8C", "blue",
                    formality=3, model_label="MEN-Shirts_Polos",
                    style_name="Formal",
                ),
                _item(
                    59, "Bottoms", "Tailored trousers", "#284B8C", "blue",
                    formality=2, model_label="MEN-Pants",
                    style_name="Formal",
                ),
            ),
        ]
        for top, bottom in model_driven_pairs:
            with self.subTest(top=top.label, bottom=bottom.label):
                result = generate_outfits_from_selection(
                    [top.item_id], [top, bottom], _fake_predict, max_results=3
                )
                self.assertTrue(result["outfits"])
                self.assertTrue(all(
                    top.item_id in outfit["item_ids"]
                    and top.item_id in outfit["selected_item_ids"]
                    and bottom.item_id in outfit["item_ids"]
                    for outfit in result["outfits"]
                ))

    def test_explicit_fusion_context_softens_western_shirt_and_shalwar_rule(self):
        shirt = _item(
            41, "Tops", "Western button-down shirt", "#181818", "black",
            style_name="Indo-Western Fusion",
        )
        shalwar = _item(42, "Shalwar", "Black shalwar", "#181818", "black")

        result = generate_outfits_from_selection(
            [shirt.item_id],
            [shirt, shalwar],
            _fake_predict,
        )

        self.assertTrue(result["outfits"])
        self.assertIn(shalwar.item_id, result["outfits"][0]["item_ids"])
        self.assertIn(shirt.item_id, result["outfits"][0]["selected_item_ids"])

    def test_single_layer_selection_explores_five_tops_and_four_bottoms(self):
        tops = [
            _item(item_id, "Tops", f"Top {item_id}", "#224488", "blue")
            for item_id in range(1, 6)
        ]
        bottoms = [
            _item(item_id, "Bottoms", f"Bottom {item_id}", "#181818", "black")
            for item_id in range(6, 10)
        ]
        jacket = _item(10, "Outerwear", "Light Jacket", "#F5F5F0", "white")
        wardrobe = [*tops, *bottoms, jacket]

        result = generate_outfits_from_selection(
            [jacket.item_id], wardrobe, _fake_predict, max_results=6
        )

        top_ids = {item.item_id for item in tops}
        bottom_ids = {item.item_id for item in bottoms}
        used_ids = {
            item_id for outfit in result["outfits"] for item_id in outfit["item_ids"]
        }
        self.assertEqual(top_ids, used_ids & top_ids)
        self.assertEqual(bottom_ids, used_ids & bottom_ids)

    def test_single_item_missing_complements_explains_what_is_missing(self):
        wardrobe = [
            _item(1, "Kameez", "Black Kameez", "#181818", "black", formality=1),
            _item(6, "Bags", "Tan Tote Bag", "#B88C5A", "brown", formality=1),
        ]
        result = generate_outfits_from_selection([1], wardrobe, _fake_predict)
        self.assertEqual([], result["outfits"])
        self.assertIn("bottoms", result["missing_categories"])
        self.assertIn("bottoms", result["message"].lower())

    def test_two_shirts_one_jeans_one_handbag_produces_two_alternatives(self):
        wardrobe = [
            _item(10, "Tops", "Black Shirt", "#181818", "black", model_label="WOMEN-Blouses_Shirts"),
            _item(11, "Tops", "White Shirt", "#F5F5F0", "white", model_label="WOMEN-Blouses_Shirts"),
            _item(12, "Bottoms", "Blue Jeans", "#284B8C", "blue", model_label="WOMEN-Denim"),
            _item(13, "Bags", "Black Handbag", "#1C1C1C", "black"),
            _item(14, "Shoes", "White Sneakers", "#F2F2F2", "white"),
        ]
        result = generate_outfits_from_selection(
            [10, 11, 12, 13], wardrobe, _fake_predict, max_results=6
        )
        outfits = result["outfits"]
        self.assertEqual(2, len(outfits))

        tops_per_outfit = []
        for outfit in outfits:
            ids = set(outfit["item_ids"])
            # Never places both shirts into one outfit
            self.assertFalse({10, 11} <= ids)
            # Keeps selected jeans and handbag
            self.assertIn(12, ids)
            self.assertIn(13, ids)
            tops_per_outfit.append(10 if 10 in ids else 11)
        self.assertEqual({10, 11}, set(tops_per_outfit))

    def test_two_shirts_jeans_skirt_handbag_produces_four_valid_combinations(self):
        wardrobe = [
            _item(10, "Tops", "Black Shirt", "#181818", "black", model_label="WOMEN-Blouses_Shirts"),
            _item(11, "Tops", "White Shirt", "#F5F5F0", "white", model_label="WOMEN-Blouses_Shirts"),
            _item(12, "Bottoms", "Blue Jeans", "#284B8C", "blue", model_label="WOMEN-Denim"),
            _item(15, "Bottoms", "Beige Skirt", "#D2BE9B", "beige", model_label="WOMEN-Skirts"),
            _item(13, "Bags", "Black Handbag", "#1C1C1C", "black"),
        ]
        result = generate_outfits_from_selection(
            [10, 11, 12, 15, 13], wardrobe, _fake_predict, max_results=8
        )
        outfits = result["outfits"]
        self.assertEqual(4, len(outfits))

        observed_pairs = set()
        for outfit in outfits:
            ids = set(outfit["item_ids"])
            self.assertIn(13, ids)
            top = 10 if 10 in ids else 11
            bottom = 12 if 12 in ids else 15
            self.assertFalse({10, 11} <= ids)
            self.assertFalse({12, 15} <= ids)
            observed_pairs.add((top, bottom))

        self.assertEqual({(10, 12), (10, 15), (11, 12), (11, 15)}, observed_pairs)

    def test_complete_six_item_selection_generates_exactly_one_outfit(self):
        wardrobe = [
            _item(1, "Tops", "White Shirt", "#F5F5F0", "white", model_label="WOMEN-Blouses_Shirts"),
            _item(2, "Hijab", "Grey Muffler", "#808080", "grey"),
            _item(3, "Bottoms", "Black Pants", "#181818", "black", model_label="WOMEN-Pants"),
            _item(4, "Accessories", "Black Cap", "#202020", "black"),
            _item(5, "Bags", "Brown Bag", "#6E4628", "brown"),
            _item(6, "Shoes", "White Sneakers", "#F2F2F2", "white"),
            # Extra items in the wardrobe that must NOT be added or create alternatives
            _item(7, "Outerwear", "Denim Jacket", "#284B8C", "blue", model_label="WOMEN-Jackets_Coats"),
            _item(8, "Accessories", "Gold Watch", "#C8A550", "gold"),
            _item(9, "Bottoms", "Blue Jeans", "#284B8C", "blue", model_label="WOMEN-Denim"),
            _item(10, "Shoes", "Black Boots", "#181818", "black"),
        ]
        selected = [1, 2, 3, 4, 5, 6]
        result = generate_outfits_from_selection(
            selected, wardrobe, _fake_predict, max_results=6
        )
        self.assertEqual(1, len(result["outfits"]))
        outfit = result["outfits"][0]
        self.assertEqual(1, outfit["outfit_number"])
        self.assertEqual(set(selected), set(outfit["item_ids"]))
        self.assertEqual(set(selected), set(outfit["selected_item_ids"]))
        self.assertEqual([], outfit["added_item_ids"])
        self.assertEqual(6, outfit["piece_count"])

    def test_complete_outfit_with_two_accessories_keeps_all_in_single_outfit(self):
        # Even if both Muffler and Cap are stored under Accessories, keep all 6 in ONE outfit
        wardrobe = [
            _item(1, "Tops", "White Shirt", "#F5F5F0", "white"),
            _item(2, "Accessories", "Wool Muffler", "#808080", "grey"),
            _item(3, "Bottoms", "Black Pants", "#181818", "black"),
            _item(4, "Accessories", "Baseball Cap", "#202020", "black"),
            _item(5, "Bags", "Crossbody Bag", "#6E4628", "brown"),
            _item(6, "Shoes", "Sneakers", "#F2F2F2", "white"),
            _item(7, "Outerwear", "Jacket", "#284B8C", "blue"),
        ]
        selected = [1, 2, 3, 4, 5, 6]
        result = generate_outfits_from_selection(selected, wardrobe, _fake_predict)
        self.assertEqual(1, len(result["outfits"]))
        self.assertEqual(set(selected), set(result["outfits"][0]["item_ids"]))
        self.assertEqual([], result["outfits"][0]["added_item_ids"])

    def test_funeral_one_piece_generates_without_accessories(self):
        wardrobe = [
            _item(21, "Dresses", "Plain black modest dress", "#171717", "black", formality=1),
            _item(22, "Bags", "Black handbag", "#171717", "black", formality=1),
            _item(23, "Shoes", "Black formal shoes", "#171717", "black", formality=1),
            _item(24, "Accessories", "Black glasses", "#171717", "black", formality=1),
            _item(25, "Tops", "Gold embroidered bridal blouse", "#A08020", "gold", formality=3),
        ]

        result = generate_outfits_from_selection(
            [21], wardrobe, _fake_predict, occasion="Funeral"
        )

        self.assertEqual(1, len(result["outfits"]))
        self.assertEqual([21], result["outfits"][0]["item_ids"])
        self.assertEqual([21], result["selected_item_ids"])
        self.assertEqual([], result["missing_categories"])

    def test_funeral_selection_omits_accessories_but_keeps_clothing_combination(self):
        wardrobe = [
            _item(31, "Tops", "Plain black blouse", "#171717", "black", formality=1),
            _item(32, "Bottoms", "Plain black trousers", "#171717", "black", formality=1),
            _item(33, "Bags", "Black handbag", "#171717", "black", formality=1),
        ]

        result = generate_outfits_from_selection(
            [31, 33], wardrobe, _fake_predict, occasion="Funeral"
        )

        self.assertTrue(result["outfits"])
        self.assertEqual([31], result["selected_item_ids"])
        self.assertTrue(all(
            set(outfit["item_ids"]) == {31, 32}
            for outfit in result["outfits"]
        ))
        self.assertIn("accessories", result["message"])

    def test_alternative_shirts_with_pants_and_shoes_produce_exact_pairs_without_duplicates(self):
        wardrobe = [
            _item(1, "Tops", "Black Shirt", "#181818", "black"),
            _item(2, "Tops", "White Shirt", "#F5F5F0", "white"),
            _item(3, "Bottoms", "Blue Pants", "#284B8C", "blue"),
            _item(4, "Shoes", "Sneakers", "#F2F2F2", "white"),
            # Extra items that shouldn't duplicate or bloat already-complete alternatives
            _item(5, "Bags", "Tote Bag", "#B88C5A", "brown"),
            _item(6, "Outerwear", "Jacket", "#202020", "black"),
        ]
        result = generate_outfits_from_selection(
            [1, 2, 3, 4], wardrobe, _fake_predict, max_results=6
        )
        outfits = result["outfits"]
        self.assertEqual(2, len(outfits))
        combos = {frozenset(o["item_ids"]) for o in outfits}
        self.assertEqual({frozenset({1, 3, 4}), frozenset({2, 3, 4})}, combos)
        for o in outfits:
            self.assertEqual([], o["added_item_ids"])

    def test_real_lightgbm_model_scores_generated_outfits(self):
        wardrobe = self._sample_wardrobe()
        result = generate_outfits_from_selection(
            [1], wardrobe, real_lightgbm_predict, max_results=3
        )
        self.assertGreaterEqual(len(result["outfits"]), 3)
        for outfit in result["outfits"]:
            self.assertIn(outfit["model_class"], (0, 1))
            self.assertGreaterEqual(outfit["model_probability"], 0.0)
            self.assertLessEqual(outfit["model_probability"], 1.0)


class NaturalLanguageOutfitEditorTests(unittest.TestCase):
    def _wardrobe(self):
        return [
            _item(1, "Tops", "Grey Sweater", "#808080", "grey", formality=1, model_label="WOMEN-Sweaters"),
            _item(2, "Bottoms", "Blue Jeans", "#284B8C", "blue", formality=0, model_label="WOMEN-Denim"),
            _item(3, "Bottoms", "Black Trousers", "#181818", "black", formality=2, model_label="WOMEN-Pants"),
            _item(4, "Bottoms", "Beige Trousers", "#D6C4A4", "beige", formality=1, model_label="WOMEN-Pants"),
            _item(5, "Bottoms", "Pleated Skirt", "#C8A888", "beige", formality=1, model_label="WOMEN-Skirts"),
            _item(6, "Bags", "Black Handbag", "#1C1C1C", "black", formality=1),
            _item(7, "Bags", "Tan Crossbody Bag", "#B88C5A", "brown", formality=0),
            _item(8, "Shoes", "Black Heels", "#1C1C1C", "black", formality=2),
            _item(9, "Shoes", "White Sneakers", "#F5F5F0", "white", formality=0),
            _item(10, "Outerwear", "Formal Navy Blazer", "#192350", "navy", formality=2, model_label="WOMEN-Jackets_Coats"),
        ]

    def test_add_complementary_bag(self):
        wardrobe = self._wardrobe()
        res = edit_outfit_with_instruction(
            [1, 2, 9],
            "Add a bag that complements this look.",
            wardrobe,
            _fake_predict,
            locked_item_ids=[1],
        )
        self.assertTrue(res["modified"])
        self.assertEqual("updated", res["status"])
        ids = set(res["outfit"]["item_ids"])
        self.assertTrue({1, 2, 9} < ids)
        self.assertTrue(bool({6, 7} & ids))
        self.assertEqual(4, res["outfit"]["piece_count"])

    def test_replace_jeans_with_skirt_preserving_sweater(self):
        wardrobe = self._wardrobe()
        res = edit_outfit_with_instruction(
            [1, 2, 6],
            "Can you pair the same sweater with a skirt instead of jeans?",
            wardrobe,
            _fake_predict,
            locked_item_ids=[1],
        )
        self.assertTrue(res["modified"])
        self.assertEqual("updated", res["status"])
        ids = set(res["outfit"]["item_ids"])
        self.assertIn(1, ids)  # sweater preserved
        self.assertIn(6, ids)  # handbag preserved
        self.assertIn(5, ids)  # skirt added
        self.assertNotIn(2, ids)  # jeans removed

    def test_replace_black_trousers_with_something_lighter(self):
        wardrobe = self._wardrobe()
        res = edit_outfit_with_instruction(
            [1, 3, 6],
            "Replace the black trousers with something lighter.",
            wardrobe,
            _fake_predict,
            locked_item_ids=[1],
        )
        self.assertTrue(res["modified"])
        self.assertEqual("updated", res["status"])
        ids = set(res["outfit"]["item_ids"])
        self.assertIn(1, ids)
        self.assertIn(6, ids)
        self.assertNotIn(3, ids)
        self.assertIn(4, ids)  # beige trousers chosen over black

    def test_make_outfit_more_casual_preserves_locked_item(self):
        wardrobe = self._wardrobe()
        res = edit_outfit_with_instruction(
            [1, 3, 8, 10],
            "Make this outfit more casual.",
            wardrobe,
            _fake_predict,
            locked_item_ids=[1],
        )
        self.assertTrue(res["modified"])
        self.assertEqual("updated", res["status"])
        ids = set(res["outfit"]["item_ids"])
        self.assertIn(1, ids)  # locked sweater preserved
        by_id = {item.item_id: item for item in wardrobe}
        old_avg = sum(by_id[i].formality for i in (1, 3, 8, 10)) / 4
        new_avg = sum(by_id[i].formality for i in ids) / len(ids)
        self.assertLess(new_avg, old_avg)

    def test_remove_handbag_recalculates_compatibility(self):
        wardrobe = self._wardrobe()
        res = edit_outfit_with_instruction(
            [1, 2, 6],
            "Remove the handbag.",
            wardrobe,
            real_lightgbm_predict,
            locked_item_ids=[1],
        )
        self.assertTrue(res["modified"])
        self.assertEqual("updated", res["status"])
        self.assertEqual([6], res["removed_item_ids"])
        self.assertEqual({1, 2}, set(res["outfit"]["item_ids"]))
        self.assertGreaterEqual(res["outfit"]["model_probability"], 0.0)

    def test_unavailable_clothing_returns_clear_explanation(self):
        wardrobe = [item for item in self._wardrobe() if item.item_id != 5]  # no skirt
        res = edit_outfit_with_instruction(
            [1, 2, 6],
            "Can you pair the same sweater with a skirt instead of jeans?",
            wardrobe,
            _fake_predict,
        )
        self.assertFalse(res["modified"])
        self.assertEqual("no_match", res["status"])
        self.assertIsNone(res["outfit"])
        self.assertIn("skirt", res["message"].lower())

    def test_ambiguous_instruction_asks_clarification(self):
        wardrobe = self._wardrobe()
        res = edit_outfit_with_instruction(
            [1, 2, 6],
            "Change it",
            wardrobe,
            _fake_predict,
        )
        self.assertFalse(res["modified"])
        self.assertEqual("needs_clarification", res["status"])
        self.assertIsNone(res["outfit"])
        self.assertTrue(res["message"])

    def test_parse_intent_clauses(self):
        i1 = parse_edit_instruction("Can you pair the same sweater with a skirt instead of jeans?")
        self.assertEqual("replace", i1.action)
        self.assertEqual("jeans", i1.target_piece)
        self.assertEqual("skirt", i1.replacement_piece)
        self.assertIn("sweater", i1.preserve_pieces)

        i2 = parse_edit_instruction("Replace the black trousers with something lighter.")
        self.assertEqual("replace", i2.action)
        self.assertEqual("trousers", i2.target_piece)
        self.assertEqual("black", i2.target_colour)
        self.assertEqual("lighter", i2.tone)


if __name__ == "__main__":
    unittest.main()
