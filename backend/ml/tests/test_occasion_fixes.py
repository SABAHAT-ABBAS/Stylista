"""Weddings, funerals and fair outfit generation on large wardrobes."""
import sys
import unittest
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.recommendation import (  # noqa: E402
    WardrobeItem,
    generate_candidates,
    recommend_outfits,
)


def _predict(features):
    return {"compatibility_class": 1, "score": 0.6}


def _item(item_id, category, name, formality=0, color="#1A1A1A", color_name="black", busy=0.1, label=None):
    rng = np.random.default_rng(item_id)
    embedding = rng.normal(size=512).astype(np.float32)
    return WardrobeItem(
        item_id=item_id, category_name=category, label=f"{name} ({category})",
        embedding=embedding / np.linalg.norm(embedding), color_hex=color,
        color_name=color_name, model_label=label, busy=busy, formality=formality,
    )


def _big_wardrobe():
    items = []
    next_id = 1
    for _ in range(25):  # lots of kurtis + bottoms used to crowd out dresses
        items.append(_item(next_id, "Kurti", "printed kurti", formality=0, color="#9A8F80", color_name="beige"))
        next_id += 1
    for _ in range(12):
        items.append(_item(next_id, "Bottoms", "trousers", formality=1))
        next_id += 1
    items.append(_item(500, "Dresses", "embellished party gown", formality=2, color="#AA466E", color_name="magenta", label="WOMEN-Dresses"))
    items.append(_item(501, "Bags", "black bag", formality=1))
    items.append(_item(502, "Kurti", "plain white kurti", formality=0, color="#F2F0EA", color_name="white"))
    items.append(_item(503, "Bottoms", "black jeans", formality=0))
    items.append(_item(504, "Kurti", "pink kurti", formality=1, color="#BC899E", color_name="pink"))
    items.append(_item(505, "Bottoms", "grey joggers", formality=1, color="#777777", color_name="grey"))
    return items


class OccasionFixTests(unittest.TestCase):
    def test_dresses_are_generated_even_with_many_kurtis(self):
        candidates, _ = generate_candidates(_big_wardrobe())
        self.assertTrue(any(500 in {i.item_id for i in c["items"]} for c in candidates))

    def test_wedding_includes_the_party_gown(self):
        result = recommend_outfits(_big_wardrobe(), _predict, occasion="Wedding", max_results=10)
        ids = [set(entry["item_ids"]) for entry in result["recommendations"]]
        self.assertTrue(any(500 in combo for combo in ids), ids)
        self.assertFalse(any(505 in combo for combo in ids), "joggers at a wedding")

    def test_funeral_prefers_plain_sober_desi_and_skips_jeans_and_pink(self):
        result = recommend_outfits(_big_wardrobe(), _predict, occasion="Funeral", max_results=10)
        ids = [set(entry["item_ids"]) for entry in result["recommendations"]]
        self.assertTrue(ids)
        self.assertTrue(any(502 in combo for combo in ids), "plain white kurti missing")
        for combo in ids:
            self.assertNotIn(503, combo)  # jeans
            self.assertNotIn(504, combo)  # pink
            self.assertNotIn(500, combo)  # party gown


if __name__ == "__main__":
    unittest.main()
