"""Per-user taste learning (reinforcement learning) and batched scoring."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference.taste_bandit import (  # noqa: E402
    DIM,
    REWARDS,
    TasteModel,
    outfit_features,
)


def _item(rng, busy=None, formality=None):
    embedding = rng.normal(size=512)
    return SimpleNamespace(
        embedding=embedding / np.linalg.norm(embedding),
        formality=int(rng.integers(0, 4)) if formality is None else formality,
        busy=float(rng.random()) if busy is None else busy,
        color_hex="#%06x" % int(rng.integers(0, 0xFFFFFF)),
    )


class TasteBanditTests(unittest.TestCase):
    def test_features_are_finite_and_sized(self):
        rng = np.random.default_rng(0)
        x = outfit_features([_item(rng), _item(rng)], "desi", "Eid")
        self.assertEqual(x.shape, (DIM,))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[0], 1.0)

    def test_new_user_gets_no_bonus(self):
        rng = np.random.default_rng(1)
        score = TasteModel().scorer(rng)
        self.assertEqual(score([_item(rng), _item(rng)], "western"), 0.0)

    def test_learns_a_users_taste(self):
        rng = np.random.default_rng(2)
        outfits = [
            ([_item(rng) for _ in range(int(rng.integers(2, 5)))],
             str(rng.choice(["western", "desi", "fusion"])))
            for _ in range(200)
        ]

        def truth(combo, style):  # this user loves plain desi outfits
            return (1.0 if style == "desi" else -0.5) - 1.2 * np.mean([i.busy for i in combo])

        model = TasteModel()
        for _ in range(15):
            scorer = model.scorer(rng)
            for combo, style in sorted(outfits, key=lambda o: -scorer(*o))[:3]:
                reward = REWARDS["like"] if truth(combo, style) > 0 else REWARDS["dislike"]
                model.update(outfit_features(combo, style), reward)
        greedy = model.scorer(explore=False)
        top = sorted(outfits, key=lambda o: -greedy(*o))[:20]
        baseline = np.mean([truth(*o) for o in outfits])
        self.assertGreater(np.mean([truth(*o) for o in top]), baseline + 0.5)
        self.assertGreater(model.mean()[2], 0)  # style_desi learned as a like

    def test_bonus_is_bounded(self):
        rng = np.random.default_rng(3)
        model = TasteModel()
        combo = [_item(rng), _item(rng)]
        for _ in range(50):
            model.update(outfit_features(combo, "desi"), 1.0)
        bonus = model.scorer(rng)(combo, "desi")
        self.assertLessEqual(abs(bonus), 0.35 + 1e-9)
        self.assertGreater(bonus, 0)

    def test_round_trip_storage(self):
        rng = np.random.default_rng(4)
        model = TasteModel()
        model.update(outfit_features([_item(rng), _item(rng)], "fusion"), -1.0)
        loaded = TasteModel.from_json(model.to_json())
        self.assertEqual(loaded.updates, 1)
        np.testing.assert_allclose(loaded.mean(), model.mean(), atol=1e-4)
        self.assertEqual(TasteModel.from_json("not json").updates, 0)


class BatchPredictorTests(unittest.TestCase):
    def test_batch_matches_single_predictions(self):
        from inference import predictor

        columns = predictor.load_feature_columns()
        rng = np.random.default_rng(5)
        rows = [dict(zip(columns, rng.normal(size=len(columns)).tolist())) for _ in range(80)]
        singles = [predictor.predict(row) for row in rows]
        batch = predictor.predict.many(rows)
        for one, many in zip(singles, batch):
            self.assertEqual(one["compatibility_class"], many["compatibility_class"])
            self.assertAlmostEqual(one["score"], many["score"], places=9)


if __name__ == "__main__":
    unittest.main()
