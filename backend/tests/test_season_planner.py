import unittest

from services.season import (
    item_is_eligible,
    normalize_season,
    shortage_message,
    suggest_season,
)


class SeasonEligibilityTests(unittest.TestCase):
    def test_summer_mode_includes_summer_and_all_seasons(self):
        self.assertTrue(item_is_eligible("summer", "summer"))
        self.assertTrue(item_is_eligible("all_seasons", "summer"))
        self.assertFalse(item_is_eligible("winter", "summer"))

    def test_winter_mode_includes_winter_and_all_seasons(self):
        self.assertTrue(item_is_eligible("winter", "winter"))
        self.assertTrue(item_is_eligible("all_seasons", "winter"))
        self.assertFalse(item_is_eligible("summer", "winter"))

    def test_all_seasons_mode_includes_every_season(self):
        self.assertTrue(item_is_eligible("summer", "all_seasons"))
        self.assertTrue(item_is_eligible("winter", "all_seasons"))
        self.assertTrue(item_is_eligible("all_seasons", "all_seasons"))

    def test_normalization_defaults_unknown_values(self):
        self.assertEqual(normalize_season(None), "all_seasons")
        self.assertEqual(normalize_season("Summer"), "summer")
        self.assertEqual(normalize_season("unknown"), "all_seasons")

    def test_rule_based_fabric_suggestions_do_not_use_category_as_decisive(self):
        summer = suggest_season(item_name="Cotton lawn kurti", category_name="Kurti")
        winter = suggest_season(item_name="Wool fleece jacket", category_name="Jacket")
        unknown = suggest_season(category_name="Kurti")
        self.assertEqual(summer.season, "summer")
        self.assertEqual(winter.season, "winter")
        self.assertEqual(unknown.season, "all_seasons")

    def test_unlined_summer_cue_does_not_match_winter_lined_cue(self):
        suggestion = suggest_season(item_name="Unlined cotton shirt")
        self.assertEqual(suggestion.season, "summer")
        self.assertFalse(suggestion.needs_confirmation)

    def test_coat_is_always_winter_even_with_conflicting_or_missing_attributes(self):
        self.assertEqual(
            suggest_season(category_name="Coats").season,
            "winter",
        )
        self.assertEqual(
            suggest_season(
                item_name="Lightweight cotton lawn coat",
                category_name="Outerwear",
            ).season,
            "winter",
        )
        self.assertEqual(
            suggest_season(model_label="women-jackets_coats").season,
            "winter",
        )
        self.assertEqual(
            suggest_season(item_name="Raincoat").season,
            "winter",
        )
        self.assertEqual(
            suggest_season(item_name="Pea coat").season,
            "winter",
        )

    def test_shortage_message_is_helpful(self):
        message = shortage_message("winter", 0)
        self.assertIn("winter", message.lower())
        self.assertIn("All Seasons", message)


if __name__ == "__main__":
    unittest.main()
