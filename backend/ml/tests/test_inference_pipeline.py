import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))
BACKEND_DIR = ML_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from inference.aggregation import FeatureAggregationError, aggregate_outfit_features
from inference.category_inference import CategoryInferenceError, resolve_category
from inference.predictor import load_feature_columns, load_model, predict


class InferencePipelineTests(unittest.TestCase):
    def test_feature_schema_is_exactly_ordered(self) -> None:
        columns = load_feature_columns()
        self.assertEqual(543, len(columns))
        self.assertEqual(columns[:512], [f"clip_mean_{index:03d}" for index in range(512)])
        self.assertEqual(
            columns[512:516],
            ["clip_pair_count", "clip_cosine_mean", "clip_cosine_min", "clip_cosine_max"],
        )
        self.assertEqual(columns[-3:], [
            "color_pair_count",
            "color_compatibility_mean",
            "color_distance_mean",
        ])

    def test_model_loads(self) -> None:
        model = load_model()
        self.assertEqual(543, model.n_features_)

    def test_category_mapping_is_explicit(self) -> None:
        approved = {
            "Tops": "tops",
            "Shirt": "tops",
            "T-shirts": "tops",
            "Bottoms": "bottoms",
            "Jeans": "bottoms",
            "Trousers": "bottoms",
            "Dresses": "all-body",
            "Outerwear": "outerwear",
            "Shoes": "shoes",
            "Bags": "bags",
            "Accessories": "accessories",
            "Kurti": "tops",
            "Kameez": "tops",
            "Shalwar": "bottoms",
            "Dupatta": "scarves",
            "Shalwar Kameez": "all-body",
            "Traditional Wear": "all-body",
        }
        for application_name, training_name in approved.items():
            self.assertEqual(training_name, resolve_category(application_name))

    def test_unsupported_categories_are_rejected(self) -> None:
        unsupported = (
            "Traditional Clothing",
            "Unknown Garment",
            "Custom Category",
        )
        for category_name in unsupported:
            with self.assertRaisesRegex(
                CategoryInferenceError,
                "unsupported|no verified mapping",
            ):
                resolve_category(category_name)

    def test_missing_and_nonfinite_features_are_rejected(self) -> None:
        from inference.predictor import PredictionError, features_to_vector

        with self.assertRaises(PredictionError):
            features_to_vector({})

        with self.assertRaises(PredictionError):
            features_to_vector(
                {name: (None if name == "clip_mean_000" else 0.0)
                 for name in load_feature_columns()}
            )

    def test_aggregation_has_exact_width_and_is_finite(self) -> None:
        embeddings = np.eye(512, dtype=np.float32)[:2]
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        features = aggregate_outfit_features(
            embeddings,
            [{"color_1_hex": "#FF0000"}, {"color_1_hex": "#0000FF"}],
            ["tops", "bottoms"],
        )
        columns = load_feature_columns()
        self.assertEqual(set(columns), set(features))
        vector = np.asarray([[features[name] for name in columns]], dtype=np.float32)
        self.assertTrue(np.isfinite(vector).all())

    def test_aggregation_rejects_dimension_mismatch(self) -> None:
        with self.assertRaises(FeatureAggregationError):
            aggregate_outfit_features(
                np.zeros((2, 511), dtype=np.float32),
                [{"color_1_hex": "#FF0000"}, {"color_1_hex": "#0000FF"}],
                ["tops", "bottoms"],
            )

    def test_real_model_predicts_complete_features(self) -> None:
        embeddings = np.eye(512, dtype=np.float32)[:2]
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        features = aggregate_outfit_features(
            embeddings,
            [{"color_1_hex": "#FF0000"}, {"color_1_hex": "#0000FF"}],
            ["tops", "bottoms"],
        )
        result = predict(features)
        self.assertIn(result["compatibility_class"], (0, 1))
        self.assertGreaterEqual(result["score"], 0.0)
        self.assertLessEqual(result["score"], 1.0)

    def test_synthetic_uploaded_images_reach_real_model(self) -> None:
        from inference.outfit_service import predict_uploaded_outfit

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "top.jpg"
            second = Path(directory) / "bottom.png"
            Image.new("RGB", (64, 64), "red").save(first)
            Image.new("RGB", (64, 64), "blue").save(second)
            result = predict_uploaded_outfit(
                [first, second],
                ["Tops", "Bottoms"],
            )
            self.assertIn(result["compatibility_class"], (0, 1))
            self.assertGreaterEqual(result["score"], 0.0)
            self.assertLessEqual(result["score"], 1.0)

    def test_compatibility_endpoint_passes_db_and_uploaded_images(self) -> None:
        from fastapi import HTTPException
        from routers import outfits
        from schemas.outfit import OutfitCompatibilityRequest

        class ScalarQuery:
            def filter(self, *args, **kwargs):
                return self

            def scalar(self):
                return "Tops"

        class FakeDB:
            def query(self, *args, **kwargs):
                return ScalarQuery()

        db = FakeDB()
        user = SimpleNamespace(UserId=123)
        item = SimpleNamespace(
            ItemId=10,
            CategoryId=1,
            ImagePath="/clothing/images/red.jpg",
        )

        with tempfile.TemporaryDirectory() as directory:
            upload_directory = Path(directory)
            uploaded = upload_directory / "red.jpg"
            Image.new("RGB", (64, 64), "red").save(uploaded)

            with (
                patch.object(outfits, "UPLOAD_DIRECTORY", upload_directory),
                patch.object(outfits, "_owned_items", return_value=[item]) as owned,
                patch(
                    "inference.outfit_service.predict_uploaded_outfit",
                    return_value={
                        "compatibility_class": 1,
                        "score": 0.75,
                    },
                ) as predict_images,
            ):
                response = outfits.predict_outfit_compatibility(
                    OutfitCompatibilityRequest(item_ids=[10, 11]),
                    db,
                    user,
                )

        owned.assert_called_once_with(db, [10, 11], 123)
        predict_images.assert_called_once()
        passed_paths, passed_categories = predict_images.call_args.args
        self.assertEqual([str(uploaded)], [str(path) for path in passed_paths])
        self.assertEqual(["Tops"], passed_categories)
        self.assertEqual(1, response.compatibility_class)
        self.assertEqual(0.75, response.score)

    def test_compatibility_endpoint_rejects_missing_image(self) -> None:
        from fastapi import HTTPException
        from routers import outfits
        from schemas.outfit import OutfitCompatibilityRequest

        class ScalarQuery:
            def filter(self, *args, **kwargs):
                return self

            def scalar(self):
                return "Tops"

        class FakeDB:
            def query(self, *args, **kwargs):
                return ScalarQuery()

        item = SimpleNamespace(
            ItemId=10,
            CategoryId=1,
            ImagePath=None,
        )
        with patch.object(outfits, "_owned_items", return_value=[item]):
            with self.assertRaises(HTTPException) as raised:
                outfits.predict_outfit_compatibility(
                    OutfitCompatibilityRequest(item_ids=[10, 11]),
                    FakeDB(),
                    SimpleNamespace(UserId=123),
                )
        self.assertEqual(422, raised.exception.status_code)
        self.assertIn("no uploaded image", raised.exception.detail)

    def test_synthetic_clip_extraction_and_invalid_image(self) -> None:
        from inference.clip_inference import (
            ClipInferenceError,
            extract_clip_embeddings,
        )

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jpg"
            second = Path(directory) / "second.png"
            Image.new("RGB", (64, 64), "red").save(first)
            Image.new("RGB", (64, 64), "blue").save(second)
            embeddings = extract_clip_embeddings([first, second])
            self.assertEqual((2, 512), embeddings.shape)
            self.assertTrue(np.isfinite(embeddings).all())

            invalid = Path(directory) / "invalid.jpg"
            invalid.write_bytes(b"not an image")
            with self.assertRaises(ClipInferenceError):
                extract_clip_embeddings([invalid])

    def test_compatible_prediction_returns_class_1_probability(self) -> None:
        class FakeCompatibleModel:
            classes_ = np.array([0, 1])

            def predict(self, vector):
                return np.array([1])

            def predict_proba(self, vector):
                return np.array([[0.22, 0.78]], dtype=np.float64)

        features = {name: 0.0 for name in load_feature_columns()}
        with patch("inference.predictor.load_model", return_value=FakeCompatibleModel()):
            result = predict(features)

        self.assertEqual(1, result["compatibility_class"])
        self.assertAlmostEqual(0.78, result["score"], places=6)

    def test_incompatible_prediction_returns_class_1_probability(self) -> None:
        class FakeIncompatibleModel:
            classes_ = np.array([0, 1])

            def predict(self, vector):
                return np.array([0])

            def predict_proba(self, vector):
                return np.array([[0.87, 0.13]], dtype=np.float64)

        class FakeReversedClassesModel:
            classes_ = np.array([1, 0])

            def predict(self, vector):
                return np.array([0])

            def predict_proba(self, vector):
                return np.array([[0.19, 0.81]], dtype=np.float64)

        features = {name: 0.0 for name in load_feature_columns()}
        with patch("inference.predictor.load_model", return_value=FakeIncompatibleModel()):
            result = predict(features)

        self.assertEqual(0, result["compatibility_class"])
        self.assertAlmostEqual(0.13, result["score"], places=6)
        self.assertNotAlmostEqual(0.87, result["score"], places=6)

        with patch("inference.predictor.load_model", return_value=FakeReversedClassesModel()):
            reversed_result = predict(features)

        self.assertEqual(0, reversed_result["compatibility_class"])
        self.assertAlmostEqual(0.19, reversed_result["score"], places=6)

    def test_predict_rejects_model_without_compatibility_class_1(self) -> None:
        from inference.predictor import PredictionError

        class FakeSingleClassModel:
            classes_ = np.array([0])

            def predict(self, vector):
                return np.array([0])

            def predict_proba(self, vector):
                return np.array([[1.0]], dtype=np.float64)

        features = {name: 0.0 for name in load_feature_columns()}
        with patch("inference.predictor.load_model", return_value=FakeSingleClassModel()):
            with self.assertRaises(PredictionError):
                predict(features)

    def test_load_model_is_cached_and_errors_are_not_cached(self) -> None:
        from inference.predictor import PredictionError

        sentinel_model = object()
        load_model.cache_clear()
        try:
            with patch(
                "inference.predictor.joblib.load",
                side_effect=OSError("disk unavailable"),
            ) as failing_load:
                with self.assertRaises(PredictionError):
                    load_model()
                failing_load.assert_called_once()

            with patch(
                "inference.predictor.joblib.load",
                return_value=sentinel_model,
            ) as mock_load:
                first = load_model()
                second = load_model()

            self.assertIs(sentinel_model, first)
            self.assertIs(first, second)
            mock_load.assert_called_once()
        finally:
            load_model.cache_clear()

    def test_foreground_rgba_colour_extraction_ignores_transparent_background(
        self,
    ) -> None:
        from preprocessing.extract_colors import extract_dominant_colors_from_rgba

        rgba = Image.new("RGBA", (100, 100), (245, 245, 245, 0))
        for x in range(30, 70):
            for y in range(25, 75):
                rgba.putpixel((x, y), (20, 60, 160, 255))

        colors = extract_dominant_colors_from_rgba(rgba, number_of_colors=5)
        self.assertEqual(5, len(colors))
        self.assertEqual("Blue", colors[0]["name"])
        self.assertNotEqual("#F5F5F5", colors[0]["hex"])

    def test_color_inference_uses_cutout_and_reports_fallback_on_segmentation_failure(
        self,
    ) -> None:
        from inference.color_inference import extract_dominant_color_records

        with tempfile.TemporaryDirectory() as directory:
            raw_path = Path(directory) / "garment.png"
            cutout_path = Path(directory) / "garment_cutout.png"

            raw_img = Image.new("RGB", (100, 100), (240, 240, 240))
            for x in range(35, 65):
                for y in range(35, 65):
                    raw_img.putpixel((x, y), (180, 130, 30))
            raw_img.save(raw_path)

            cutout_img = Image.new("RGBA", (100, 100), (240, 240, 240, 0))
            for x in range(35, 65):
                for y in range(35, 65):
                    cutout_img.putpixel((x, y), (180, 130, 30, 255))
            cutout_img.save(cutout_path)

            fg_records = extract_dominant_color_records(
                [raw_path],
                cutout_paths=[cutout_path],
            )
            self.assertEqual("foreground_mask", fg_records[0]["color_source"])
            self.assertIsNone(fg_records[0]["color_warning"])
            self.assertEqual(5, len(fg_records[0]["color_palette_hexes"]))
            self.assertEqual(5, len(fg_records[0]["color_palette_names"]))
            self.assertEqual(5, len(fg_records[0]["color_palette_rgb"]))
            self.assertAlmostEqual(
                1.0, sum(fg_records[0]["color_palette_weights"]), places=5
            )
            self.assertEqual("#B4821E", fg_records[0]["color_1_hex"])

            with patch(
                "inference.color_inference._extract_foreground_colors",
                side_effect=ValueError("unreliable mask"),
            ):
                fallback_records = extract_dominant_color_records([raw_path])
            self.assertEqual(
                "raw_image_fallback", fallback_records[0]["color_source"]
            )
            self.assertIsNotNone(fallback_records[0]["color_warning"])
            self.assertIn("unreliable mask", fallback_records[0]["color_warning"])

    def test_structural_validation_rules_and_western_desi_fusion(self) -> None:
        from inference.structural_validation import validate_outfit_structure

        valid_fusion = validate_outfit_structure(
            ["Tops", "Shalwar"],
            ["tops", "bottoms"],
            item_labels=["Office Shirt (Tops)", "White Shalwar (Shalwar)"],
            item_styles=["Indo-Western Fusion", None],
        )
        self.assertTrue(valid_fusion["is_valid"])
        self.assertEqual([], valid_fusion["issues"])

        invalid_default_pairing = validate_outfit_structure(
            ["Tops", "Shalwar"],
            ["tops", "bottoms"],
            item_labels=["Office Shirt (Tops)", "White Shalwar (Shalwar)"],
        )
        self.assertFalse(invalid_default_pairing["is_valid"])
        self.assertTrue(
            any("not a suitable default match" in msg for msg in invalid_default_pairing["issues"])
        )

        layered_traditional_look = validate_outfit_structure(
            ["Sherwani", "Outerwear"],
            ["all-body", "outerwear"],
            item_labels=["Wool Sherwani (Sherwani)", "Tailored Coat (Outerwear)"],
            require_complete=True,
        )
        self.assertTrue(layered_traditional_look["is_valid"])
        self.assertEqual([], layered_traditional_look["issues"])
        self.assertTrue(
            any(
                "outer layer and main outfit" in warning
                for warning in layered_traditional_look["warnings"]
            )
        )

        valid_kurti_jeans = validate_outfit_structure(
            ["Kurti", "Bottoms", "Dupatta"],
            ["tops", "bottoms", "scarves"],
        )
        self.assertTrue(valid_kurti_jeans["is_valid"])
        self.assertEqual([], valid_kurti_jeans["issues"])

        invalid_two_bottoms = validate_outfit_structure(
            ["Bottoms", "Shalwar"],
            ["bottoms", "bottoms"],
            item_labels=["Blue Jeans (Bottoms)", "White Shalwar (Shalwar)"],
        )
        self.assertFalse(invalid_two_bottoms["is_valid"])
        self.assertTrue(
            any("multiple bottom" in msg.lower() for msg in invalid_two_bottoms["issues"])
        )

        invalid_sk_with_bottom = validate_outfit_structure(
            ["Shalwar Kameez", "Bottoms"],
            ["all-body", "bottoms"],
        )
        self.assertFalse(invalid_sk_with_bottom["is_valid"])
        self.assertTrue(
            any("shalwar kameez" in msg.lower() for msg in invalid_sk_with_bottom["issues"])
        )

        invalid_no_core = validate_outfit_structure(
            ["Shoes", "Bags"],
            ["shoes", "bags"],
        )
        self.assertFalse(invalid_no_core["is_valid"])

        warn_missing_top = validate_outfit_structure(
            ["Accessories", "Bottoms"],
            ["accessories", "bottoms"],
        )
        self.assertTrue(warn_missing_top["is_valid"])
        self.assertEqual([], warn_missing_top["issues"])
        self.assertEqual(1, len(warn_missing_top["warnings"]))

    def test_predict_uploaded_outfit_returns_separated_sections(self) -> None:
        from inference.outfit_service import predict_uploaded_outfit

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "top.png"
            second = Path(directory) / "bottom.png"
            first_cut = Path(directory) / "top_cut.png"
            second_cut = Path(directory) / "bottom_cut.png"

            Image.new("RGB", (64, 64), (240, 240, 240)).save(first)
            Image.new("RGB", (64, 64), (240, 240, 240)).save(second)

            top_rgba = Image.new("RGBA", (64, 64), (240, 240, 240, 0))
            bot_rgba = Image.new("RGBA", (64, 64), (240, 240, 240, 0))
            for x in range(16, 48):
                for y in range(16, 48):
                    top_rgba.putpixel((x, y), (30, 80, 170, 255))
                    bot_rgba.putpixel((x, y), (200, 150, 40, 255))
            top_rgba.save(first_cut)
            bot_rgba.save(second_cut)

            result = predict_uploaded_outfit(
                [first, second],
                ["Tops", "Bottoms"],
                cutout_paths=[first_cut, second_cut],
                item_ids=[101, 102],
                item_labels=["Office Shirt (Tops)", "Blue Jeans (Bottoms)"],
            )

        self.assertIn(result["compatibility_class"], (0, 1))
        self.assertEqual(
            result["score"],
            result["model_prediction"]["raw_compatibility_probability"],
        )
        self.assertTrue(result["structural_validation"]["is_valid"])
        self.assertFalse(result["final_assessment"]["gated_by_structure"])
        self.assertEqual(
            result["compatibility_class"] == 1,
            result["final_assessment"]["is_compatible"],
        )
        self.assertEqual(
            "complete",
            result["color_analysis"]["foreground_extraction_status"],
        )
        self.assertEqual(2, len(result["color_analysis"]["items"]))
        self.assertEqual(
            ["#1E50AA", "#C89628"],
            [item["dominant_hex"] for item in result["color_analysis"]["items"]],
        )

    def test_structural_rejection_gates_positive_ml_prediction_for_two_bottoms(
        self,
    ) -> None:
        from inference.outfit_service import predict_uploaded_outfit

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "jeans1.png"
            second = Path(directory) / "jeans2.png"
            Image.new("RGB", (64, 64), (30, 50, 90)).save(first)
            Image.new("RGB", (64, 64), (190, 140, 35)).save(second)

            fake_embeddings = np.eye(512, dtype=np.float32)[:2]
            fake_colors = [
                {
                    "color_1_hex": "#213450",
                    "color_1_name": "Blue",
                    "color_source": "foreground_mask",
                    "color_warning": None,
                },
                {
                    "color_1_hex": "#B17020",
                    "color_1_name": "Orange",
                    "color_source": "foreground_mask",
                    "color_warning": None,
                },
            ]
            with (
                patch(
                    "inference.outfit_service.extract_clip_embeddings",
                    return_value=fake_embeddings,
                ),
                patch(
                    "inference.outfit_service.extract_dominant_color_records",
                    return_value=fake_colors,
                ),
                patch(
                    "inference.outfit_service.predict",
                    return_value={"compatibility_class": 1, "score": 0.93},
                ),
            ):
                result = predict_uploaded_outfit(
                    [first, second],
                    ["Bottoms", "Bottoms"],
                    item_ids=[2023, 2024],
                    item_labels=["Jeans (Bottoms)", "Jeans (Bottoms)"],
                )

        self.assertFalse(result["structural_validation"]["is_valid"])
        self.assertEqual("invalid_structure", result["final_assessment"]["status"])
        self.assertFalse(result["final_assessment"]["is_compatible"])
        self.assertEqual(
            "Invalid Outfit Structure",
            result["final_assessment"]["label"],
        )
        self.assertTrue(result["final_assessment"]["gated_by_structure"])
        self.assertEqual(0, result["compatibility_class"])
        self.assertEqual(1, result["model_prediction"]["compatibility_class"])
        self.assertAlmostEqual(
            0.93,
            result["model_prediction"]["raw_compatibility_probability"],
            places=6,
        )
        self.assertIn(
            "internal raw lightgbm diagnostic",
            result["model_prediction"]["note"].lower(),
        )

    def test_two_tops_are_structurally_invalid_while_preserving_raw_diagnostics(
        self,
    ) -> None:
        from inference.outfit_service import predict_uploaded_outfit

        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "shirt1.png"
            second = Path(directory) / "shirt2.png"
            Image.new("RGB", (64, 64), (30, 80, 150)).save(first)
            Image.new("RGB", (64, 64), (200, 200, 200)).save(second)

            fake_embeddings = np.eye(512, dtype=np.float32)[:2]
            fake_colors = [
                {
                    "color_1_hex": "#1E5096",
                    "color_1_name": "Blue",
                    "color_source": "foreground_mask",
                    "color_warning": None,
                },
                {
                    "color_1_hex": "#C8C8C8",
                    "color_1_name": "Gray",
                    "color_source": "foreground_mask",
                    "color_warning": None,
                },
            ]
            with (
                patch(
                    "inference.outfit_service.extract_clip_embeddings",
                    return_value=fake_embeddings,
                ),
                patch(
                    "inference.outfit_service.extract_dominant_color_records",
                    return_value=fake_colors,
                ),
                patch(
                    "inference.outfit_service.predict",
                    return_value={"compatibility_class": 1, "score": 0.96},
                ),
            ):
                result = predict_uploaded_outfit(
                    [first, second],
                    ["Tops", "Tops"],
                    item_ids=[1, 2],
                    item_labels=["Blue Shirt (Tops)", "White Tee (Tops)"],
                )

        self.assertFalse(result["structural_validation"]["is_valid"])
        self.assertTrue(
            any("multiple top" in msg.lower() for msg in result["structural_validation"]["issues"])
        )
        self.assertEqual("invalid_structure", result["final_assessment"]["status"])
        self.assertFalse(result["final_assessment"]["is_compatible"])
        self.assertEqual("Invalid Outfit Structure", result["final_assessment"]["label"])
        self.assertEqual(0, result["compatibility_class"])
        # Raw model prediction preserved internally (not zeroed out)
        self.assertEqual(1, result["model_prediction"]["compatibility_class"])
        self.assertAlmostEqual(
            0.96,
            result["model_prediction"]["raw_compatibility_probability"],
            places=6,
        )

    def test_valid_three_piece_western_outfit_passes_structural_gate(
        self,
    ) -> None:
        from inference.outfit_service import predict_uploaded_outfit

        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for idx in range(3):
                p = Path(directory) / f"piece_{idx}.png"
                Image.new("RGB", (32, 32), (40 + idx * 50, 60, 100)).save(p)
                paths.append(p)

            fake_embeddings = np.eye(512, dtype=np.float32)[:3]
            fake_colors = [
                {
                    "color_1_hex": "#283C64",
                    "color_1_name": "Blue",
                    "color_source": "foreground_mask",
                    "color_warning": None,
                }
                for _ in range(3)
            ]
            with (
                patch(
                    "inference.outfit_service.extract_clip_embeddings",
                    return_value=fake_embeddings,
                ),
                patch(
                    "inference.outfit_service.extract_dominant_color_records",
                    return_value=fake_colors,
                ),
                patch(
                    "inference.outfit_service.predict",
                    return_value={"compatibility_class": 1, "score": 0.94},
                ),
            ):
                result = predict_uploaded_outfit(
                    paths,
                    ["Tops", "Bottoms", "Outerwear"],
                    item_labels=["T-shirt (Tops)", "Skirt (Bottoms)", "Jacket (Outerwear)"],
                )

        self.assertTrue(result["structural_validation"]["is_valid"])
        self.assertEqual("compatible", result["final_assessment"]["status"])
        self.assertTrue(result["final_assessment"]["is_compatible"])
        self.assertEqual(1, result["compatibility_class"])
        self.assertAlmostEqual(0.94, result["score"], places=6)

    def test_valid_desi_and_western_desi_combinations_pass_structural_gate(
        self,
    ) -> None:
        from inference.outfit_service import predict_uploaded_outfit

        valid_cases = [
            (["Tops", "Bottoms"], ["Office Shirt (Tops)", "Blue Jeans (Bottoms)"]),
            (["Kurti", "Bottoms"], ["Blue Kurti (Kurti)", "Blue Jeans (Bottoms)"]),
            (["Kameez", "Shalwar", "Dupatta"], ["Kameez", "Shalwar", "Dupatta"]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            dummy_paths = []
            for idx in range(3):
                p = Path(directory) / f"item_{idx}.png"
                Image.new("RGB", (32, 32), (50 + idx * 40, 80, 120)).save(p)
                dummy_paths.append(p)

            for categories, labels in valid_cases:
                n = len(categories)
                fake_embeddings = np.eye(512, dtype=np.float32)[:n]
                fake_colors = [
                    {
                        "color_1_hex": "#224488",
                        "color_1_name": "Blue",
                        "color_source": "foreground_mask",
                        "color_warning": None,
                    }
                    for _ in range(n)
                ]
                with (
                    patch(
                        "inference.outfit_service.extract_clip_embeddings",
                        return_value=fake_embeddings,
                    ),
                    patch(
                        "inference.outfit_service.extract_dominant_color_records",
                        return_value=fake_colors,
                    ),
                    patch(
                        "inference.outfit_service.predict",
                        return_value={"compatibility_class": 1, "score": 0.88},
                    ),
                ):
                    result = predict_uploaded_outfit(
                        dummy_paths[:n],
                        categories,
                        item_labels=labels,
                    )

                self.assertTrue(result["structural_validation"]["is_valid"])
                self.assertEqual("compatible", result["final_assessment"]["status"])
                self.assertTrue(result["final_assessment"]["is_compatible"])
                self.assertFalse(result["final_assessment"]["gated_by_structure"])
                self.assertEqual(1, result["compatibility_class"])
                self.assertAlmostEqual(0.88, result["score"], places=6)


if __name__ == "__main__":
    unittest.main()
