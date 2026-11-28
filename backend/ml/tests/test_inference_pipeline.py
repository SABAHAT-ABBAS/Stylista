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
            "Bottoms": "bottoms",
            "Dresses": "all-body",
            "Outerwear": "outerwear",
            "Shoes": "shoes",
            "Bags": "bags",
            "Accessories": "accessories",
        }
        for application_name, training_name in approved.items():
            self.assertEqual(training_name, resolve_category(application_name))

    def test_unsupported_categories_are_rejected(self) -> None:
        unsupported = (
            "Traditional Wear",
            "Kurti",
            "Kameez",
            "Shalwar",
            "Dupatta",
            "Shalwar Kameez",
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


if __name__ == "__main__":
    unittest.main()
