from pathlib import Path
from typing import Sequence

from inference.category_inference import resolve_categories
from inference.clip_inference import extract_clip_embeddings
from inference.color_inference import extract_dominant_color_records
from inference.aggregation import aggregate_outfit_features
from inference.predictor import predict


def predict_uploaded_outfit(
    image_paths: Sequence[Path],
    category_names: Sequence[str],
) -> dict:
    embeddings = extract_clip_embeddings(list(image_paths))
    dominant_colors = extract_dominant_color_records(list(image_paths))
    categories = resolve_categories(category_names)
    features = aggregate_outfit_features(
        embeddings,
        dominant_colors,
        categories,
    )
    return predict(features)
