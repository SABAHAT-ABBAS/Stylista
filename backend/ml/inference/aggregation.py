from collections import Counter
from itertools import combinations
from typing import Sequence

import numpy as np

from features.color_compatibility import calculate_color_compatibility
from inference.category_inference import CATEGORIES


EMBEDDING_DIMENSION = 512


class FeatureAggregationError(ValueError):
    pass


def _pairwise_summary(
    vectors: list[np.ndarray],
) -> tuple[int, float | None, float | None, float | None]:
    if len(vectors) < 2:
        return 0, None, None, None
    similarities = [
        float(np.dot(first, second))
        for first, second in combinations(vectors, 2)
    ]
    return (
        len(similarities),
        float(np.mean(similarities)),
        float(np.min(similarities)),
        float(np.max(similarities)),
    )


def _color_rgb(hex_color: str) -> np.ndarray:
    return np.asarray(
        [int(hex_color[index:index + 2], 16) for index in (1, 3, 5)],
        dtype=np.float64,
    )


def aggregate_outfit_features(
    embeddings: np.ndarray,
    dominant_colors: Sequence[dict],
    categories: Sequence[str],
) -> dict[str, float | int | None]:
    item_count = len(embeddings)
    if item_count != len(dominant_colors) or item_count != len(categories):
        raise FeatureAggregationError(
            "Embeddings, colours, and categories must describe the same items."
        )
    if embeddings.shape != (item_count, EMBEDDING_DIMENSION):
        raise FeatureAggregationError(
            f"Expected embeddings with shape ({item_count}, 512), "
            f"received {embeddings.shape}."
        )
    if not np.isfinite(embeddings).all():
        raise FeatureAggregationError("Embeddings contain non-finite values.")

    record: dict[str, float | int | None] = {}
    mean_embedding = np.mean(embeddings, axis=0)
    mean_norm = float(np.linalg.norm(mean_embedding))
    if mean_norm > 0:
        mean_embedding = mean_embedding / mean_norm
    for index, value in enumerate(mean_embedding):
        record[f"clip_mean_{index:03d}"] = float(value)

    pair_count, pair_mean, pair_min, pair_max = _pairwise_summary(
        [embedding for embedding in embeddings]
    )
    record.update({
        "clip_pair_count": pair_count,
        "clip_cosine_mean": pair_mean,
        "clip_cosine_min": pair_min,
        "clip_cosine_max": pair_max,
    })

    category_counts = Counter(categories)
    record["category_diversity"] = len(category_counts)
    record["categorized_item_count"] = sum(category_counts.values())
    denominator = max(item_count, 1)
    for category in CATEGORIES:
        count = category_counts[category]
        record[f"category_{category}_count"] = count
        record[f"category_{category}_proportion"] = count / denominator

    compatibility_scores: list[float] = []
    color_distances: list[float] = []
    for first, second in combinations(dominant_colors, 2):
        first_hex = str(first["color_1_hex"])
        second_hex = str(second["color_1_hex"])
        compatibility_scores.append(
            float(
                calculate_color_compatibility(
                    first_hex,
                    second_hex,
                )["compatibility_score"]
            )
        )
        rgb_distance = float(
            np.linalg.norm(_color_rgb(first_hex) - _color_rgb(second_hex))
        )
        color_distances.append(rgb_distance / float(np.sqrt(3 * 255**2)))

    record["color_pair_count"] = len(compatibility_scores)
    record["color_compatibility_mean"] = (
        float(np.mean(compatibility_scores)) if compatibility_scores else None
    )
    record["color_distance_mean"] = (
        float(np.mean(color_distances)) if color_distances else None
    )
    return record
