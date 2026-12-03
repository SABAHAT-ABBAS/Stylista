import logging
from pathlib import Path
from typing import Sequence

from inference.aggregation import aggregate_outfit_features
from inference.category_inference import resolve_categories
from inference.clip_inference import extract_clip_embeddings
from inference.color_inference import extract_dominant_color_records
from inference.predictor import predict
from inference.structural_validation import validate_outfit_structure

logger = logging.getLogger(__name__)


def _build_color_analysis(
    dominant_colors: Sequence[dict],
    features: dict[str, float | int | None],
    item_ids: Sequence[int] | None = None,
    item_labels: Sequence[str] | None = None,
) -> dict:
    items: list[dict] = []
    warnings: list[str] = []
    foreground_count = 0

    for index, record in enumerate(dominant_colors):
        source = str(record.get("color_source", "foreground_mask"))
        warning = record.get("color_warning")
        if source == "foreground_mask":
            foreground_count += 1
        elif warning:
            prefix = (
                f"{item_labels[index]}: "
                if item_labels is not None
                and index < len(item_labels)
                and item_labels[index]
                else f"Item {index + 1}: "
            )
            warnings.append(f"{prefix}{warning}")

        items.append({
            "item_id": (
                item_ids[index]
                if item_ids is not None and index < len(item_ids)
                else None
            ),
            "dominant_hex": str(record["color_1_hex"]),
            "color_name": record.get("color_1_name"),
            "source": source,
            "warning": warning,
        })

    if foreground_count == len(items) and items:
        status = "complete"
    elif foreground_count == 0:
        status = "fallback"
    else:
        status = "partial"

    mean_compat = features.get("color_compatibility_mean")
    mean_dist = features.get("color_distance_mean")

    return {
        "foreground_extraction_status": status,
        "mean_compatibility_score": (
            float(mean_compat) if mean_compat is not None else None
        ),
        "mean_color_distance": (
            float(mean_dist) if mean_dist is not None else None
        ),
        "items": items,
        "warnings": warnings,
    }


def predict_uploaded_outfit(
    image_paths: Sequence[Path],
    category_names: Sequence[str],
    *,
    cutout_paths: Sequence[Path | None] | None = None,
    item_ids: Sequence[int] | None = None,
    item_labels: Sequence[str] | None = None,
) -> dict:
    embeddings = extract_clip_embeddings(list(image_paths))
    dominant_colors = extract_dominant_color_records(
        list(image_paths),
        cutout_paths=cutout_paths,
    )
    categories = resolve_categories(category_names)
    structural_validation = validate_outfit_structure(
        category_names,
        categories,
        item_labels=item_labels,
    )
    features = aggregate_outfit_features(
        embeddings,
        dominant_colors,
        categories,
    )
    prediction = predict(features)
    color_analysis = _build_color_analysis(
        dominant_colors,
        features,
        item_ids=item_ids,
        item_labels=item_labels,
    )

    is_structurally_valid = bool(structural_validation["is_valid"])
    if not is_structurally_valid:
        logger.info(
            "Structural hard gate rejected outfit; internal raw LightGBM diagnostic "
            "class=%s raw_prob=%.6f issues=%s",
            prediction["compatibility_class"],
            prediction["score"],
            structural_validation["issues"],
        )
        final_assessment = {
            "status": "invalid_structure",
            "is_compatible": False,
            "label": "Invalid Outfit Structure",
            "summary": " ".join(structural_validation["issues"]),
            "gated_by_structure": True,
        }
        model_note = (
            "Internal raw LightGBM diagnostic only (not a user-facing "
            "compatibility score). Structural validation rejected this outfit."
        )
        effective_class = 0
    elif prediction["compatibility_class"] == 1:
        final_assessment = {
            "status": "compatible",
            "is_compatible": True,
            "label": "Compatible",
            "summary": (
                "Structural validation passed and the compatibility model "
                "predicted class 1."
            ),
            "gated_by_structure": False,
        }
        model_note = (
            "Estimated ML prediction (raw uncalibrated LightGBM probability "
            "for class 1); not a guaranteed stylishness percentage."
        )
        effective_class = 1
    else:
        final_assessment = {
            "status": "not_compatible",
            "is_compatible": False,
            "label": "Not compatible",
            "summary": (
                "Structural validation passed and the compatibility model "
                "predicted class 0."
            ),
            "gated_by_structure": False,
        }
        model_note = (
            "Estimated ML prediction (raw uncalibrated LightGBM probability "
            "for class 1); not a guaranteed stylishness percentage."
        )
        effective_class = 0

    return {
        "compatibility_class": effective_class,
        "score": prediction["score"],
        "final_assessment": final_assessment,
        "structural_validation": structural_validation,
        "color_analysis": color_analysis,
        "model_prediction": {
            "compatibility_class": prediction["compatibility_class"],
            "raw_compatibility_probability": prediction["score"],
            "note": model_note,
        },
    }
