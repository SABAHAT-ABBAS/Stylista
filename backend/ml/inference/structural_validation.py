from typing import Sequence


CORE_CATEGORIES = frozenset({"tops", "bottoms", "all-body", "outerwear"})


def _normalize_name(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("-", " ").split())


def _format_labels(
    indices: list[int],
    category_names: Sequence[str],
    item_labels: Sequence[str] | None,
) -> str:
    labels: list[str] = []
    for index in indices:
        if item_labels is not None and index < len(item_labels) and item_labels[index]:
            labels.append(item_labels[index])
        else:
            labels.append(category_names[index])
    return ", ".join(labels)


def validate_outfit_structure(
    category_names: Sequence[str],
    resolved_categories: Sequence[str],
    item_labels: Sequence[str] | None = None,
) -> dict:
    if len(category_names) != len(resolved_categories):
        raise ValueError(
            "category_names and resolved_categories must have the same length."
        )

    issues: list[str] = []
    warnings: list[str] = []

    bottom_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "bottoms"
    ]
    all_body_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "all-body"
    ]
    shoe_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "shoes"
    ]
    top_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "tops"
    ]
    outerwear_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "outerwear"
    ]
    shalwar_kameez_indices = [
        idx
        for idx, name in enumerate(category_names)
        if _normalize_name(name) == "shalwar kameez"
    ]

    if len(top_indices) > 1:
        names = _format_labels(top_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple top garments ({names}). "
            "Choose a single top piece for one outfit."
        )

    if len(bottom_indices) > 1:
        names = _format_labels(bottom_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple bottom garments ({names}). "
            "Choose a single bottom piece for one outfit."
        )

    if len(all_body_indices) > 1:
        names = _format_labels(all_body_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple full-body garments ({names}). "
            "Choose one full-body piece for an outfit."
        )

    if len(shoe_indices) > 1:
        names = _format_labels(shoe_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple pairs of shoes ({names}). "
            "Choose one pair of shoes for an outfit."
        )

    if shalwar_kameez_indices and bottom_indices:
        bottom_names = _format_labels(bottom_indices, category_names, item_labels)
        issues.append(
            "Shalwar Kameez already includes a bottom garment; remove the "
            f"extra bottom piece ({bottom_names})."
        )

    core_count = (
        len(top_indices)
        + len(bottom_indices)
        + len(all_body_indices)
        + len(outerwear_indices)
    )
    if core_count == 0:
        issues.append(
            "Select at least one core clothing piece (such as a top, kurti, "
            "kameez, bottom, shalwar, dress, shalwar kameez, or outerwear) "
            "to form an outfit."
        )

    if not issues:
        if (
            len(bottom_indices) == 1
            and not top_indices
            and not all_body_indices
            and not outerwear_indices
        ):
            warnings.append(
                "No top, dress, or outerwear is selected. If one of your items "
                "is a shirt or top, verify its category in your wardrobe."
            )
        elif (
            len(top_indices) >= 1
            and not bottom_indices
            and not all_body_indices
            and not outerwear_indices
        ):
            warnings.append(
                "No bottom garment is selected; this evaluates a partial outfit."
            )

    return {
        "is_valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "resolved_categories": list(resolved_categories),
    }
