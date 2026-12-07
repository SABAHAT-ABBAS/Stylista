from typing import Sequence


CORE_CATEGORIES = frozenset({"tops", "bottoms", "all-body", "outerwear"})


def _normalize_name(name: str) -> str:
    return " ".join(
        str(name).strip().lower().replace("-", " ").replace("_", " ").split()
    )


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
    require_complete: bool = False,
    item_styles: Sequence[str | None] | None = None,
    item_formality: Sequence[int] | None = None,
    model_labels: Sequence[str | None] | None = None,
) -> dict:
    if len(category_names) != len(resolved_categories):
        raise ValueError(
            "category_names and resolved_categories must have the same length."
        )
    for metadata in (item_styles, item_formality, model_labels):
        if metadata is not None and len(metadata) != len(category_names):
            raise ValueError(
                "Item metadata sequences must match category_names length."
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

    bag_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "bags"
    ]
    scarf_indices = [
        idx for idx, cat in enumerate(resolved_categories) if cat == "scarves"
    ]

    if len(outerwear_indices) > 1:
        names = _format_labels(outerwear_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple outerwear pieces ({names}). "
            "Choose one jacket or outer layer for an outfit."
        )

    if len(bag_indices) > 1:
        names = _format_labels(bag_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple bags ({names}). "
            "Choose one bag for an outfit."
        )

    if len(scarf_indices) > 1:
        names = _format_labels(scarf_indices, category_names, item_labels)
        issues.append(
            f"This selection includes multiple scarves or dupattas ({names}). "
            "Choose one for an outfit."
        )

    names_of = lambda indices: {_normalize_name(category_names[i]) for i in indices}  # noqa: E731
    body_names = names_of(all_body_indices)
    # Desi / formal ensembles that legitimately combine a full-body piece with
    # another layer: saree + blouse (+ petticoat), gown / sherwani + churidar,
    # suit + shirt.
    top_allowed_with_body = (
        (body_names <= {"saree"} and names_of(top_indices) <= {"saree blouse"})
        or body_names <= {"suit"}
    )
    bottom_allowed_with_body = body_names <= {"gown", "sherwani"} or (
        body_names <= {"saree"} and names_of(bottom_indices) <= {"petticoat"}
    )

    if all_body_indices and top_indices and not top_allowed_with_body:
        body_names = _format_labels(all_body_indices, category_names, item_labels)
        top_names = _format_labels(top_indices, category_names, item_labels)
        issues.append(
            f"{body_names} is a full-body garment and already covers the top; "
            f"remove the extra top piece ({top_names})."
        )

    ethnic_ensemble_names = {
        "lehenga", "saree", "shalwar kameez", "gown", "sherwani",
        "traditional wear",
    }
    has_ethnic_ensemble = bool(
        names_of(all_body_indices) & ethnic_ensemble_names
        or any(_normalize_name(name) in ethnic_ensemble_names for name in category_names)
    )
    if has_ethnic_ensemble and outerwear_indices:
        outerwear_names = _format_labels(outerwear_indices, category_names, item_labels)
        issues.append(
            "A jacket or outer layer cannot be added over this ethnic ensemble "
            f"({outerwear_names}). Choose compatible footwear or a scarf instead."
        )

    if "lehenga" in { _normalize_name(name) for name in category_names } and top_indices:
        for index in top_indices:
            explicit_label = " ".join(filter(None, (
                category_names[index],
                item_labels[index]
                if item_labels is not None and index < len(item_labels)
                else None,
            )))
            normalized_label = _normalize_name(explicit_label)
            model_label = _normalize_name(
                model_labels[index] if model_labels is not None and model_labels[index]
                else ""
            )
            style = _normalize_name(
                item_styles[index] if item_styles is not None and item_styles[index]
                else ""
            )
            has_compatible_cue = any(
                cue in normalized_label
                for cue in ("blouse", "choli", "ethnic", "traditional", "desi", "lehenga")
            ) or any(
                cue in model_label
                for cue in ("choli", "lehenga", "ethnic", "traditional", "desi")
            )
            has_unrelated_shirt_cue = any(
                cue in normalized_label
                for cue in ("shirt", "t shirt", "tshirt", "tee", "button down")
            ) and not any(
                cue in normalized_label for cue in ("blouse", "choli", "lehenga")
            )
            has_formal_styling = (
                item_formality is not None
                and item_formality[index] >= 2
                and style not in {"casual", "everyday"}
            )
            if has_unrelated_shirt_cue or (
                not has_compatible_cue and not has_formal_styling
            ):
                issues.append(
                    "A lehenga requires a compatible blouse, choli, or formal "
                    "ethnic top; unrelated shirts and tops cannot be layered with it."
                )
                break

    if (
        all_body_indices
        and bottom_indices
        and not shalwar_kameez_indices
        and not bottom_allowed_with_body
    ):
        body_names = _format_labels(all_body_indices, category_names, item_labels)
        bottom_names = _format_labels(bottom_indices, category_names, item_labels)
        issues.append(
            f"{body_names} is a full-body garment and already covers the bottom; "
            f"remove the extra bottom piece ({bottom_names})."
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

    has_complete_body = bool(all_body_indices) or (
        bool(top_indices) and bool(bottom_indices)
    )
    if require_complete and core_count > 0 and not has_complete_body:
        issues.append(
            "A complete outfit needs a top and a bottom, or one full-body "
            "garment such as a dress or shalwar kameez."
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
