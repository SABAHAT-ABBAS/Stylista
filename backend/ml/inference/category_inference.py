from typing import Iterable


CATEGORIES = (
    "shoes",
    "bags",
    "jewellery",
    "tops",
    "bottoms",
    "all-body",
    "outerwear",
    "sunglasses",
    "hats",
    "accessories",
    "scarves",
)


# Explicit mappings for the application categories verified against the
# training category schema. Regional or descriptive categories are rejected
# until a reviewed mapping is approved.
EXPLICIT_CATEGORY_NAMES = {
    "tops": "tops",
    "top": "tops",
    "shirt": "tops",
    "shirts": "tops",
    "blouse": "tops",
    "blouses": "tops",
    "t shirt": "tops",
    "t shirts": "tops",
    "tee": "tops",
    "bottoms": "bottoms",
    "bottom": "bottoms",
    "pants": "bottoms",
    "trousers": "bottoms",
    "jeans": "bottoms",
    "slacks": "bottoms",
    "dresses": "all-body",
    "dress": "all-body",
    "kurti": "tops",
    "kameez": "tops",
    "shalwar": "bottoms",
    "dupattas": "scarves",
    "dupatta": "scarves",
    "shalwar kameez": "all-body",
    "traditional wear": "all-body",
    "outerwear": "outerwear",
    "shoes": "shoes",
    "shoe": "shoes",
    "bags": "bags",
    "bag": "bags",
    "accessories": "accessories",
    "accessory": "accessories",
    "all-body": "all-body",
    "all body": "all-body",
    "outer wear": "outerwear",
    # categories added with the V4 garment classifier
    "saree": "all-body",
    "saree blouse": "tops",
    "gown": "all-body",
    "sherwani": "all-body",
    "kurta (men)": "tops",
    "kurta": "tops",
    "khussa": "shoes",
    "waistcoat": "outerwear",
    "petticoat": "bottoms",
    "palazzo": "bottoms",
    "lehenga": "bottoms",
    "suit": "all-body",
    "hijab": "scarves",
    "scarf": "scarves",
    "scarves": "scarves",
    "muffler": "scarves",
    "mufflers": "scarves",
    "shawl": "scarves",
    "hat": "hats",
    "hats": "hats",
    "cap": "hats",
    "caps": "hats",
    "beanie": "hats",
    "sunglasses": "sunglasses",
    "jewellery": "jewellery",
    "jewelry": "jewellery",
}


class CategoryInferenceError(ValueError):
    pass


def resolve_category(category_name: str) -> str:
    normalized = " ".join(str(category_name).strip().lower().replace("-", " ").split())
    direct = EXPLICIT_CATEGORY_NAMES.get(normalized)
    if direct is not None:
        return direct
    raise CategoryInferenceError(
        f"Category {category_name!r} has no verified mapping to the training schema."
    )


def resolve_categories(category_names: Iterable[str]) -> list[str]:
    return [resolve_category(category_name) for category_name in category_names]
