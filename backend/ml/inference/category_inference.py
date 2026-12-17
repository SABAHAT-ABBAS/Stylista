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


# Regional and descriptive names are normalized here so every caller uses the
# same application-category mapping.
CATEGORY_ALIASES = {
    "sari": "saree",
    "saris": "saree",
    "saree sari": "saree",
    "wedding saree": "saree",
    "bridal saree": "saree",
    "wedding sari": "saree",
    "bridal sari": "saree",
    "skirts": "skirt",
    "formal skirt": "skirt",
    "formal skirts": "skirt",
    "party skirt": "skirt",
    "party skirts": "skirt",
    "dress pants": "formal pants",
    "formal trousers": "formal pants",
    "tailored pants": "formal pants",
    "tailored trousers": "formal pants",
    "dressy pants": "formal pants",
    "formal dressy pants": "formal pants",
    "formal shirt": "formal shirt",
    "formal shirts": "formal shirt",
    "formal top": "formal top",
    "formal tops": "formal top",
    "party top": "party top",
    "party tops": "party top",
    "festive top": "festive top",
    "festive tops": "festive top",
    "festive kameez": "kameez",
    "formal kameez": "kameez",
    "formal embroidered kameez": "kameez",
    "embroidered kameez": "kameez",
    "sari blouse": "saree blouse",
    "embroidered shalwar kameez": "shalwar kameez",
    "formal embroidered shalwar kameez": "shalwar kameez",
    "formal shalwar kameez": "shalwar kameez",
    "wedding dupatta": "dupatta",
    "wedding appropriate dupatta": "dupatta",
    "shararas": "sharara",
    "gharara pants": "gharara",
    "ghararas": "gharara",
    "party dress": "dress",
    "party dresses": "dress",
    "wedding lehenga": "lehenga",
    "bridal lehenga": "lehenga",
}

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
    "formal shirt": "tops",
    "formal top": "tops",
    "party top": "tops",
    "festive top": "tops",
    "bottoms": "bottoms",
    "bottom": "bottoms",
    "pants": "bottoms",
    "trousers": "bottoms",
    "jeans": "bottoms",
    "slacks": "bottoms",
    "skirt": "bottoms",
    "formal pants": "bottoms",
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
    "sharara": "bottoms",
    "gharara": "bottoms",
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


def normalize_category_name(category_name: str) -> str:
    normalized = " ".join(
        str(category_name).strip().lower().replace("-", " ").replace("/", " ").split()
    )
    return CATEGORY_ALIASES.get(normalized, normalized)


def resolve_category(category_name: str) -> str:
    normalized = normalize_category_name(category_name)
    direct = EXPLICIT_CATEGORY_NAMES.get(normalized)
    if direct is not None:
        return direct
    raise CategoryInferenceError(
        f"Category {category_name!r} has no verified mapping to the training schema."
    )


def resolve_categories(category_names: Iterable[str]) -> list[str]:
    return [resolve_category(category_name) for category_name in category_names]
