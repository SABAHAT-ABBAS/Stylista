from PIL import Image
from sklearn.cluster import KMeans
import numpy as np
import colorsys


MAX_IMAGE_SIZE = (200, 200)
MAX_KMEANS_PIXELS = 5000
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 2
KMEANS_MAX_ITER = 100
FOREGROUND_ALPHA_THRESHOLD = 128
MIN_FOREGROUND_PIXELS = 16
MIN_FOREGROUND_RATIO = 0.01


def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def rgb_to_hsv(rgb):
    r, g, b = [value / 255 for value in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    return {
        "hue": round(h * 360, 2),
        "saturation": round(s * 100, 2),
        "value": round(v * 100, 2)
    }


def get_color_name(hsv):
    hue = hsv["hue"]
    saturation = hsv["saturation"]
    value = hsv["value"]

    if value < 15:
        return "Black"

    if saturation < 12:
        if value > 90:
            return "White"
        if value < 40:
            return "Dark Gray"
        return "Gray"

    if hue < 15 or hue >= 345:
        return "Red"
    elif hue < 35:
        return "Orange"
    elif hue < 65:
        return "Yellow"
    elif hue < 150:
        return "Green"
    elif hue < 200:
        return "Cyan"
    elif hue < 255:
        return "Blue"
    elif hue < 290:
        return "Purple"
    elif hue < 345:
        return "Pink"

    return "Unknown"


def extract_dominant_colors_from_pixels(pixels, number_of_colors=5):
    if number_of_colors <= 0:
        raise ValueError("number_of_colors must be positive")
    pixels = np.asarray(pixels, dtype=np.uint8).reshape(-1, 3)
    if len(pixels) == 0:
        raise ValueError("No pixels available for dominant colour extraction")

    unique_colors, unique_counts = np.unique(
        pixels,
        axis=0,
        return_counts=True,
    )

    if len(unique_colors) < number_of_colors:
        order = np.argsort(-unique_counts, kind="stable")
        colors = unique_colors[order]
        counts = unique_counts[order]
        padding = number_of_colors - len(colors)
        colors = np.vstack((colors, np.repeat(colors[:1], padding, axis=0)))
        counts = np.concatenate((counts, np.zeros(padding, dtype=np.int64)))
    else:
        sample = pixels
        if len(pixels) > MAX_KMEANS_PIXELS:
            rng = np.random.default_rng(KMEANS_RANDOM_STATE)
            sample_indices = rng.choice(
                len(pixels),
                size=MAX_KMEANS_PIXELS,
                replace=False,
            )
            sample = pixels[sample_indices]

        model = KMeans(
            n_clusters=number_of_colors,
            random_state=KMEANS_RANDOM_STATE,
            n_init=KMEANS_N_INIT,
            max_iter=KMEANS_MAX_ITER,
        )
        model.fit(sample)
        labels = model.predict(pixels)
        colors = model.cluster_centers_.astype(int)
        counts = np.bincount(labels, minlength=number_of_colors)
        sorted_indices = np.argsort(-counts, kind="stable")
        colors = colors[sorted_indices]
        counts = counts[sorted_indices]

    results = []

    for rgb_values, count in zip(colors, counts):
        rgb = rgb_values.tolist()
        hsv = rgb_to_hsv(rgb)

        results.append({
            "rgb": rgb,
            "hex": rgb_to_hex(rgb),
            "name": get_color_name(hsv),
            "hsv": hsv,
            "percentage": float(
                count / len(pixels) * 100
            )
        })

    return results


def extract_dominant_colors_from_rgba(
    rgba_image,
    number_of_colors=5,
    alpha_threshold=FOREGROUND_ALPHA_THRESHOLD,
):
    if number_of_colors <= 0:
        raise ValueError("number_of_colors must be positive")
    if "A" not in rgba_image.getbands():
        raise ValueError("Foreground image has no alpha channel.")

    resized = rgba_image.convert("RGBA")
    try:
        resized.thumbnail(MAX_IMAGE_SIZE)
        rgba_array = np.asarray(resized, dtype=np.uint8)
    finally:
        resized.close()

    alpha = rgba_array[:, :, 3]
    total_pixels = int(alpha.size)
    if total_pixels == 0:
        raise ValueError("Foreground image is empty.")

    background_mask = alpha < alpha_threshold
    foreground_mask = alpha >= alpha_threshold
    foreground_count = int(foreground_mask.sum())
    if not background_mask.any():
        raise ValueError(
            "Foreground mask did not separate any background pixels."
        )
    min_required = max(MIN_FOREGROUND_PIXELS, int(total_pixels * MIN_FOREGROUND_RATIO))
    if foreground_count < min_required:
        raise ValueError(
            "Foreground mask contains too few garment pixels to extract colours reliably."
        )

    foreground_pixels = rgba_array[:, :, :3][foreground_mask]
    return extract_dominant_colors_from_pixels(
        foreground_pixels,
        number_of_colors=number_of_colors,
    )


def extract_dominant_colors(image_path, number_of_colors=5):
    if number_of_colors <= 0:
        raise ValueError("number_of_colors must be positive")

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    try:
        image.thumbnail(MAX_IMAGE_SIZE)
        pixels = np.asarray(image, dtype=np.uint8).reshape(-1, 3)
    finally:
        image.close()

    return extract_dominant_colors_from_pixels(
        pixels,
        number_of_colors=number_of_colors,
    )


if __name__ == "__main__":
    print("Stylista Colour Analysis Module")
    print("RGB, HEX, HSV and colour naming enabled.")
