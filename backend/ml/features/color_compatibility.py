import colorsys


def hex_to_hsv(hex_color):
    hex_color = hex_color.lstrip("#")

    if len(hex_color) != 6:
        raise ValueError("HEX colour must contain 6 characters.")

    try:
        r, g, b = [
            int(hex_color[i:i + 2], 16)
            for i in (0, 2, 4)
        ]
    except ValueError:
        raise ValueError("Invalid HEX colour.")

    h, s, v = colorsys.rgb_to_hsv(
        r / 255,
        g / 255,
        b / 255
    )

    return h * 360, s * 100, v * 100


def hue_harmony_score(hue1, hue2):
    difference = abs(hue1 - hue2)
    difference = min(difference, 360 - difference)

    # Analogous colours: approximately 30 degrees
    if difference <= 30:
        return 95

    # Triadic relationships: approximately 120 degrees
    elif 90 <= difference <= 150:
        return 85

    # Complementary colours: approximately 180 degrees
    elif difference >= 150:
        return 95

    # Intermediate colour relationships
    else:
        return 70


def saturation_score(sat1, sat2):
    difference = abs(sat1 - sat2)
    return max(0, 100 - difference)


def brightness_score(val1, val2):
    difference = abs(val1 - val2)

    if difference <= 20:
        return 90

    elif difference <= 50:
        return 100

    else:
        return max(60, 100 - difference * 0.4)
def calculate_color_compatibility(color1, color2):
    h1, s1, v1 = hex_to_hsv(color1)
    h2, s2, v2 = hex_to_hsv(color2)

    # Neutral colours do not have meaningful hue relationships.
    neutral1 = s1 < 15
    neutral2 = s2 < 15

    if neutral1 or neutral2:
        hue_score = 90
    else:
        hue_score = hue_harmony_score(h1, h2)

    sat_score = saturation_score(s1, s2)
    val_score = brightness_score(v1, v2)

    final_score = (
        0.50 * hue_score
        + 0.25 * sat_score
        + 0.25 * val_score
    )

    return {
        "color1": color1.upper(),
        "color2": color2.upper(),
        "hue_score": round(hue_score, 2),
        "saturation_score": round(sat_score, 2),
        "brightness_score": round(val_score, 2),
        "compatibility_score": round(final_score, 2)
    }


if __name__ == "__main__":

    examples = [
        ("#000000", "#FFFFFF"),
        ("#0000FF", "#FFA500"),
        ("#FF0000", "#00FF00"),
        ("#FF0000", "#FF8000"),
        ("#000080", "#ADD8E6"),
        ("#8B4513", "#F5DEB3")
    ]

    for color1, color2 in examples:
        result = calculate_color_compatibility(
            color1, color2
        )

        print("\n------------------------------")
        print("Colour 1:", result["color1"])
        print("Colour 2:", result["color2"])
        print("Hue score:", result["hue_score"])
        print("Saturation score:", result["saturation_score"])
        print("Brightness score:", result["brightness_score"])
        print("Final compatibility:", result["compatibility_score"])
