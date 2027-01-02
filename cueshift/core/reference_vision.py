"""RGB measurements for scripted controls and precision reference runs.

These operations use the displayed image. They are separate from the
simulator judge and never provide coordinates to model-driven planners.
"""

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label


def points(picture):
    rgb = np.asarray(Image.open(BytesIO(picture))).astype(int)
    r, g, b = rgb.transpose(2, 0, 1)
    blue = binary_fill_holes((b > 120) & (r < 115) & (g < 175) & (b - r > 90))
    lab, n = label(blue)

    def center(mask):
        y, x = np.where(mask)
        return (round(x.mean()), round(y.mean()))

    out = {}
    for i in range(1, n + 1):
        region = lab == i
        if region.sum() < 80:
            continue
        spot = region & (r > 150) & (g > 140)
        if (spot & (b < 120)).sum() > 30:
            out["yellow"] = center(spot & (b < 120))
        elif (spot & (b > 180)).sum() > 30:
            out["white"] = center(spot & (b > 180))
        else:
            out["gray"] = center(region)
    for name, channel, other in (("red", r, g), ("green", g, r)):
        mask = (channel > 120) & (channel > other * 1.7) & (channel > b * 1.7)
        if mask.sum() > 500:
            out[name] = center(mask)
    return out


def opposite(mark):
    return "white" if mark == "yellow" else "yellow"


def regions(mask):
    labels, count = label(mask)
    result = []
    for i in range(1, count + 1):
        y, x = np.where(labels == i)
        if len(x) >= 60:
            result.append((len(x), (int(np.median(x)), int(np.median(y)))))
    return sorted(result, reverse=True)


def visible(png):
    with Image.open(BytesIO(png)) as image:
        rgb = np.array(image, dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    return {
        "blue": regions((b > 195) & (2 * b > 3 * g) & (2 * b > 3 * r)),
        "red": regions((r > 85) & (2 * r > 3 * g) & (2 * r > 3 * b)),
        "green": regions((g > 85) & (2 * g > 3 * r) & (2 * g > 3 * b)),
        "gray": regions((np.ptp(rgb, axis=2) < 20) & (r > 54) & (r < 188)),
    }


def square(view):
    colors = [
        color
        for color in ("red", "green")
        if any(100 < area < 1250 for area, _ in view[color])
    ]
    assert len(colors) == 1, view
    return colors[0]


def xy(p):
    return f"xy {p[0]} {p[1]}"


def locate(t, color):
    r, g, b = (
        np.asarray(Image.open(BytesIO(t.picture()))).astype(float).transpose(2, 0, 1)
    )
    mask = (
        ((b > 195) & (g < 145) & (r < 95))
        if color == "blue"
        else ((r > 185) & (g > 160) & (b < 100))
    )
    y, x = np.where(mask)
    assert len(x) > 15
    return f"xy {round(x.mean())} {round(y.mean())}"


def masks(task):
    with Image.open(BytesIO(task.picture())) as image:
        r, g, b = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    return {
        "blue": (b > 210) & (g < 150) & (r < 60),
        "orange": (r > 210) & (g >= 60) & (g < 125) & (b < 85),
        "cyan": (r < 70) & (g > 130) & (b > 160),
        "yellow": (r > 210) & (g > 165) & (b < 80),
        "red": (r > 65) & (g < 45) & (b < 45),
    }


def center(mask):
    components, count = label(mask)
    if not count:
        raise AssertionError("Requested color missing from the current camera frame")
    largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
    y, x = np.where(components == largest)
    return int(round(x.mean())), int(round(y.mean()))


def inspect_scene(task):
    """Infer the occupied pad, closing axis and safe lane from the first RGB."""
    visible = masks(task)
    bx, by = center(visible["blue"])
    cx, cy = center(visible["cyan"])
    blue_first = abs(bx - cx) < 38 and abs(by - cy) < 40
    order = ("blue", "orange") if blue_first else ("orange", "blue")
    y, x = np.where(visible["blue"])
    jaw = "slash" if np.cov(x, y)[0, 1] > 0 else "backslash"
    red_rows, _ = np.where(visible["red"])
    if not red_rows.size:
        raise AssertionError("No red post visible")
    safe = "lower" if red_rows.min() < 100 else "upper"
    return order, jaw, safe
