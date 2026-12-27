"""Everything PinkSight does to a picture before the AI sees it.

The training notebook uses the very same prepare_image() function. That matters:
the AI must see new pictures prepared exactly the way its training pictures were.
"""
import io

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 224          # the AI looks at 224 x 224 pixel pictures
MIN_SIDE = 40             # smaller than this and there is nothing to analyse
Image.MAX_IMAGE_PIXELS = 120_000_000   # refuse absurdly large files


class ImageProblem(Exception):
    """Raised with a plain-English message the app can show to the user."""


def prepare_image(gray, size=IMAGE_SIZE):
    """Clean up one grayscale picture: denoise, normalise, resize."""
    # 1. Noise reduction: replace each pixel by the middle value of its neighbours.
    gray = cv2.medianBlur(gray, 3)
    # 2. Normalisation: stretch the brightness so every picture uses the full range.
    low, high = np.percentile(gray, (1, 99))
    gray = (gray.astype(np.float32) - low) / max(float(high - low), 1.0) * 255.0
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    # 3. Resize to the size the AI expects.
    shrinking = min(gray.shape) > size
    method = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(gray, (size, size), interpolation=method)


def read_upload(data):
    """Turn uploaded JPG/PNG bytes into a grayscale picture, or explain the problem."""
    try:
        picture = Image.open(io.BytesIO(data))
        if picture.format not in ("JPEG", "PNG"):
            raise ImageProblem("Please use a JPG or PNG picture.")
        picture = ImageOps.exif_transpose(picture)
        picture.load()
    except ImageProblem:
        raise
    except Exception as error:
        raise ImageProblem("This file could not be opened as a picture. "
                           "Try saving it again as a JPG or PNG.") from error

    if picture.mode.startswith("I") or picture.mode == "F":     # 16-bit medical PNG
        pixels = np.asarray(picture).astype(np.float32)
        spread = max(float(pixels.max() - pixels.min()), 1.0)
        gray = ((pixels - pixels.min()) / spread * 255).astype(np.uint8)
    else:
        # A small copy is enough to notice colour, and much faster on a big mammogram.
        rgb = np.asarray(picture.convert("RGB").reduce(max(1, min(picture.size) // 300))).astype(np.int16)
        colourfulness = (rgb.max(axis=2) - rgb.min(axis=2)).mean()
        if colourfulness > 18:
            raise ImageProblem("This looks like a colour photo. Mammograms are "
                               "black and white, so please check the file.")
        gray = np.asarray(picture.convert("L"))

    if min(gray.shape) < MIN_SIDE:
        raise ImageProblem("This picture is too small to analyse.")
    if cv2.meanStdDev(gray)[1].item() < 2:
        raise ImageProblem("This picture is blank, so there is nothing to analyse.")
    return gray


def box_around(centre_x, centre_y, side, width, height):
    """A square box around a point, kept inside the picture: (left, top, right, bottom)."""
    side = int(min(max(side, MIN_SIDE), width, height))
    left = int(min(max(centre_x - side / 2, 0), width - side))
    top = int(min(max(centre_y - side / 2, 0), height - side))
    return left, top, left + side, top + side


def cut_out(gray, box):
    left, top, right, bottom = box
    return gray[top:bottom, left:right]


def zoom_window(centre, zoom, width, height):
    """The part of the picture to show when zoomed in, kept inside the picture: (left, top, right, bottom)."""
    wide, high = round(width / zoom), round(height / zoom)
    left = int(min(max(centre[0] - wide / 2, 0), width - wide))
    top = int(min(max(centre[1] - high / 2, 0), height - high))
    return left, top, left + wide, top + high


def adjust(gray, light=0, contrast=0, swap=False):
    """Brightness and contrast for the screen only, from -50 to 50. The AI never sees this version."""
    levels = np.arange(256, dtype=np.float32)
    levels = (levels - 128) * 2 ** (contrast / 25) + 128 + 2.56 * light
    levels = np.clip(levels, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, 255 - levels if swap else levels)


def draw_box(gray, box, display_width):
    """A small copy of the mammogram with the chosen area outlined."""
    scale = display_width / gray.shape[1]
    small = cv2.resize(gray, (display_width, round(gray.shape[0] * scale)),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    if box is not None:
        left, top, right, bottom = [round(v * scale) for v in box]
        # Draw just outside the chosen area, so the outline never covers a tiny spot.
        pen = max(2, display_width // 180)
        gap = max(3, pen, (display_width // 18 - (right - left)) // 2)
        cv2.rectangle(rgb, (left - gap, top - gap), (right + gap, bottom + gap), (246, 184, 203), pen)
    return rgb


def overlay_heatmap(gray, heatmap):
    """Paint the areas that pushed the AI towards 'malignant' in amber."""
    height, width = gray.shape
    heat = cv2.resize(heatmap.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)[..., None] * 0.6
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    amber = np.array([242, 167, 59], dtype=np.float32)
    return (base * (1 - heat) + amber * heat).astype(np.uint8)
