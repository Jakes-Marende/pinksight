"""Automatic checks. Run them with:  python -m pytest"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import image_tools as pictures
from model_tools import PinkSightModel, find_model_file
from report import make_report

rng = np.random.default_rng(0)
needs_model = pytest.mark.skipif(find_model_file() is None, reason="no trained model yet")


def as_file(pixels, kind="PNG"):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, kind)
    return buffer.getvalue()


def spot(height=300, width=260):
    y, x = np.mgrid[:height, :width]
    blob = 120 * np.exp(-((x - width / 2) ** 2 + (y - height / 2) ** 2) / 2500)
    return np.clip(blob + rng.normal(60, 8, (height, width)), 0, 255).astype(np.uint8)


# FR2: upload
@pytest.mark.parametrize("kind", ["PNG", "JPEG"])
def test_accepts_png_and_jpg(kind):
    assert pictures.read_upload(as_file(spot(), kind)).shape == (300, 260)


def test_accepts_16_bit_png():
    gray = pictures.read_upload(as_file(spot().astype(np.uint16) * 200))
    assert gray.dtype == np.uint8 and gray.max() == 255


@pytest.mark.parametrize("bad, message", [
    (b"this is not a picture", "could not be opened"),
    (as_file(np.zeros((300, 300), np.uint8)), "blank"),
    (as_file(spot(20, 20)), "too small"),
    (as_file(np.dstack([spot(), spot() // 3, spot() // 4])), "colour photo"),
    (as_file(spot(), "GIF"), "JPG or PNG"),
])
def test_rejects_bad_files_politely(bad, message):
    with pytest.raises(pictures.ImageProblem, match=message):
        pictures.read_upload(bad)


# FR3: preparation
def test_prepare_gives_standard_size_and_full_brightness():
    ready = pictures.prepare_image(spot())
    assert ready.shape == (224, 224) and ready.dtype == np.uint8
    assert ready.min() < 15 and ready.max() > 240


def test_prepare_ignores_overall_brightness():
    dark = (spot() * 0.5).astype(np.uint8)
    difference = pictures.prepare_image(dark).astype(int) - pictures.prepare_image(dark + 100).astype(int)
    assert abs(difference).max() <= 1


def test_prepare_removes_specks():
    clean = np.full((224, 224), 100, np.uint8)
    clean[:, 112:] = 150
    speckled = clean.copy()
    speckled[50, 50] = 255
    assert np.array_equal(pictures.prepare_image(clean), pictures.prepare_image(speckled))


@pytest.mark.parametrize("x, y", [(0, 0), (999, 1499), (500, 700), (999, 0)])
def test_box_stays_inside_picture(x, y):
    left, top, right, bottom = pictures.box_around(x, y, 300, 1000, 1500)
    assert 0 <= left < right <= 1000 and 0 <= top < bottom <= 1500
    assert right - left == bottom - top == 300


# FR4, FR5, FR6 and NFR1: need the trained model
@needs_model
def test_classifies_within_ten_seconds():
    result = PinkSightModel(find_model_file()).check(spot())
    assert 0 <= result.score <= 1 and result.heatmap.shape == (7, 7)
    assert result.label in ("Likely malignant", "Likely benign")
    assert result.flagged == (result.score >= result.threshold)
    assert result.seconds < 10


@needs_model
def test_report_is_a_pdf():
    model, area = PinkSightModel(find_model_file()), spot()
    result = model.check(area)
    pdf = make_report(result, area, pictures.overlay_heatmap(area, result.heatmap), model.details)
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
