"""Automatic checks. Run them with:  python -m pytest"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import image_tools as pictures
from model_tools import HERE, Engine, PinkSightModel, Result, find_model_file, score_words
from report import make_report, make_scan_report, track_record
import scan_tools as scan

rng = np.random.default_rng(0)
needs_scanner = pytest.mark.skipif(scan.find_scanner_file(HERE) is None, reason="no trained scanner yet")
needs_model = pytest.mark.skipif(find_model_file() is None, reason="no trained model yet")


pictures_folder = Path(pictures.__file__).parent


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


def test_outline_never_covers_a_tiny_spot():
    picture = np.full((1500, 3000), 90, np.uint8)
    box = pictures.box_around(1500, 700, 40, 3000, 1500)
    shown = pictures.draw_box(picture, box, 330)
    left, top, right, bottom = [round(v * 330 / 3000) for v in box]
    assert (shown[top:bottom + 1, left:right + 1] == 90).all()      # the spot itself is untouched
    assert (shown != 90).any()                                      # but an outline is there


def test_screen_settings_change_only_a_copy():
    before = spot()
    original = before.copy()
    assert (pictures.adjust(before) == original).all()                       # nothing moved: nothing changes
    assert pictures.adjust(before, light=30).mean() > original.mean()
    assert pictures.adjust(before, contrast=30).std() > original.std()
    assert (pictures.adjust(before, swap=True) == 255 - original).all()
    assert (before == original).all()                                        # the picture the AI reads is untouched


@pytest.mark.parametrize("centre", [(0, 0), (500, 800), (999, 1599)])
@pytest.mark.parametrize("zoom", [1, 2, 4])
def test_zoom_stays_inside_the_picture(centre, zoom):
    left, top, right, bottom = pictures.zoom_window(centre, zoom, 1000, 1600)
    assert 0 <= left < right <= 1000 and 0 <= top < bottom <= 1600
    assert (right - left, bottom - top) == (1000 // zoom, 1600 // zoom)


@pytest.mark.parametrize("looks, borderline", [([.9, .8, .7, .9], False), ([.1, .1, .0, .1], False), ([.21, .18, .21, .10], True)])
def test_borderline_means_the_looks_disagree(looks, borderline):
    result = Result(float(np.mean(looks)), 0.182, np.zeros((8, 8)), 0.1, looks)
    assert result.borderline == borderline


def test_look_files_are_stored_with_the_app():
    # The font and artwork must not come from the internet, because hospitals may be offline.
    settings = (pictures_folder / ".streamlit" / "config.toml").read_text()
    for name in ("icon.png", "mark.png", "hero.svg", "look.css", "AtkinsonHyperlegibleNext-Regular.ttf", "AtkinsonHyperlegibleNext-Bold.ttf"):
        assert (pictures_folder / "static" / name).exists()
    assert "http" not in settings


# FR4, FR5, FR6 and NFR1: need the trained model
@needs_model
def test_classifies_within_ten_seconds():
    result = PinkSightModel(find_model_file()).check(spot())
    assert 0 <= result.score <= 1 and result.heatmap.ndim == 2 and result.heatmap.max() <= 1
    assert result.label in ("Likely malignant", "Likely benign")
    assert result.flagged == (result.score >= result.threshold)
    assert result.seconds < 10


def test_score_wording_never_contradicts_the_verdict():
    assert score_words(0.82, 0.182) == ("82", "18")
    assert score_words(0.1793, 0.1822) == ("17.9", "18.2")
    for score in np.linspace(0.17, 0.195, 500):
        shown, line = score_words(score, 0.1822)
        assert (float(shown) >= float(line)) == (score >= 0.1822)


@needs_model
def test_accepts_its_own_test_pictures_and_refuses_a_drawing():
    model = PinkSightModel(find_model_file())
    if model.door is None:
        pytest.skip("version 1 model has no doorkeeper")
    drawing = np.full((400, 400), 240, np.uint8)
    for line in range(20, 400, 40):
        drawing[line:line + 4], drawing[:, line:line + 4] = 20, 20
    assert not model.is_mammogram(drawing)
    for sample in model.samples:
        if sample["kind"] == "closeup":
            assert model.is_mammogram(pictures.read_upload(sample["data"]))


def test_newest_model_version_wins(tmp_path):
    for name, version in [("pinksight_model_v2.zip", 2), ("pinksight_model.zip", 1)]:
        with zipfile.ZipFile(tmp_path / name, "w") as bundle:
            bundle.writestr("details.json", json.dumps({"version": version}))
    assert find_model_file(tmp_path).name == "pinksight_model_v2.zip"
    assert find_model_file(tmp_path / "nowhere") is None


@needs_model
def test_report_is_a_pdf():
    model, area = PinkSightModel(find_model_file()), spot()
    result = model.check(area)
    pdf = make_report(result, area, pictures.overlay_heatmap(area, result.heatmap), model.details)
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
    # The longest allowed notes, with letters the font does not have, still fit and do not crash.
    with_notes = make_report(result, area, pictures.overlay_heatmap(area, result.heatmap), model.details,
                             opinion="I disagree", notes="Tazama tena \u2764 " * 40)
    assert len(with_notes) > len(pdf)


@needs_model
def test_track_record_matches_the_test_results():
    details = PinkSightModel(find_model_file()).details
    r = details["test_results"]
    assert f"{r['precision']:.0%}" in track_record(True, details)
    assert "cancers it missed" in track_record(False, details)


# Version 3: scanning whole mammograms
def whole_breast(height=2400, width=1800):
    """A made-up mammogram: a half-oval breast, a film label and a white strip on one side."""
    y, x = np.mgrid[:height, :width]
    breast = (x / (0.7 * width)) ** 2 + ((y - height / 2) / (0.42 * height)) ** 2 < 1
    picture = np.where(breast, 120 + rng.normal(0, 12, (height, width)), 4)
    picture[60:200, width - 420:width - 120] = 250
    picture[:, width - 40:] = 255
    return np.clip(picture, 0, 255).astype(np.uint8), breast


def test_finds_the_breast_and_ignores_the_label_and_white_edge():
    gray, breast = whole_breast()
    ready = scan.prepare_whole(gray)
    assert ready.picture.shape == (scan.HEIGHT, scan.WIDTH)
    share = breast.sum() * ready.scale ** 2 / scan.CELL ** 2
    assert abs(ready.cells.sum() - share) < 0.12 * share


def test_positions_survive_the_round_trip():
    ready = scan.prepare_whole(whole_breast()[0])
    x, y = ready.to_original(*ready.to_prepared(321, 1234))
    assert abs(x - 321) < 1e-6 and abs(y - 1234) < 1e-6


def test_one_lesion_gives_one_spot_in_the_right_place():
    rows, columns = scan.HEIGHT // scan.CELL, scan.WIDTH // scan.CELL
    r, c = np.mgrid[:rows, :columns]
    glow = 0.95 * np.exp(-((r - 12) ** 2 + (c - 10) ** 2) / 14)        # one lesion lights up many cells
    answers = np.dstack([1 - glow, 0.3 * glow, 0.7 * glow])
    spots = scan.find_spots(answers, np.ones((rows, columns), bool), 0.3)
    assert len(spots) == 1
    x, y, suspicion, lean = spots[0]
    assert abs(x - 10.5 * scan.CELL) < scan.CELL and abs(y - 12.5 * scan.CELL) < scan.CELL
    assert suspicion > 0.9 and abs(lean - 0.7) < 0.01


def test_two_lesions_far_apart_give_two_spots():
    answers = np.zeros((36, 28, 3)); answers[..., 0] = 1
    for row, column in [(8, 8), (26, 18)]:
        answers[row, column] = 0.1, 0.8, 0.1
    assert len(scan.find_spots(answers, np.ones((36, 28), bool), 0.5)) == 2


def test_nothing_outside_the_breast_is_marked():
    answers = np.zeros((36, 28, 3)); answers[..., 2] = 1
    assert scan.find_spots(answers, np.zeros((36, 28), bool), 0.5) == []


@needs_model
@needs_scanner
def test_scans_its_own_pictures_and_refuses_a_drawing():
    judge = PinkSightModel(find_model_file(version=2))
    scanner = scan.Scanner(scan.find_scanner_file(HERE), judge, Engine)
    assert scanner.rule is scanner.details["rule"]          # the scanner has the exact judge its lines were set with
    drawing = np.full((1300, 1100), 240, np.uint8)
    for line in range(20, 1100, 60):
        drawing[line:line + 8], drawing[:, line:line + 8] = 20, 20
    assert scanner.scan(drawing) is None
    results = [scanner.scan(pictures.read_upload(s["data"])) for s in scanner.samples]
    assert sum(r is not None for r in results) >= 0.9 * len(results)
    result = next(r for r in results if r is not None)
    assert result.seconds < 10 and len(result.spots) <= scan.MAX_SPOTS
    page = make_scan_report(result, np.zeros((600, 400, 3), np.uint8), "detail", scanner.details)
    assert page.startswith(b"%PDF")


@needs_model
@needs_scanner
def test_marking_a_spot_is_the_main_way_and_the_scan_is_called_experimental():
    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file(str(HERE / "app.py"), default_timeout=120)
    page.query_params["example"] = "us-mammogram-2"
    page.run()
    assert not page.exception
    way = page.radio[0]
    assert way.value == way.options[0] == "Check one spot I choose" and "experimental" in way.options[1]
    way.set_value(way.options[1]).run()
    next(b for b in page.button if b.label == "Scan this mammogram").click().run()
    assert not page.exception
    assert any("Experimental feature" in block.proto.body for block in page.get("html"))
