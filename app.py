"""PinkSight: the web app. Start it with:  streamlit run app.py"""
import base64
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

import image_tools as pictures
from model_tools import HERE, Engine, PinkSightModel, find_model_file, score_words
from report import NOTICE, make_report, make_scan_report, track_record
from scan_tools import Scanner, find_scanner_file

FILM_WIDTH = 900           # pixels in the big mammogram picture. The page shrinks it to fit the screen.
MARK_SPOT, SCAN_ALL = "Check one spot I choose", "Scan the whole breast (experimental)"
# How this scanner did on a third exam, made after it was trained: Chinese hospital mammograms (CMMD), 30 December 2026.
# Side views only. "missed" means that it marked nothing at all on a mammogram with a cancer.
EXAM_CHINA = {"cancers": 222, "missed": 0.212, "healthy": 203, "healthy_clear": 0.655}
AMBER, BLUE, WHITE = "#F2A73B", "#6FD0DA", (247, 238, 242)      # amber: likely malignant, blue: likely benign

st.set_page_config(page_title="PinkSight", page_icon=str(HERE / "static" / "icon.png"), layout="wide")
hero_art = base64.b64encode((HERE / "static" / "hero.svg").read_bytes()).decode()
look = (HERE / "static" / "look.css").read_text().replace("HERO_ART", hero_art)
st.html(f"<style>{look}</style>")


@st.cache_resource(show_spinner="Loading the AI...")
def load_model(path, modified):          # 'modified' makes the app notice a new model file
    return PinkSightModel(path)


@st.cache_data(show_spinner=False)
def scanner_judge(path, modified):
    with zipfile.ZipFile(path) as bundle:
        return json.loads(bundle.read("scan_details.json"))["judge_version"]


@st.cache_resource(show_spinner="Loading the scanner...")
def load_scanner(path, modified, _judge, judge_version):
    return Scanner(path, _judge, Engine)


def show_setup_help():
    st.info("**The app works, but it has no trained AI yet.**")
    st.markdown("""
1. Run the training notebook, `PinkSight_Training_v2.ipynb`, in Google Colab.
2. It downloads a file called `pinksight_model_v2.zip`.
3. Put that file next to `app.py`. Do not unzip it.
4. Refresh this page.
""")


def test_pictures(model, scanner):
    """Every built-in picture with a readable name: US ones from the model, UK ones from the scanner."""
    found, counts = {}, {}
    everything = [(s, "US") for s in model.samples] + [(s, "UK") for s in (scanner.samples if scanner else [])]
    everything.sort(key=lambda item: item[0]["kind"] != "whole")
    for sample, place in everything:
        name = "Mammogram" if sample["kind"] == "whole" else "Close-up"
        name = f"{place} {name.lower()}" if scanner else name
        counts[name] = counts.get(name, 0) + 1
        found[f"{name} {counts[name]}"] = sample
    return found


@st.cache_data(show_spinner=False)
def thumbnail(data, whole):
    """A small copy of a test picture. They all get the same shape, so the gallery lines up."""
    picture = Image.open(io.BytesIO(data)).convert("L")
    wide, high = 264, 330
    scale = (min if whole else max)(wide / picture.width, high / picture.height)
    picture = picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.LANCZOS)
    card = Image.new("L", (wide, high))
    card.paste(picture, ((wide - picture.width) // 2, (high - picture.height) // 2))
    return np.asarray(card)


def use_picture(data, sample=None, name="Your picture", example=None):
    st.session_state.picture = {"data": data, "sample": sample, "name": name}
    # A test picture goes into the web address, so a refresh keeps it. An uploaded picture never does.
    if example:
        st.query_params["example"] = example
    else:
        st.query_params.pop("example", None)


def drop_picture():
    st.session_state.pop("picture", None)
    st.query_params.pop("example", None)
    st.session_state.upload_number = st.session_state.get("upload_number", 0) + 1       # empties the upload box


def take_upload():
    upload = st.session_state[f"upload-{st.session_state.get('upload_number', 0)}"]
    if upload:
        use_picture(upload.getvalue(), name=upload.name)


def address_name(name):
    return name.lower().replace(" ", "-")


def show_steps(now, scanner):
    """The three steps, with the current one filled in."""
    names = ["Choose", "Check" if scanner else "Mark", "Read"]
    st.html('<ol class="ps-steps">' + "".join(
        f'<li{" class=now aria-current=step" if k == now else ""}>{name}</li>' for k, name in enumerate(names, 1)) + "</ol>")


def choose_picture(model, scanner):
    show_steps(1, scanner)
    if scanner:
        st.html('<div class="ps-note">With a whole mammogram, you can mark one spot yourself, or let PinkSight look for spots '
                '(experimental).</div>')
    mine, tests = st.columns([5, 7], gap="large")
    with mine:
        st.subheader("Your own picture", anchor=False)
        st.file_uploader("A mammogram as a JPG or PNG", type=["jpg", "jpeg", "png"], on_change=take_upload,
                         key=f"upload-{st.session_state.get('upload_number', 0)}")
        st.html('<div class="ps-note">Use pictures without names or patient numbers on them. '
                'Nothing you upload is saved, so refreshing the page starts you again.</div>')
    with tests:
        st.subheader("Or try a test picture", anchor=False)
        choices = test_pictures(model, scanner)
        if not choices:
            st.warning("This model file has no test pictures in it.")
        with st.container(key="gallery"):
            for number, (name, sample) in enumerate(choices.items()):
                with st.container(key=f"thumb-{number}", gap="small"):
                    st.image(thumbnail(sample["data"], sample["kind"] == "whole"), width="stretch", alt=f"Test picture: {name}")
                    st.button(name, key=f"use-{number}", on_click=use_picture, width="stretch",
                              args=(sample["data"], sample, name, address_name(name)))
        st.html('<div class="ps-note">From patients the AI never saw while it was learning. '
                'Their real answers are known, so you can see when PinkSight is wrong.</div>')


def shows_whole_breast(gray, sample, picture_id):
    if sample:
        return sample["kind"] == "whole"
    return st.radio("What does the picture show?", ["The whole breast", "Only a close-up of the spot"],
                    index=0 if min(gray.shape) > 900 else 1, horizontal=True,
                    key=f"kind-{picture_id}") == "The whole breast"


def brightness_settings(picture_id):
    """Brightness and contrast for the screen. The AI always reads the original picture."""
    with st.expander("Brightness and contrast"):
        light = st.slider("Brightness", -50, 50, 0, key=f"light-{picture_id}")
        contrast = st.slider("Contrast", -50, 50, 0, key=f"contrast-{picture_id}")
        swap = st.toggle("Swap black and white", key=f"swap-{picture_id}")
        st.caption("This changes only what you see. PinkSight always reads the original picture.")
    return light, contrast, swap


def move_box(picture_id, start, across, down):
    st.session_state[f"centre-{picture_id}"] = (start[0] + across, start[1] + down)


def choose_area(gray, whole, sample, picture_id, film, panel, controls):
    """Let the user point at the spot to check. Returns a box, or None if not chosen yet."""
    height, width = gray.shape
    if not whole:
        with panel:
            st.markdown("The whole close-up will be checked.")
            tone = brightness_settings(picture_id)
        film.image(pictures.adjust(gray, *tone), width="stretch", alt="The close-up you chose")
        return 0, 0, width, height
    zoom = film.segmented_control("Zoom", [1, 2, 4], default=1, format_func=lambda z: f"Zoom {z}x" if z > 1 else "Whole picture",
                                  required=True, key=f"zoom-{picture_id}", label_visibility="collapsed")

    centre_key, start_size = f"centre-{picture_id}", 8
    if sample and "box" in sample:
        left, top, right, bottom = sample["box"]
        st.session_state.setdefault(centre_key, ((left + right) / 2, (top + bottom) / 2))
        start_size = min(max(round(max(right - left, bottom - top) / width * 100), 1), 60)
    centre = st.session_state.get(centre_key)
    size = controls.slider("Box size", 1, 60, start_size, format="%d%%", key=f"size-{picture_id}")
    box = pictures.box_around(*centre, size / 100 * width, width, height) if centre else None
    if box:                                   # near an edge, the box is pushed back inside the picture
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    with panel:
        st.markdown("**Tap the spot on the mammogram.** Then change the box size until it fits snugly around it.")
        st.caption(("The box starts on the spot marked by the dataset's experts. " if sample and "box" in sample else "")
                   + "Only mark a spot that looks suspicious. On ordinary tissue, PinkSight usually says \"likely malignant\".")
        with st.expander("Move the box in small steps"):
            start = centre or (width / 2, height / 2)
            with st.container(horizontal=True, gap="small"):
                for name, across, down in (("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)):
                    st.button(name, key=f"move-{name}", on_click=move_box,
                              args=(picture_id, start, across * width / 100, down * width / 100))
            st.caption(f"The box is {start[0] / width:.0%} from the left and {start[1] / height:.0%} from the top."
                       if centre else "The first step puts a box in the middle of the picture.")
        tone = brightness_settings(picture_id)
    view = pictures.zoom_window(centre or (width / 2, height / 2), zoom, width, height)
    seen = pictures.cut_out(pictures.adjust(gray, *tone), view)
    inside = tuple(v - view[k % 2] for k, v in enumerate(box)) if box else None
    tap_key = f"tap-{picture_id}"

    def on_tap():
        tap = st.session_state[tap_key]
        st.session_state[centre_key] = (view[0] + tap["x"] / tap["width"] * (view[2] - view[0]),
                                        view[1] + tap["y"] / tap["height"] * (view[3] - view[1]))

    with film:
        if not centre:
            st.html('<div class="ps-hint">Tap the spot you want checked</div>')
        streamlit_image_coordinates(Image.fromarray(pictures.draw_box(seen, inside, FILM_WIDTH)), key=tap_key, on_click=on_tap,
                                    use_column_width="always", image_format="JPEG", jpeg_quality=88, cursor="crosshair")
    return box


def on_marked_spot(box, sample):
    """Is the chosen box still roughly on the lesion the experts marked?"""
    if "box" not in sample:
        return True
    left, top, right, bottom = sample["box"]
    wide = min(box[2], right) - max(box[0], left)
    high = min(box[3], bottom) - max(box[1], top)
    return wide > 0 and high > 0 and wide * high > 0.5 * (right - left) * (bottom - top)


def truth_box(words):
    st.html(f'<div class="ps-truth">{words}</div>')


def go_to_answer():
    """After a new answer, bring it into view and let screen readers read it out."""
    if st.session_state.pop("new_answer", False):
        st.html("""<script>
setTimeout(() => {
  const answer = document.querySelector(".ps-verdict");
  if (!answer) return;
  answer.focus({preventScroll: true});
  const place = answer.getBoundingClientRect();
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (place.top < 0 || place.bottom > innerHeight * 0.6) answer.scrollIntoView({behavior: calm ? "auto" : "smooth"});
}, 200);
</script>""", unsafe_allow_javascript=True)


def finish(make, file_name, picture_id):
    """The reader's own opinion, the notice, and the last two buttons."""
    agree_key, notes_key = f"agree-{picture_id}", f"notes-{picture_id}"
    st.segmented_control("Do you agree with PinkSight?", ["I agree", "I disagree", "Not sure"], key=agree_key)
    st.text_area("Your notes", key=notes_key, max_chars=600, height=90,
                 placeholder="For example: compare with last year's mammogram")
    st.html('<div class="ps-note">Your opinion and notes go only into the PDF you download. Leave out names and patient numbers.</div>')

    # The report is made when the button is pressed. This box is shared with it, so the last words typed are always in.
    said = st.session_state.setdefault("said", {})
    said[picture_id] = (st.session_state.get(agree_key), st.session_state.get(notes_key) or "")

    def make_now():
        time.sleep(0.5)               # someone may press the button straight after typing, so let the words arrive first
        return make(*said[picture_id])

    with st.container(horizontal=True):
        st.download_button("Download report (PDF)", make_now, file_name,
                           "application/pdf", type="primary", on_click="ignore")
        st.button("Analyse another picture", on_click=drop_picture, key="another-below")
    st.html(f'<div class="ps-note">{NOTICE}</div>')


def show_result(model, box, area, result, sample, picture_id):
    colour = AMBER if result.flagged else BLUE
    score, line = score_words(result.score, result.threshold)
    side = "right:0" if float(line) > 70 else f"left:{line}%"
    unsure = f'<div class="ps-unsure">{result.doubt}</div>' if result.borderline else ""
    st.html(f"""
<h2 class="ps-verdict" tabindex="-1" style="color:{colour}">{result.label}{", but borderline" if result.borderline else ""}</h2>
<div class="ps-odds">{track_record(result.flagged, model.details)}</div>
{unsure}
<div class="ps-score">Malignancy score: <b>{score} out of 100</b></div>
<div class="ps-track" role="img" aria-label="Score {score} out of 100, flagged from {line}">
  <div class="ps-fill" style="width:{score}%;background:{colour}"></div>
  <div class="ps-line" style="left:{line}%"></div>
</div>
<div class="ps-ends"><span style="{side}">Flagged from {line}</span></div>
<div class="ps-note">This is the AI's own score. It is not the chance that the person has cancer.</div>
""")
    go_to_answer()
    heat_picture = pictures.overlay_heatmap(area, result.heatmap)
    with st.container(key="looks"):
        st.image(area, caption="The area it checked", width="stretch", alt="The area PinkSight checked")
        st.image(heat_picture, caption="Amber: what raised the score", width="stretch",
                 alt="The same area, with amber over the parts that raised the score most")
    if sample and not on_marked_spot(box, sample):
        truth_box("You moved the box off the spot the experts marked, so there is no confirmed answer for this area.")
    elif sample:
        matches = (sample["truth"] == "malignant") == result.flagged
        truth_box(f"<b>The confirmed answer is {sample['truth']}.</b> "
                  + ("PinkSight got this one right." if matches else "PinkSight got this one wrong."))
    finish(lambda opinion, notes: make_report(result, area, heat_picture, model.details, opinion=opinion, notes=notes),
           "PinkSight_report.pdf", picture_id)
    st.caption(f"Checked in {result.seconds:.1f} seconds.")


def rgb(colour):
    return tuple(int(colour[k:k + 2], 16) for k in (1, 3, 5))


def mark_spots(gray, spots, expert_box=None, width=FILM_WIDTH):
    """The mammogram with numbered spots. White: where the experts marked a lesion."""
    scale = width / gray.shape[1]
    small = cv2.resize(gray, (width, round(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    picture = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    pen, tag = max(2, round(width / 180)), round(width / 17)
    if expert_box:
        left, top, right, bottom = [v * scale for v in expert_box]
        centre = (round((left + right) / 2), round((top + bottom) / 2))
        cv2.circle(picture, centre, round(max(right - left, bottom - top) / 2) + 3 * pen, WHITE, max(1, pen // 2), cv2.LINE_AA)
    for number, spot in enumerate(spots, 1):
        colour = rgb(AMBER if spot.flagged else BLUE)
        left, top, right, bottom = [round(v * scale) for v in spot.box]
        cv2.rectangle(picture, (left, top), (right, bottom), colour, pen)
        x, y = min(left, width - tag), max(top - tag, 0)
        cv2.rectangle(picture, (x, y), (x + tag, y + tag), colour, -1)
        cv2.putText(picture, str(number), (x + round(tag * .24), y + round(tag * .77)), cv2.FONT_HERSHEY_SIMPLEX, tag / 34,
                    (30, 20, 26), pen, cv2.LINE_AA)
    return picture


def compare_with_experts(result, sample):
    truth = sample["truth"]
    if truth == "healthy":
        return "<b>The confirmed answer is healthy.</b> " + ("PinkSight agrees." if not result.spots
                                                    else "PinkSight raised a false alarm.")
    if "box" not in sample:
        return f"<b>The confirmed answer is {truth}.</b> The experts did not record where."
    # The same rule as in the exams: the middle of the mark is on the lesion, or at most 40 scanner pixels outside it.
    # A mark is 144 scanner pixels wide.
    left, top, right, bottom = sample["box"]
    on = []
    for spot in result.spots:
        spare = (spot.box[2] - spot.box[0]) * 40 / 144
        x, y = (spot.box[0] + spot.box[2]) / 2, (spot.box[1] + spot.box[3]) / 2
        if left - spare <= x <= right + spare and top - spare <= y <= bottom + spare:
            on.append(spot)
    start = f"<b>The confirmed answer is {truth}</b> (the white circle). "
    if not on:
        return start + "PinkSight missed this spot."
    said = "malignant" if any(s.flagged for s in on) else "benign"
    return start + f"PinkSight found it and called it {said}" + (", which is right." if said == truth else ", which is wrong.")


def show_scan(gray, result, scanner, sample, picture_id):
    bad = sum(spot.flagged for spot in result.spots)
    if not result.spots:
        detail = "This does not prove that the breast is healthy. PinkSight misses some lesions."
    elif len(result.spots) == 1:
        detail = f"It looks more like a {'malignant' if bad else 'benign'} one."
    elif bad in (0, len(result.spots)):
        detail = f"All of them look more {'malignant' if bad else 'benign'}."
    else:
        detail = f"{bad} look{'s' if bad == 1 else ''} more malignant, {len(result.spots) - bad} more benign."
    grids = [scanner.details[exam]["grid"] for exam in ("exam_us", "exam_uk")]      # rows: healthy, benign, malignant
    if result.spots:
        healthy = [sum(g[0]) for g in grids]
        wrong = sum(n - g[0][0] for n, g in zip(healthy, grids)) / max(sum(healthy), 1)
        odds = f"In testing, it also marked spots on <b>{wrong:.0%}</b> of healthy mammograms."
    else:
        wrong = sum(g[2][0] for g in grids) / max(sum(sum(g[2]) for g in grids), 1)
        odds = f"In testing, it also said this about <b>{wrong:.0%}</b> of the mammograms that did have cancer."
        odds += (f" On a newer test with Chinese mammograms, it was <b>{EXAM_CHINA['missed']:.0%}</b>. "
                 "So never read this as an all-clear.")
    odds = f'<div class="ps-odds">{odds}</div><div class="ps-unsure">Experimental feature. Check every part of the mammogram yourself.</div>'
    st.html(f'<h2 class="ps-verdict" tabindex="-1" style="color:{AMBER if bad else BLUE}">{result.headline}</h2>'
            f'<div class="ps-score">{detail}</div>{odds}')
    go_to_answer()
    for number, spot in enumerate(result.spots, 1):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.image(pictures.cut_out(gray, spot.box), width=92, alt=f"Close-up of spot {number}")
            score, line = score_words(spot.score, scanner.rule["line"])
            st.markdown(f"**Spot {number}: {spot.label}**  \nMalignancy score {score} out of 100. Flagged from {line}.",
                        width="stretch")
    if result.spots:
        st.caption("On the mammogram, amber means likely malignant and blue means likely benign.")
    if sample:
        truth_box(compare_with_experts(result, sample))
    finish(lambda opinion, notes: make_scan_report(result, mark_spots(gray, result.spots), detail, scanner.details,
                                                   opinion=opinion, notes=notes), "PinkSight_scan.pdf", picture_id)
    st.caption(f"Scanned in {result.seconds:.1f} seconds.")


NOT_A_MAMMOGRAM = "**This does not look like {what}, so PinkSight will not score it.**\n\nCheck that you picked the right file. "


def scan_whole(scanner, gray, sample, picture_id, film, panel):
    shown = st.session_state.get("scanned")
    result = shown[1] if shown and shown[0] == picture_id else None
    refused = bool(shown) and shown[0] == picture_id and result is None
    with panel:
        tone = brightness_settings(picture_id)
    film.image(mark_spots(pictures.adjust(gray, *tone), result.spots if result else [], sample.get("box") if sample and result else None),
                 width="stretch", alt=f"The mammogram, with {len(result.spots)} marked spots" if result else "The mammogram you chose")
    with panel:
        if result:
            show_scan(gray, result, scanner, sample, picture_id)
        elif refused:
            st.error(NOT_A_MAMMOGRAM.format(what="a whole mammogram")
                     + "If it is a close-up of one spot, choose \"Only a close-up of the spot\".")
        elif st.button("Scan this mammogram", type="primary", width="stretch",
                       help="Experimental. It misses some cancers and marks some healthy tissue."):
            with st.spinner("Scanning the whole breast..."):
                st.session_state.scanned = (picture_id, scanner.scan(gray))
                st.session_state.new_answer = True
            st.rerun()


def is_mammogram(model, scanner, gray, area, box, whole):
    """For a whole mammogram, check the whole picture. For a close-up, check the close-up."""
    fine = scanner.is_mammogram(gray) if whole and scanner else model.is_mammogram(area)
    if not fine and whole:      # a very small box can hold too little detail to recognise, so look a little wider
        left, top, right, bottom = box
        wider = pictures.box_around((left + right) / 2, (top + bottom) / 2, max(3 * (right - left), 400),
                                    gray.shape[1], gray.shape[0])
        fine = model.is_mammogram(pictures.cut_out(gray, wider))
    return fine


def check_tab(model, scanner):
    picture = st.session_state.get("picture")
    if picture is None:                       # after a refresh, a test picture is still in the web address
        for name, sample in test_pictures(model, scanner).items():
            if address_name(name) == st.query_params.get("example"):
                picture = st.session_state.picture = {"data": sample["data"], "sample": sample, "name": name}
    if picture is None:
        choose_picture(model, scanner)
        return
    data, sample = picture["data"], picture["sample"]
    steps = st.container()
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.markdown(f"**{picture['name']}**", width="content")
        st.button("Choose another picture", on_click=drop_picture, key="another-above")
    try:
        if "gray" not in picture:             # open the file once, and keep the pixels only for this visit
            picture["gray"], picture["id"] = pictures.read_upload(data), hashlib.sha1(data).hexdigest()[:12]
    except pictures.ImageProblem as problem:
        st.error(str(problem))
        return
    gray, picture_id = picture["gray"], picture["id"]
    film_side, panel = st.columns([5, 7], gap="large")
    film = film_side.container(key="film")
    with panel:
        whole = shows_whole_breast(gray, sample, picture_id)
        if whole and scanner:
            way = st.radio("How should PinkSight check it?", [MARK_SPOT, SCAN_ALL], horizontal=True,
                           key=f"way-{picture_id}")
            if way == SCAN_ALL:
                scan_whole(scanner, gray, sample, picture_id, film, panel)
                with steps:
                    show_steps(3 if (st.session_state.get("scanned") or [None])[0] == picture_id else 2, scanner)
                return
    guide, controls_place, answer = panel.container(), panel.empty(), panel.container()
    checked = st.session_state.get("checked")
    size = st.session_state.get(f"size-{picture_id}")
    spot_now = (picture_id, st.session_state.get(f"centre-{picture_id}"), size)
    done = bool(checked) and checked[0] == spot_now
    # On a phone, the look sheet keeps "controls-open" at the bottom of the screen, so the box and its size are seen together.
    controls = controls_place.container(key="controls-done" if done else "controls-open")
    box = choose_area(gray, whole, sample, picture_id, film, guide, controls)
    with steps:
        show_steps(3 if done and checked[2] else 2, None)
    if box is None:
        controls.button("Analyse this area", type="primary", width="stretch", disabled=True, help="Tap the spot first")
        return
    area = pictures.cut_out(gray, box)
    if area.std() < 2:
        answer.error("That box is over an empty part of the picture. Tap on the breast itself.")
        return
    slot = controls.empty()
    if not done and slot.button("Analyse this area", type="primary", width="stretch"):
        bar = slot.progress(5, "Checking that this is a mammogram")
        result = None
        if is_mammogram(model, scanner, gray, area, box, whole):
            result = model.check(area, lambda step, of: bar.progress(20 + 80 * step // of, f"Reading the area, look {min(step + 1, of)} of {of}"))
        spot_now = (picture_id, st.session_state.get(f"centre-{picture_id}"), st.session_state.get(f"size-{picture_id}"))
        st.session_state.checked, st.session_state.new_answer = (spot_now, box, result), True
        st.rerun()
    with answer:
        if done and checked[2] is None:
            st.error(NOT_A_MAMMOGRAM.format(what="part of a mammogram")
                     + "If it shows a whole breast, choose \"The whole breast\". Keep the box inside the breast.")
        elif done:
            show_result(model, box, area, checked[2], sample, picture_id)


def percent(value):
    return "not tested" if value is None else f"{value:.0%}"


def scan_exam(title, note, exam):
    st.markdown(f"#### {title}")
    st.caption(note)
    one, two = st.columns(2)
    one.metric("Malignant lesions found", percent(exam["malignant_found"]), border=True)
    two.metric("Healthy mammograms left clear", percent(exam["healthy_clear"]), border=True)
    rows = "\n".join(f"| **Really {name}** ({sum(row)}) | {row[0]} | {row[1]} | {row[2]} |"
                     for name, row in zip(["healthy", "benign", "malignant"], exam["grid"]) if sum(row))
    st.markdown(f"| | Said no spot | Said benign | Said malignant |\n|---|---|---|---|\n{rows}")


def hundred(good, colour, words):
    """One hundred dots. Filled: PinkSight was right. Hollow: it was wrong."""
    dots = "".join(f'<i{" class=on" if k < good else ""}></i>' for k in range(100))
    st.html(f'<div class="ps-big">{words}</div>'
            f'<div class="ps-hundred" style="--dot:{colour}" role="img" aria-label="{good} of 100 dots are filled">{dots}</div>')


def scan_reliability(d):
    st.subheader("Scanning the whole breast (experimental)", anchor=False)
    st.markdown("This feature is newer and less certain. It misses some cancers and marks some healthy tissue, so use it only as an extra look.")
    scan_exam("Exam 1: US", f"{d['exam_us']['mammograms']} scanned films from women PinkSight had never seen.", d["exam_us"])
    scan_exam("Exam 2: UK", f"{d['exam_uk']['mammograms']} scanned films from another country and other machines.", d["exam_uk"])
    c = EXAM_CHINA
    st.markdown("#### Exam 3: China")
    st.caption(f"{c['cancers']} mammograms with a cancer and {c['healthy']} healthy ones, side views only. "
               "They come from modern digital machines, which this scanner never learned from.")
    one, two = st.columns(2)
    one.metric("Mammograms with a cancer where it marked nothing", percent(c["missed"]), border=True)
    two.metric("Healthy mammograms left clear", percent(c["healthy_clear"]), border=True)
    st.caption("The US and UK pictures were also used to test other versions of the scanner, so those results may look a little too good.")


def reliability_tab(model, scanner):
    if scanner:
        st.subheader("Checking one marked spot", anchor=False)
    r = model.details["test_results"]
    cancers = r["true_positives"] + r["false_negatives"]
    benign = r["true_negatives"] + r["false_positives"]
    caught, cleared = round(100 * r["recall"]), round(100 * r["specificity"])
    st.markdown(f"PinkSight was tested on {r['images']} pictures from {r['patients']} patients it had never seen before. "
                "A filled dot means it was right. A hollow dot means it was wrong.")
    left, right = st.columns(2, gap="large")
    with left:
        hundred(caught, AMBER, f"Out of 100 malignant spots, it catches {caught} and misses {100 - caught}.")
    with right:
        hundred(cleared, BLUE, f"Out of 100 benign spots, it clears {cleared} and raises {100 - cleared} false alarms.")
    st.markdown("**What this means for you.** \"Likely malignant\" is a reason to look again, not a diagnosis: "
                f"it is right {r['precision']:.0%} of the time. \"Likely benign\" is not an all-clear, because some cancers are missed.")
    auc = f"{r['auc']:.2f}" + (f" (likely between {r['auc_low']:.2f} and {r['auc_high']:.2f})" if "auc_low" in r else "")
    st.subheader("The exact numbers", anchor=False)
    left, right = st.columns(2, gap="large")
    left.markdown(f"""
| Measure | Result |
|---|---|
| Recall: malignant spots caught | {r['recall']:.1%} |
| Specificity: benign spots cleared | {r['specificity']:.1%} |
| Precision: right when it says malignant | {r['precision']:.1%} |
| Accuracy: right overall | {r['accuracy']:.1%} |
| AUC: overall skill, where 0.5 is guessing | {auc} |
""")
    right.markdown(f"""
| | Said benign | Said malignant |
|---|---|---|
| **Really benign** ({benign}) | {r['true_negatives']} | {r['false_positives']} false alarms |
| **Really malignant** ({cancers}) | {r['false_negatives']} missed | {r['true_positives']} |
""")
    right.caption(f"Always answering \"benign\" would be right {r['always_benign_accuracy']:.0%} of the time and miss every cancer. "
                  "That is why recall matters more than accuracy.")
    if scanner:
        scan_reliability(scanner.details)


@st.cache_data(show_spinner=False)
def one_example(_model, version):
    """A real test picture at each step, from the mammogram to the AI's answer."""
    choices = [s for s in _model.samples if s["kind"] == "whole" and "box" in s]
    choices.sort(key=lambda s: s["truth"] != "malignant")        # a cancer shows the steps best, so try those first
    best = None
    for sample in choices:
        gray = pictures.read_upload(sample["data"])
        left, top, right, bottom = sample["box"]
        box = pictures.box_around((left + right) / 2, (top + bottom) / 2, 1.2 * max(right - left, bottom - top), gray.shape[1], gray.shape[0])
        area = pictures.cut_out(gray, box)
        result = _model.check(area)
        if (sample["truth"] == "malignant") == result.flagged:
            best = gray, box, area, result
            break
    if best is None:
        return None
    gray, box, area, result = best
    clean = pictures.prepare_image(area, 480)
    # Show a square part of the mammogram around the spot, so all four pictures have the same shape.
    side = min(gray.shape)
    around = pictures.box_around((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side, gray.shape[1], gray.shape[0])
    inside = (box[0] - around[0], box[1] - around[1], box[2] - around[0], box[3] - around[1])
    score, line = score_words(result.score, result.threshold)
    return [(pictures.draw_box(pictures.cut_out(gray, around), inside, 480), "You mark the spot", "Tap it on the mammogram and fit the box around it."),
            (cv2.resize(area, (480, 480), interpolation=cv2.INTER_LINEAR), "PinkSight cuts it out", "Only this area is looked at, not the rest of the breast."),
            (clean, "It cleans the picture", "It removes specks and evens out the brightness."),
            (pictures.overlay_heatmap(clean, result.heatmap), "It scores the spot",
             f"This one scored {score} out of 100. It flags anything from {line}. Amber shows what raised the score.")]


def about_scanner(scanner):
    d = scanner.details
    st.subheader("The experimental scan", anchor=False)
    st.markdown(f"""
**What it does.** PinkSight looks across a whole mammogram and marks the places that do not look like normal
tissue. For each one it says whether it looks more benign or more malignant.

**What it does not do.** It does not replace a radiologist. "No suspicious spot found" does not mean the
breast is healthy, because the scan misses some lesions.

**How it works**

1. It finds the breast, removes film labels and evens out the brightness.
2. A **scanner** AI slides over the breast in small windows and compares each one with normal, benign and
   malignant tissue.
3. The places that look least normal are marked, up to four in one mammogram.
4. A second AI, the **judge**, takes a closer look at each mark.

**What it learned from.** {d['training_mammograms']} mammograms with {d['training_lesions']} lesions from CBIS-DDSM,
a public research dataset collected in the United States. It was then tested on mammograms from the US, the UK
and China. It has not been tested on Kenyan patients.
""")
    st.caption("Data: CBIS-DDSM (Lee et al., 2017), Mini-DDSM (Lekamlage et al., 2020), Mini-MIAS (Suckling et al., 1994), "
               "CMMD (Cui et al., 2021) and its lesion outlines, TOMPEI-CMMD. The last two are from The Cancer Imaging Archive, CC BY 4.0.")


def about_tab(model, scanner):
    d = model.details
    network = (f"The AI is a team of {d['team']} CNNs ({d['base_model']}) whose scores are averaged. Each one" if "team" in d
               else f"The AI is a CNN called {d['base_model']}, which")
    steps = one_example(model, d.get("created", ""))
    if steps:
        st.subheader("One real example, step by step", anchor=False)
        with st.container(key="example"):
            for number, (picture, title, words) in enumerate(steps, 1):
                with st.container(key=f"step-{number}"):
                    st.image(picture, width="stretch", alt=f"Step {number}: {title}")
                    st.markdown(f"**{number}. {title}**  \n{words}")
    what, who = st.columns(2, gap="large")
    alone = ("This check does not search a mammogram for cancer, and it cannot say that a breast is healthy. The experimental scan, "
             "described below, does search, but it misses some cancers." if scanner else
             "It does not search a mammogram for cancer, and it cannot say that a breast is healthy. Someone has to notice the spot first.")
    what.markdown(f"""
#### What it does

You point at a suspicious spot on a mammogram. PinkSight says whether that spot looks more like the benign or
the malignant ones it learned from.

#### What it does not do

{alone}

**It was never shown healthy tissue.** If you mark an ordinary part of the breast, it usually says "likely
malignant". Only mark a spot that already looks suspicious.

#### Why it is so careful

The line for "malignant" is set low on purpose. Missing a cancer is worse than a false alarm.
""")
    who.markdown(f"""
#### What it learned from

{d['training_images']} lesion pictures from CBIS-DDSM, a public research dataset collected in the United States.
It has not been tested on Kenyan patients. {network} looks for edges, textures and shapes.

#### {"What it refuses" if model.door else "What it cannot notice"}

{"Before scoring, it checks that the picture looks like a mammogram, and refuses if it does not."
 if model.door else "It cannot yet tell when a picture is not a mammogram."}

#### Who made it

Kerama Sylvia and Harlet Ongaya, School of Informatics and Innovative Systems, JOOUST.
""")
    st.caption("Data: Lee et al., Curated Breast Imaging Subset of DDSM (CBIS-DDSM), The Cancer Imaging Archive.")


st.html(f"""
<div class="ps-hero{' ps-small' if 'picture' in st.session_state or 'example' in st.query_params else ''}">
  <h1 class="ps-name">PinkSight</h1>
  <div class="ps-sub">A second opinion on mammograms</div>
  <div class="ps-rule">Decision support only. The final decision rests with the radiologist.</div>
</div>
""")

model_file = find_model_file()
if model_file is None:
    show_setup_help()
    st.stop()

ai = load_model(str(model_file), model_file.stat().st_mtime)
# START_VERSION_3.bat keeps the scanner in a folder of its own, so it can be tried on one computer without going online.
scanner_file = find_scanner_file(Path(os.environ.get("PINKSIGHT_SCANNER_FOLDER", HERE)))
scanner = None
if scanner_file:
    # The scanner's lines were set together with one exact version of the spot checker, so it keeps using that one.
    judge, judge_version = ai, scanner_judge(str(scanner_file), scanner_file.stat().st_mtime)
    judge_file = find_model_file(version=judge_version)
    if judge_file and judge_version != ai.details.get("version", 1):
        judge = load_model(str(judge_file), judge_file.stat().st_mtime)
    scanner = load_scanner(str(scanner_file), scanner_file.stat().st_mtime, judge, judge.details.get("version", 1))
if ai.details.get("practice_model") or (scanner and scanner.details.get("practice_model")):
    st.error("Practice model: it learned from computer-made shapes, so its results mean nothing.")

check, reliability, about = st.tabs(["Check", "How reliable is it?", "How it works"])
with check:
    check_tab(ai, scanner)
with reliability:
    reliability_tab(ai, scanner)
with about:
    about_tab(ai, scanner)
    if scanner:
        about_scanner(scanner)
