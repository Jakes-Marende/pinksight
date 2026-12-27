"""PinkSight: the web app. Start it with:  streamlit run app.py"""
import base64
import hashlib
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

import image_tools as pictures
from model_tools import HERE, Engine, PinkSightModel, find_model_file, score_words
from report import NOTICE, make_report, make_scan_report
from scan_tools import Scanner, find_scanner_file

FILM_WIDTH = 900           # pixels in the big mammogram picture. The page shrinks it to fit the screen.
AMBER, BLUE, WHITE = "#F2A73B", "#6FD0DA", (247, 238, 242)      # amber: likely malignant, blue: likely benign

st.set_page_config(page_title="PinkSight", page_icon=str(HERE / "static" / "icon.png"), layout="wide")
hero_art = base64.b64encode((HERE / "static" / "hero.svg").read_bytes()).decode()
st.html("""
<style>
  .stMainBlockContainer {max-width: 1160px; padding: 0 1.5rem 4rem;}
  .stMain {overflow-x: hidden;}
  .stAppHeader {background: transparent;}
  .stMainMenu, .stAppHeader [data-testid="stToolbarActions"] {background: #221920; border-radius: 4px;}
  .stMain [data-testid^="stBaseButton-primary"], .stMain [data-testid^="stBaseButton-primary"] p {color: #3A0F22; font-weight: 700;}

  /* the pink band */
  .ps-hero {position: relative; color: #3A0F22; padding: 4.6rem 0 3rem; margin-bottom: .6rem;}
  .ps-hero::before {content: ""; position: absolute; inset: 0 -100vw; background: #F6B8CB;}      /* as wide as the screen */
  .ps-hero::after {content: ""; position: absolute; inset: 0 min(-14rem, 50% - 50vw) 0 auto; width: 48rem;
            background: url(data:image/svg+xml;base64,HERO_ART) right center / cover no-repeat;}
  .ps-hero > * {position: relative; z-index: 1;}
  .ps-name {font-size: clamp(3.2rem, 9vw, 5.6rem); font-weight: 800; letter-spacing: -.045em; line-height: .95;}
  .ps-sub {font-size: clamp(1.15rem, 2.4vw, 1.45rem); line-height: 1.35; margin-top: 1rem; max-width: 24ch;}
  .ps-rule {font-size: 1rem; line-height: 1.45; margin-top: 1.3rem; max-width: 34ch;}
  .ps-hero.ps-small {padding: 3.2rem 0 1.1rem;}
  .ps-small .ps-name {font-size: 2.4rem;}
  .ps-small .ps-sub {display: none;}
  .ps-small .ps-rule {margin-top: .4rem; max-width: 30ch; font-size: .95rem;}

  /* the light box that holds a mammogram */
  .st-key-film, [class*="st-key-thumb"] img {background: #000;}
  .st-key-film {padding: .75rem; border-radius: 4px;}
  .st-key-film iframe {display: block;}

  .ps-steps {display: flex; flex-wrap: wrap; gap: .4rem 2.2rem; margin: .4rem 0 .6rem !important; padding: 0 !important; list-style: none; counter-reset: step;}
  .ps-steps li {counter-increment: step; display: flex; align-items: center; gap: .6rem; margin: 0 !important; padding: 0 !important;}
  .ps-steps li::before {content: counter(step); flex: none; width: 1.75rem; height: 1.75rem; border-radius: 50%; border: 2px solid #F6B8CB;
            color: #F6B8CB; font-weight: 700; display: grid; place-items: center; font-size: .95rem;}

  .ps-verdict {font-size: 2.5rem; font-weight: 800; letter-spacing: -.025em; line-height: 1.1;}
  .ps-score {margin-top: .5rem; font-size: 1.15rem;}
  .ps-track {position: relative; height: 16px; background: #4B3A44; margin: 1.2rem 0 0;}
  .ps-fill {position: absolute; inset: 0 auto 0 0;}
  .ps-line {position: absolute; top: -7px; bottom: -7px; width: 3px; margin-left: -1px; background: #F7EEF2;}
  .ps-ends {position: relative; height: 1.7rem; margin-top: .55rem; font-size: .92rem; color: #C9B8C1;}
  .ps-ends span {position: absolute; white-space: nowrap;}
  .ps-note {color: #C9B8C1; font-size: 1rem; line-height: 1.5;}

  .ps-truth {background: #33272F; border-radius: 4px; padding: .8rem 1rem; line-height: 1.5;}
  .st-key-gallery {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.1rem 1rem;}
  .st-key-example {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2rem;}
  .st-key-looks {display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; max-width: 480px;}

  .ps-hundred {display: grid; grid-template-columns: repeat(20, 1fr); gap: 5px; max-width: 500px; margin: .9rem 0 .7rem;}
  .ps-hundred i {aspect-ratio: 1; border-radius: 50%; border: 2px solid var(--dot);}
  .ps-hundred i.on {background: var(--dot);}
  .ps-big {font-size: 1.45rem; font-weight: 700; line-height: 1.3; letter-spacing: -.01em;}

  @media (max-width: 640px) {
    .stMainBlockContainer {padding: 0 1rem 3rem;}
    .ps-hero {padding: 4rem 0 2rem;}
    .ps-hero::after {inset: 0 -21rem 0 auto; width: 34rem; opacity: .6;}
    .ps-rule, .ps-small .ps-rule {max-width: 25ch;}
    .ps-small::after {right: -23rem;}
    .st-key-gallery, .st-key-example {grid-template-columns: repeat(2, 1fr);}
    .stHorizontalBlock {gap: 1.4rem;}
    .ps-hundred {grid-template-columns: repeat(10, 1fr); max-width: 290px;}
  }
</style>
""".replace("HERO_ART", hero_art))


@st.cache_resource(show_spinner="Loading the AI...")
def load_model(path, modified):          # 'modified' makes the app notice a new model file
    return PinkSightModel(path)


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


def use_picture(data, sample=None, name="Your picture"):
    st.session_state.picture = {"data": data, "sample": sample, "name": name}


def drop_picture():
    st.session_state.pop("picture", None)
    st.session_state.upload_number = st.session_state.get("upload_number", 0) + 1       # empties the upload box


def take_upload():
    upload = st.session_state[f"upload-{st.session_state.get('upload_number', 0)}"]
    if upload:
        use_picture(upload.getvalue(), name=upload.name)


def choose_picture(model, scanner):
    second = "PinkSight scans the breast" if scanner else "Tap the spot you want checked"
    st.html(f'<ol class="ps-steps"><li>Choose a mammogram</li><li>{second}</li><li>Read the second opinion</li></ol>')
    mine, tests = st.columns([5, 7], gap="large")
    with mine:
        st.subheader("Your own picture", anchor=False)
        st.file_uploader("A mammogram as a JPG or PNG", type=["jpg", "jpeg", "png"], on_change=take_upload,
                         key=f"upload-{st.session_state.get('upload_number', 0)}")
        st.html('<div class="ps-note">Use pictures without names or patient numbers on them. '
                'Nothing you upload is saved.</div>')
    with tests:
        st.subheader("Or try a test picture", anchor=False)
        choices = test_pictures(model, scanner)
        if not choices:
            st.warning("This model file has no test pictures in it.")
        with st.container(key="gallery"):
            for number, (name, sample) in enumerate(choices.items()):
                with st.container(key=f"thumb-{number}", gap="small"):
                    st.image(thumbnail(sample["data"], sample["kind"] == "whole"), width="stretch")
                    st.button(name, key=f"use-{number}", on_click=use_picture, args=(sample["data"], sample, name), width="stretch")
        st.html('<div class="ps-note">From patients the AI never saw while it was learning. '
                'Their real answers are known, so you can see when PinkSight is wrong.</div>')


def shows_whole_breast(gray, sample, picture_id):
    if sample:
        return sample["kind"] == "whole"
    return st.radio("What does the picture show?", ["The whole breast", "Only a close-up of the spot"],
                    index=0 if min(gray.shape) > 900 else 1, horizontal=True,
                    key=f"kind-{picture_id}") == "The whole breast"


def choose_area(gray, whole, sample, picture_id, film, panel):
    """Let the user point at the spot to check. Returns a box, or None if not chosen yet."""
    height, width = gray.shape
    if not whole:
        film.image(gray, width="stretch")
        panel.markdown("The whole close-up will be checked.")
        return 0, 0, width, height

    panel.markdown("**Tap the spot on the mammogram.** Then change the box size until it fits snugly around it.")
    start_size, centre = 8, None
    if sample and "box" in sample:
        left, top, right, bottom = sample["box"]
        centre = ((left + right) / 2, (top + bottom) / 2)
        start_size = min(max(round(max(right - left, bottom - top) / width * 100), 1), 60)
        panel.caption("The box starts on the spot marked by the dataset's experts.")
    size = panel.slider("Box size", 1, 60, start_size, format="%d%%", key=f"size-{picture_id}")

    tap_key = f"tap-{picture_id}"
    tap = st.session_state.get(tap_key)
    if tap:
        centre = (tap["x"] / tap["width"] * width, tap["y"] / tap["height"] * height)
    box = pictures.box_around(*centre, size / 100 * width, width, height) if centre else None
    with film:
        streamlit_image_coordinates(Image.fromarray(pictures.draw_box(gray, box, FILM_WIDTH)), key=tap_key,
                                    use_column_width="always", image_format="JPEG", jpeg_quality=88)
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


def finish_buttons(report, file_name):
    st.html(f'<div class="ps-note">{NOTICE}</div>')
    with st.container(horizontal=True):
        st.download_button("Download report (PDF)", report, file_name, "application/pdf", type="primary", on_click="ignore")
        st.button("Analyse another picture", on_click=drop_picture, key="another-below")


def show_result(model, box, area, result, sample):
    colour = AMBER if result.flagged else BLUE
    score, line = score_words(result.score, result.threshold)
    side = "right:0" if float(line) > 70 else f"left:{line}%"
    st.html(f"""
<div class="ps-verdict" style="color:{colour}">{result.label}</div>
<div class="ps-score">Malignancy score: <b>{score} out of 100</b></div>
<div class="ps-track" role="img" aria-label="Score {score} out of 100, flagged from {line}">
  <div class="ps-fill" style="width:{score}%;background:{colour}"></div>
  <div class="ps-line" style="left:{line}%"></div>
</div>
<div class="ps-ends"><span style="{side}">Flagged from {line}</span></div>
<div class="ps-note">This is the AI's own score. It is not the chance that the person has cancer.</div>
""")
    heat_picture = pictures.overlay_heatmap(area, result.heatmap)
    with st.container(key="looks"):
        st.image(area, caption="The area it checked", width="stretch")
        st.image(heat_picture, caption="Amber: what raised the score", width="stretch")
    if sample and not on_marked_spot(box, sample):
        truth_box("You moved the box off the spot the experts marked, so there is no confirmed answer for this area.")
    elif sample:
        matches = (sample["truth"] == "malignant") == result.flagged
        truth_box(f"<b>The confirmed answer is {sample['truth']}.</b> "
                  + ("PinkSight got this one right." if matches else "PinkSight got this one wrong."))
    finish_buttons(make_report(result, area, heat_picture, model.details), "PinkSight_report.pdf")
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
    left, top, right, bottom = sample["box"]
    reach = 0.5 * (right - left) + 0.6 * (result.spots[0].box[2] - result.spots[0].box[0]) if result.spots else 0
    x, y = (left + right) / 2, (top + bottom) / 2
    on = [s for s in result.spots if abs((s.box[0] + s.box[2]) / 2 - x) < reach and abs((s.box[1] + s.box[3]) / 2 - y) < reach]
    start = f"<b>The confirmed answer is {truth}</b> (the white circle). "
    if not on:
        return start + "PinkSight missed this spot."
    said = "malignant" if any(s.flagged for s in on) else "benign"
    return start + f"PinkSight found it and called it {said}" + (", which is right." if said == truth else ", which is wrong.")


def show_scan(gray, result, scanner, sample):
    bad = sum(spot.flagged for spot in result.spots)
    if not result.spots:
        detail = "This does not prove that the breast is healthy. PinkSight misses some lesions."
    elif len(result.spots) == 1:
        detail = f"It looks more like a {'malignant' if bad else 'benign'} one."
    elif bad in (0, len(result.spots)):
        detail = f"All of them look more {'malignant' if bad else 'benign'}."
    else:
        detail = f"{bad} look{'s' if bad == 1 else ''} more malignant, {len(result.spots) - bad} more benign."
    st.html(f'<div class="ps-verdict" style="color:{AMBER if bad else BLUE}">{result.headline}</div>'
            f'<div class="ps-score">{detail}</div>')
    for number, spot in enumerate(result.spots, 1):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.image(pictures.cut_out(gray, spot.box), width=92)
            score, line = score_words(spot.score, scanner.rule["line"])
            st.markdown(f"**Spot {number}: {spot.label}**  \nMalignancy score {score} out of 100. Flagged from {line}.",
                        width="stretch")
    if result.spots:
        st.caption("On the mammogram, amber means likely malignant and blue means likely benign.")
    if sample:
        truth_box(compare_with_experts(result, sample))
    finish_buttons(make_scan_report(result, mark_spots(gray, result.spots), detail, scanner.details), "PinkSight_scan.pdf")
    st.caption(f"Scanned in {result.seconds:.1f} seconds.")


NOT_A_MAMMOGRAM = "**This does not look like {what}, so PinkSight will not score it.**\n\nCheck that you picked the right file. "


def scan_whole(scanner, gray, sample, picture_id, film, panel):
    shown = st.session_state.get("scanned")
    result = shown[1] if shown and shown[0] == picture_id else None
    refused = bool(shown) and shown[0] == picture_id and result is None
    film.image(mark_spots(gray, result.spots if result else [], sample.get("box") if sample and result else None), width="stretch")
    with panel:
        if result:
            show_scan(gray, result, scanner, sample)
        elif refused:
            st.error(NOT_A_MAMMOGRAM.format(what="a whole mammogram")
                     + "If it is a close-up of one spot, choose \"Only a close-up of the spot\".")
        elif st.button("Scan this mammogram", type="primary", width="stretch"):
            with st.spinner("Scanning the whole breast..."):
                st.session_state.scanned = (picture_id, scanner.scan(gray))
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
    if picture is None:
        choose_picture(model, scanner)
        return
    data, sample = picture["data"], picture["sample"]
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.markdown(f"**{picture['name']}**", width="content")
        st.button("Choose another picture", on_click=drop_picture, key="another-above")
    try:
        gray = pictures.read_upload(data)
    except pictures.ImageProblem as problem:
        st.error(str(problem))
        return
    picture_id = hashlib.sha1(data).hexdigest()[:12]
    film_side, panel = st.columns([5, 7], gap="large")
    film = film_side.container(key="film")
    with panel:
        whole = shows_whole_breast(gray, sample, picture_id)
        if whole and scanner:
            way = st.radio("How should PinkSight check it?", ["Scan the whole mammogram", "Check one spot I choose"],
                           horizontal=True, key=f"way-{picture_id}")
            if way == "Scan the whole mammogram":
                scan_whole(scanner, gray, sample, picture_id, film, panel)
                return
    box = choose_area(gray, whole, sample, picture_id, film, panel)
    if box is None:
        return
    area = pictures.cut_out(gray, box)
    with panel:
        if area.std() < 2:
            st.error("That box is over an empty part of the picture. Tap on the breast itself.")
            return
        checked = st.session_state.get("checked")
        done = bool(checked) and checked[:2] == (picture_id, box)
        if not done and st.button("Analyse this area", type="primary", width="stretch"):
            bar = st.progress(5, "Checking that this is a mammogram")
            result = None
            if is_mammogram(model, scanner, gray, area, box, whole):
                result = model.check(area, lambda step, of: bar.progress(20 + 80 * step // of, f"Reading the area, look {min(step + 1, of)} of {of}"))
            st.session_state.checked = (picture_id, box, result)
            st.rerun()
        if done and checked[2] is None:
            st.error(NOT_A_MAMMOGRAM.format(what="part of a mammogram")
                     + "If it shows a whole breast, choose \"The whole breast\". Keep the box inside the breast.")
        elif done:
            show_result(model, box, area, checked[2], sample)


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


def reliability_tab(model, scanner):
    if scanner:
        d = scanner.details
        st.subheader("Scanning whole mammograms", anchor=False)
        scan_exam("Exam 1: US", f"{d['exam_us']['mammograms']} mammograms from women PinkSight had never seen.", d["exam_us"])
        scan_exam("Exam 2: UK", f"{d['exam_uk']['mammograms']} mammograms from another country and other machines. "
                                "This is the harder and fairer test.", d["exam_uk"])
        st.subheader("Judging one marked spot", anchor=False)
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


@st.cache_data(show_spinner=False)
def one_example(_model, version):
    """A real test picture at each step, from the mammogram to the AI's answer."""
    choices = [s for s in _model.samples if s["kind"] == "whole" and "box" in s]
    best = None
    for sample in choices:
        gray = pictures.read_upload(sample["data"])
        left, top, right, bottom = sample["box"]
        box = pictures.box_around((left + right) / 2, (top + bottom) / 2, 1.2 * max(right - left, bottom - top), gray.shape[1], gray.shape[0])
        area = pictures.cut_out(gray, box)
        result = _model.check(area)
        if (sample["truth"] == "malignant") == result.flagged and (best is None or result.score > best[-1].score):
            best = gray, box, area, result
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
    st.markdown(f"""
**What it does.** PinkSight looks across a whole mammogram and marks the places that do not look like normal
tissue. For each one it says whether it looks more benign or more malignant.

**What it does not do.** It does not replace a radiologist. "No suspicious spot found" does not mean the
breast is healthy, because PinkSight misses some lesions.

**How it works**

1. It finds the breast, removes film labels and evens out the brightness.
2. A **scanner** AI slides over the breast in small windows and compares each one with normal, benign and
   malignant tissue.
3. The places that look least normal are marked, up to four in one mammogram.
4. A second AI, the **judge**, takes a closer look at each mark.

**What it learned from.** {d['training_mammograms']} mammograms with {d['training_lesions']} lesions from CBIS-DDSM,
a public research dataset collected in the United States. It was then tested on mammograms from the US and
the UK. It has not been tested on Kenyan patients.

**Who made it.** Kerama Sylvia and Harlet Ongaya, School of Informatics and Innovative Systems, JOOUST.
""")
    st.caption("Data: CBIS-DDSM (Lee et al., 2017), Mini-DDSM (Lekamlage et al., 2020) and Mini-MIAS (Suckling et al., 1994).")


def about_tab(model):
    d = model.details
    steps = one_example(model, d.get("created", ""))
    if steps:
        st.subheader("One real example, step by step", anchor=False)
        with st.container(key="example"):
            for number, (picture, title, words) in enumerate(steps, 1):
                with st.container(key=f"step-{number}"):
                    st.image(picture, width="stretch")
                    st.markdown(f"**{number}. {title}**  \n{words}")
    what, who = st.columns(2, gap="large")
    what.markdown("""
#### What it does

You point at a suspicious spot on a mammogram. PinkSight says whether that spot looks more like the benign or
the malignant ones it learned from.

#### What it does not do

It does not search a mammogram for cancer, and it cannot say that a breast is healthy. Someone has to notice
the spot first.

#### Why it is so careful

The line for "malignant" is set low on purpose. Missing a cancer is worse than a false alarm.
""")
    who.markdown(f"""
#### What it learned from

{d['training_images']} lesion pictures from CBIS-DDSM, a public research dataset collected in the United States.
It has not been tested on Kenyan patients. The AI is a CNN called {d['base_model']}, which looks for edges,
textures and shapes.

#### {"What it refuses" if model.door else "What it cannot notice"}

{"Before scoring, it checks that the picture looks like a mammogram, and refuses if it does not."
 if model.door else "It cannot yet tell when a picture is not a mammogram."}

#### Who made it

Kerama Sylvia and Harlet Ongaya, School of Informatics and Innovative Systems, JOOUST.
""")
    st.caption("Data: Lee et al., Curated Breast Imaging Subset of DDSM (CBIS-DDSM), The Cancer Imaging Archive.")


st.html(f"""
<div class="ps-hero{' ps-small' if 'picture' in st.session_state else ''}">
  <div class="ps-name">PinkSight</div>
  <div class="ps-sub">A second opinion on mammograms, in seconds</div>
  <div class="ps-rule">Decision support only. The final decision rests with the radiologist.</div>
</div>
""")

model_file = find_model_file()
if model_file is None:
    show_setup_help()
    st.stop()

ai = load_model(str(model_file), model_file.stat().st_mtime)
scanner_file = find_scanner_file(HERE)
scanner = None
if scanner_file:
    scanner = load_scanner(str(scanner_file), scanner_file.stat().st_mtime, ai, ai.details.get("version", 1))
if ai.details.get("practice_model") or (scanner and scanner.details.get("practice_model")):
    st.error("Practice model: it learned from computer-made shapes, so its results mean nothing.")

check, reliability, about = st.tabs(["Check", "How reliable is it?", "How it works"])
with check:
    check_tab(ai, scanner)
with reliability:
    reliability_tab(ai, scanner)
with about:
    if scanner:
        about_scanner(scanner)
    else:
        about_tab(ai)
