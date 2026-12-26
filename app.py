"""PinkSight: the web app. Start it with:  streamlit run app.py"""
import hashlib

import cv2
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

import image_tools as pictures
from model_tools import HERE, Engine, PinkSightModel, find_model_file, score_words
from report import NOTICE, make_report, make_scan_report
from scan_tools import Scanner, find_scanner_file

DISPLAY_WIDTH = 330        # width of the tappable mammogram, small enough for a phone

st.set_page_config(page_title="PinkSight", page_icon="🎗️", layout="centered")
st.html("""
<style>
  .ps-name {font-size: 2.5rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1;}
  .ps-name span {color: #F29CB7;}
  .ps-sub {color: #A9B6BE; margin-top: .35rem; font-size: 1.05rem;}
  .ps-verdict {font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
  .ps-track {position: relative; height: 14px; border-radius: 7px; background: #2A343B; margin: 1.1rem 0 .45rem;}
  .ps-fill {position: absolute; inset: 0 auto 0 0; border-radius: 7px;}
  .ps-line {position: absolute; top: -6px; bottom: -6px; width: 3px; background: #E8EDF0;}
  .ps-note {color: #A9B6BE; font-size: .95rem;}
</style>
""")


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
        name = f"{place} {'mammogram' if sample['kind'] == 'whole' else 'close-up'}"
        counts[name] = counts.get(name, 0) + 1
        found[f"{name} {counts[name]}"] = sample
    return found


def choose_picture(model, scanner):
    """Returns (file bytes, sample details or None)."""
    source = st.radio("Picture", ["Upload my own", "Use a test picture"], horizontal=True,
                      label_visibility="collapsed")
    if source == "Upload my own":
        upload = st.file_uploader("Mammogram picture (JPG or PNG)", type=["jpg", "jpeg", "png"])
        st.caption("Use pictures without names or patient numbers on them. Nothing you upload is saved.")
        return (upload.getvalue(), None) if upload else (None, None)
    choices = test_pictures(model, scanner)
    if not choices:
        st.warning("This model file has no test pictures in it.")
        return None, None
    sample = choices[st.selectbox("Test picture", list(choices))]
    st.caption("From patients the AI never saw while it was learning.")
    return sample["data"], sample


def shows_whole_breast(gray, sample, picture_id):
    if sample:
        return sample["kind"] == "whole"
    return st.radio("What does the picture show?", ["The whole breast", "Only a close-up of the spot"],
                    index=0 if min(gray.shape) > 900 else 1, horizontal=True,
                    key=f"kind-{picture_id}") == "The whole breast"


def choose_area(gray, whole, sample, picture_id):
    """Let the user point at the spot to check. Returns a box, or None if not chosen yet."""
    height, width = gray.shape
    if not whole:
        return 0, 0, width, height

    st.markdown("**Tap the spot you want checked.** Then adjust the box so it fits snugly around it.")
    start_size, centre = 8, None
    if sample and "box" in sample:
        left, top, right, bottom = sample["box"]
        centre = ((left + right) / 2, (top + bottom) / 2)
        start_size = min(max(round(max(right - left, bottom - top) / width * 100), 1), 60)
        st.caption("The box starts on the spot marked by the dataset's experts.")
    size = st.slider("Box size", 1, 60, start_size, format="%d%%", key=f"size-{picture_id}")

    tap_key = f"tap-{picture_id}"
    tap = st.session_state.get(tap_key)
    if tap:
        scale = width / DISPLAY_WIDTH
        centre = (tap["x"] * scale, tap["y"] * scale)
    box = pictures.box_around(*centre, size / 100 * width, width, height) if centre else None
    shown = pictures.draw_box(gray, box, DISPLAY_WIDTH)
    streamlit_image_coordinates(Image.fromarray(shown), key=tap_key)
    return box


def on_marked_spot(box, sample):
    """Is the chosen box still roughly on the lesion the experts marked?"""
    if "box" not in sample:
        return True
    left, top, right, bottom = sample["box"]
    wide = min(box[2], right) - max(box[0], left)
    high = min(box[3], bottom) - max(box[1], top)
    return wide > 0 and high > 0 and wide * high > 0.5 * (right - left) * (bottom - top)


def show_result(model, box, area, result, sample):
    colour = "#EDA53C" if result.flagged else "#5FC6D6"
    score, line = score_words(result.score, result.threshold)
    with st.container(border=True):
        st.html(f"""
<div class="ps-verdict" style="color:{colour}">{result.label}</div>
<div class="ps-track" role="img" aria-label="Score {score} out of 100, flagged from {line}">
  <div class="ps-fill" style="width:{score}%;background:{colour}"></div>
  <div class="ps-line" style="left:{line}%"></div>
</div>
<div>Malignancy score: <b>{score} out of 100</b></div>
<div class="ps-note">Scores of {line} or more (the white line) are flagged as malignant.
This is the AI's score, not the chance that the person has cancer.</div>
""")
        heat_picture = pictures.overlay_heatmap(area, result.heatmap)
        left, right = st.columns(2)
        left.image(area, caption="Area checked", width="stretch")
        right.image(heat_picture, caption="Amber: what raised the score most", width="stretch")
        if sample and not on_marked_spot(box, sample):
            st.markdown("You moved the box off the spot the experts marked, "
                        "so there is no confirmed answer for this area.")
        elif sample:
            matches = (sample["truth"] == "malignant") == result.flagged
            st.markdown(f"**Confirmed answer: {sample['truth']}.** "
                        + ("PinkSight got this one right." if matches else "PinkSight got this one wrong."))
        st.warning(NOTICE)
        st.download_button("Download PDF summary", make_report(result, area, heat_picture, model.details),
                           "PinkSight_result.pdf", "application/pdf", width="stretch")
        st.caption(f"Checked in {result.seconds:.2f} seconds.")


AMBER, CYAN, WHITE = (237, 165, 60), (95, 198, 214), (232, 237, 240)


def mark_spots(gray, spots, width, expert_box=None):
    """A small copy of the mammogram with numbered spots. White: where the experts marked a lesion."""
    scale = width / gray.shape[1]
    small = cv2.resize(gray, (width, round(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_GRAY2RGB)
    if expert_box:
        left, top, right, bottom = [v * scale for v in expert_box]
        centre = (round((left + right) / 2), round((top + bottom) / 2))
        cv2.circle(rgb, centre, max(9, round(max(right - left, bottom - top) / 2) + 4), WHITE, 1, cv2.LINE_AA)
    for number, spot in enumerate(spots, 1):
        colour = AMBER if spot.flagged else CYAN
        left, top, right, bottom = [round(v * scale) for v in spot.box]
        cv2.rectangle(rgb, (left, top), (right, bottom), colour, 2)
        tag = (min(left, width - 20), max(top - 19, 0))
        cv2.rectangle(rgb, tag, (tag[0] + 18, tag[1] + 18), colour, -1)
        cv2.putText(rgb, str(number), (tag[0] + 4, tag[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (18, 23, 27), 2, cv2.LINE_AA)
    return rgb


def compare_with_experts(result, sample):
    truth = sample["truth"]
    if truth == "healthy":
        return "**Confirmed answer: healthy.** " + ("PinkSight agrees." if not result.spots
                                                    else "PinkSight raised a false alarm.")
    if "box" not in sample:
        return f"**Confirmed answer: {truth}.** The experts did not record where."
    left, top, right, bottom = sample["box"]
    reach = 0.5 * (right - left) + 0.6 * (result.spots[0].box[2] - result.spots[0].box[0]) if result.spots else 0
    x, y = (left + right) / 2, (top + bottom) / 2
    on = [s for s in result.spots if abs((s.box[0] + s.box[2]) / 2 - x) < reach and abs((s.box[1] + s.box[3]) / 2 - y) < reach]
    start = f"**Confirmed answer: {truth}** (white circle). "
    if not on:
        return start + "PinkSight missed this spot."
    said = "malignant" if any(s.flagged for s in on) else "benign"
    return start + f"PinkSight found it and called it {said}" + (", which is right." if said == truth else ", which is wrong.")


def show_scan(gray, result, scanner, sample):
    bad = sum(spot.flagged for spot in result.spots)
    colour = "#EDA53C" if bad else "#5FC6D6"
    if not result.spots:
        detail = "This does not prove that the breast is healthy. PinkSight misses some lesions."
    elif len(result.spots) == 1:
        detail = f"It looks more like a {'malignant' if bad else 'benign'} one."
    elif bad in (0, len(result.spots)):
        detail = f"All of them look more {'malignant' if bad else 'benign'}."
    else:
        detail = f"{bad} look{'s' if bad == 1 else ''} more malignant, {len(result.spots) - bad} more benign."
    with st.container(border=True):
        st.html(f'<div class="ps-verdict" style="color:{colour}">{result.headline}</div><div>{detail}</div>')
        st.image(mark_spots(gray, result.spots, DISPLAY_WIDTH, sample.get("box") if sample else None))
        if result.spots:
            st.caption("Amber: likely malignant. Blue: likely benign.")
        for number, spot in enumerate(result.spots, 1):
            picture, words = st.columns([1, 2], vertical_alignment="center")
            picture.image(pictures.cut_out(gray, spot.box), width=110)
            score, line = score_words(spot.score, scanner.rule["line"])
            words.markdown(f"**Spot {number}: {spot.label}**  \nMalignancy score {score} out of 100. "
                           f"Flagged from {line}.")
        if sample:
            st.markdown(compare_with_experts(result, sample))
        st.warning(NOTICE)
        st.download_button("Download PDF summary",
                           make_scan_report(result, mark_spots(gray, result.spots, 900), detail, scanner.details),
                           "PinkSight_scan.pdf", "application/pdf", width="stretch")
        st.caption(f"Scanned in {result.seconds:.1f} seconds.")


NOT_A_MAMMOGRAM = "**This does not look like {what}, so PinkSight will not score it.**\n\nCheck that you picked the right file. "


def scan_whole(scanner, gray, sample, picture_id):
    shown = st.session_state.get("scanned")
    done = shown and shown[0] == picture_id
    if not done:
        st.image(mark_spots(gray, [], DISPLAY_WIDTH))
    if st.button("Scan this mammogram", type="primary", width="stretch"):
        with st.spinner("Scanning the whole breast..."):
            st.session_state.scanned = (picture_id, scanner.scan(gray))
        st.rerun()
    if done and shown[1] is None:
        st.error(NOT_A_MAMMOGRAM.format(what="a whole mammogram")
                 + "If it is a close-up of one spot, choose \"Only a close-up of the spot\".")
    elif done:
        show_scan(gray, shown[1], scanner, sample)


def check_tab(model, scanner):
    data, sample = choose_picture(model, scanner)
    if data is None:
        return
    try:
        gray = pictures.read_upload(data)
    except pictures.ImageProblem as problem:
        st.error(str(problem))
        return
    picture_id = hashlib.sha1(data).hexdigest()[:12]
    whole = shows_whole_breast(gray, sample, picture_id)
    if whole and scanner:
        way = st.radio("How should PinkSight check it?", ["Scan the whole mammogram", "Check one spot I choose"],
                       horizontal=True, key=f"way-{picture_id}")
        if way == "Scan the whole mammogram":
            scan_whole(scanner, gray, sample, picture_id)
            return
    box = choose_area(gray, whole, sample, picture_id)
    if box is None:
        return
    area = pictures.cut_out(gray, box)
    if area.std() < 2:
        st.error("That box is over an empty part of the picture. Tap on the breast itself.")
        return
    if st.button("Check this area", type="primary", width="stretch"):
        with st.spinner("Checking..."):
            # For a whole mammogram, check the whole picture. For a close-up, check the close-up.
            # A very small box can hold too little detail to recognise, so look a little wider before refusing.
            fine = scanner.is_mammogram(gray) if whole and scanner else model.is_mammogram(area)
            if not fine and whole:
                left, top, right, bottom = box
                wider = pictures.box_around((left + right) / 2, (top + bottom) / 2, max(3 * (right - left), 400),
                                            gray.shape[1], gray.shape[0])
                fine = model.is_mammogram(pictures.cut_out(gray, wider))
            result = model.check(area) if fine else None
            st.session_state.checked = (picture_id, box, result)
    checked = st.session_state.get("checked")
    if checked and checked[:2] == (picture_id, box):
        if checked[2] is None:
            st.error(NOT_A_MAMMOGRAM.format(what="part of a mammogram")
                     + "If it shows a whole breast, choose \"The whole breast\". Keep the box inside the breast.")
            return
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


def reliability_tab(model, scanner):
    if scanner:
        d = scanner.details
        st.markdown("### Scanning whole mammograms")
        scan_exam("Exam 1: US", f"{d['exam_us']['mammograms']} mammograms from women PinkSight had never seen.", d["exam_us"])
        scan_exam("Exam 2: UK", f"{d['exam_uk']['mammograms']} mammograms from another country and other machines. "
                                "This is the harder and fairer test.", d["exam_uk"])
        st.markdown("### Judging one marked spot")
    r = model.details["test_results"]
    cancers = r["true_positives"] + r["false_negatives"]
    benign = r["true_negatives"] + r["false_positives"]
    st.markdown(f"PinkSight was tested on **{r['images']} pictures from {r['patients']} patients** "
                "it had never seen before.")
    one, two = st.columns(2)
    one.metric("Cancers caught (recall)", f"{r['recall']:.0%}", border=True)
    two.metric("Right when it says malignant (precision)", f"{r['precision']:.0%}", border=True)
    one.metric("Benign correctly cleared (specificity)", f"{r['specificity']:.0%}", border=True)
    two.metric("Overall skill (AUC, 0.5 is guessing)", f"{r['auc']:.2f}", border=True)
    if "auc_low" in r:
        st.caption(f"With different patients, the AUC would likely fall between {r['auc_low']:.2f} and {r['auc_high']:.2f}.")
    st.markdown(f"""
| | Said benign | Said malignant |
|---|---|---|
| **Really benign** ({benign}) | {r['true_negatives']} | {r['false_positives']} false alarms |
| **Really malignant** ({cancers}) | {r['false_negatives']} missed | {r['true_positives']} |

Overall accuracy was {r['accuracy']:.0%}. Always answering "benign" would score
{r['always_benign_accuracy']:.0%} and miss every cancer, which is why recall matters more.
""")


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
    door = ("Before scoring, it checks that the picture looks like a mammogram, and refuses if it does not.\n"
            if model.door else "It cannot yet tell when a picture is not a mammogram.\n")
    st.markdown(f"""
**What it does.** You point at a suspicious spot on a mammogram. PinkSight says whether that spot looks
more like the benign or the malignant ones it learned from.

**What it does not do.** It does not search a mammogram for cancer, and it cannot say that a breast is
healthy. Someone has to notice the spot first.

**How it works**

{door}
1. The picture is cleaned up: less noise, even brightness, standard size.
2. A CNN called {d['base_model']} looks for edges, textures and shapes.
3. It gives a score from 0 to 100. The line for "malignant" is set low on purpose, because missing a
   cancer is worse than a false alarm.

**What it learned from.** {d['training_images']} lesion pictures from CBIS-DDSM, a public research dataset
collected in the United States. It has not been tested on Kenyan patients.

**Who made it.** Kerama Sylvia and Harlet Ongaya, School of Informatics and Innovative Systems, JOOUST.
""")
    st.caption("Data: Lee et al., Curated Breast Imaging Subset of DDSM (CBIS-DDSM), The Cancer Imaging Archive.")


st.html('<div class="ps-name"><span>Pink</span>Sight</div>'
        '<div class="ps-sub">A second opinion on mammograms</div>')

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

check, reliability, about = st.tabs(["Check a picture", "How reliable is it?", "How it works"])
with check:
    check_tab(ai, scanner)
with reliability:
    reliability_tab(ai, scanner)
with about:
    if scanner:
        about_scanner(scanner)
    else:
        about_tab(ai)
