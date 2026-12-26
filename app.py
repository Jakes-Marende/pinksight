"""PinkSight: the web app. Start it with:  streamlit run app.py"""
import hashlib

import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

import image_tools as pictures
from model_tools import PinkSightModel, find_model_file
from report import NOTICE, make_report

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


def show_setup_help():
    st.info("**The app works, but it has no trained AI yet.**")
    st.markdown("""
1. Run the training notebook, `PinkSight_Training.ipynb`, in Google Colab.
2. It downloads a file called `pinksight_model.zip`.
3. Put that file next to `app.py`. Do not unzip it.
4. Refresh this page.
""")


def choose_picture(model):
    """Returns (file bytes, sample details or None)."""
    source = st.radio("Picture", ["Upload my own", "Use a test picture"], horizontal=True,
                      label_visibility="collapsed")
    if source == "Upload my own":
        upload = st.file_uploader("Mammogram picture (JPG or PNG)", type=["jpg", "jpeg", "png"])
        st.caption("Use pictures without names or patient numbers on them. Nothing you upload is saved.")
        return (upload.getvalue(), None) if upload else (None, None)
    if not model.samples:
        st.warning("This model file has no test pictures in it.")
        return None, None
    choices = {}
    for kind, name in [("whole", "Whole mammogram"), ("closeup", "Close-up")]:
        for n, s in enumerate((s for s in model.samples if s["kind"] == kind), 1):
            choices[f"{name} {n}"] = s
    sample = choices[st.selectbox("Test picture", list(choices))]
    st.caption("From patients the AI never saw while it was learning.")
    return sample["data"], sample


def choose_area(gray, sample, picture_id):
    """Let the user point at the spot to check. Returns a box, or None if not chosen yet."""
    height, width = gray.shape
    if sample:
        whole = sample["kind"] == "whole"
    else:
        whole = st.radio("What does the picture show?",
                         ["The whole breast", "Only a close-up of the spot"],
                         index=0 if min(height, width) > 900 else 1, horizontal=True,
                         key=f"kind-{picture_id}") == "The whole breast"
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
    score, line = round(result.score * 100), round(result.threshold * 100)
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


def check_tab(model):
    data, sample = choose_picture(model)
    if data is None:
        return
    try:
        gray = pictures.read_upload(data)
    except pictures.ImageProblem as problem:
        st.error(str(problem))
        return
    picture_id = hashlib.sha1(data).hexdigest()[:12]
    box = choose_area(gray, sample, picture_id)
    if box is None:
        return
    area = pictures.cut_out(gray, box)
    if area.std() < 2:
        st.error("That box is over an empty part of the picture. Tap on the breast itself.")
        return
    if st.button("Check this area", type="primary", width="stretch"):
        with st.spinner("Checking..."):
            st.session_state.checked = (picture_id, box, model.check(area))
    checked = st.session_state.get("checked")
    if checked and checked[:2] == (picture_id, box):
        show_result(model, box, area, checked[2], sample)


def reliability_tab(model):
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
    st.markdown(f"""
| | Said benign | Said malignant |
|---|---|---|
| **Really benign** ({benign}) | {r['true_negatives']} | {r['false_positives']} false alarms |
| **Really malignant** ({cancers}) | {r['false_negatives']} missed | {r['true_positives']} |

Overall accuracy was {r['accuracy']:.0%}. Always answering "benign" would score
{r['always_benign_accuracy']:.0%} and miss every cancer, which is why recall matters more.
""")


def about_tab(model):
    d = model.details
    st.markdown(f"""
**What it does.** You point at a suspicious spot on a mammogram. PinkSight says whether that spot looks
more like the benign or the malignant ones it learned from.

**What it does not do.** It does not search a mammogram for cancer, and it cannot say that a breast is
healthy. Someone has to notice the spot first.

**How it works**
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
        '<div class="ps-sub">A second opinion on suspicious spots in mammograms</div>')

model_file = find_model_file()
if model_file is None:
    show_setup_help()
    st.stop()

ai = load_model(str(model_file), model_file.stat().st_mtime)
if ai.details.get("practice_model"):
    st.error("Practice model: it learned from computer-made shapes, so its results mean nothing.")

check, reliability, about = st.tabs(["Check a picture", "How reliable is it?", "How it works"])
with check:
    check_tab(ai)
with reliability:
    reliability_tab(ai)
with about:
    about_tab(ai)
