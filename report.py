"""Makes the one-page PDF summary that the user can download."""
import io
from datetime import datetime

from fpdf import FPDF
from PIL import Image

from model_tools import score_words

NOTICE = ("PinkSight is a student prototype trained on public research images. It is not a "
          "medical device and does not give a diagnosis. The final decision rests with a "
          "qualified radiologist.")


def make_report(result, area_picture, heat_picture, details, now=None):
    now = now or datetime.now()
    pdf = FPDF(format="A4")
    pdf.set_margins(20, 18, 20)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 10, "PinkSight result summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(90)
    pdf.cell(0, 7, f"Created {now:%d %B %Y, %H:%M}", new_x="LMARGIN", new_y="NEXT")
    if details.get("practice_model"):
        pdf.set_text_color(180, 30, 30)
        pdf.cell(0, 7, "PRACTICE MODEL: this result means nothing.", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_text_color(20)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, result.label, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    score, line = score_words(result.score, result.threshold)
    pdf.multi_cell(0, 6, f"Malignancy score: {score} out of 100. PinkSight flags anything scoring {line} or more.",
                   new_x="LMARGIN", new_y="NEXT", align="L")
    pdf.ln(5)

    top = pdf.get_y()
    for column, (picture, caption) in enumerate([(area_picture, "Area checked"),
                                                 (heat_picture, "What influenced the score")]):
        buffer = io.BytesIO()
        Image.fromarray(picture).convert("RGB").resize((500, 500)).save(buffer, "PNG")
        left = 20 + column * 88
        pdf.image(buffer, x=left, y=top, w=80, h=80)
        pdf.set_xy(left, top + 82)
        pdf.set_font("Helvetica", size=10)
        pdf.cell(80, 6, caption)
    pdf.set_xy(20, top + 95)

    results = details["test_results"]
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "How reliable is it?", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6,
                   f"On {results['images']} test pictures it had never seen, PinkSight caught "
                   f"{results['recall'] * 100:.0f}% of the cancers (recall). When it flagged a "
                   f"picture as malignant, it was right {results['precision'] * 100:.0f}% of the "
                   f"time (precision).", new_x="LMARGIN", new_y="NEXT", align="L")
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 11)
    pdf.multi_cell(0, 6, NOTICE, new_x="LMARGIN", new_y="NEXT", align="L")
    return bytes(pdf.output())


def make_scan_report(result, marked_picture, detail, details, now=None):
    """One page about a whole-mammogram scan."""
    now = now or datetime.now()
    pdf = FPDF(format="A4")
    pdf.set_margins(20, 18, 20)
    pdf.add_page()

    def text(words, size=11, style="", colour=20, height=6):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*(colour if isinstance(colour, tuple) else (colour,) * 3))
        pdf.multi_cell(0, height, words, new_x="LMARGIN", new_y="NEXT", align="L")

    text("PinkSight scan summary", 20, "B", height=10)
    text(f"Created {now:%d %B %Y, %H:%M}", 10, colour=90)
    if details.get("practice_model"):
        text("PRACTICE MODEL: this result means nothing.", 10, colour=(180, 30, 30))
    pdf.ln(3)
    text(result.headline, 16, "B", height=9)
    text(detail)
    pdf.ln(3)

    high, wide = marked_picture.shape[:2]
    picture_high = min(120.0, 170.0 * high / wide)
    buffer = io.BytesIO()
    Image.fromarray(marked_picture).save(buffer, "PNG")
    pdf.image(buffer, x=20, y=pdf.get_y(), h=picture_high)
    pdf.set_y(pdf.get_y() + picture_high + 4)
    for number, spot in enumerate(result.spots, 1):
        text(f"Spot {number}: {spot.label}, malignancy score {spot.score * 100:.0f} out of 100.")
    pdf.ln(3)

    exam = details["exam_uk"]
    share = lambda v: "an untested share" if v is None else f"{v * 100:.0f}%"
    text("How reliable is it?", 12, "B", height=8)
    text(f"On {exam['mammograms']} UK mammograms it had never seen, PinkSight found {share(exam['malignant_found'])} of the "
         f"malignant lesions and left {share(exam['healthy_clear'])} of the healthy mammograms clear.")
    pdf.ln(3)
    text(NOTICE, 11, "B")
    return bytes(pdf.output())
