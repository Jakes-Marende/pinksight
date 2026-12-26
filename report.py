"""Makes the one-page PDF summary that the user can download."""
import io
from datetime import datetime

from fpdf import FPDF
from PIL import Image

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
    pdf.multi_cell(0, 6, f"Malignancy score: {result.score * 100:.0f} out of 100. "
                         f"PinkSight flags anything scoring {result.threshold * 100:.0f} or more.",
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
