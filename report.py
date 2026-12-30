"""Makes the one-page PDF reports that the user can download."""
import io
import sys
from datetime import datetime
from importlib.machinery import FileFinder, SourceFileLoader
from pathlib import Path

from PIL import Image

if sys.platform == "win32":
    # fontTools has sped-up parts that are not signed, so Smart App Control may block them. The plain versions give the same result.
    class PlainFontTools:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name.startswith("fontTools.") and path:
                return FileFinder(list(path)[0], (SourceFileLoader, [".py"])).find_spec(name)
    sys.meta_path.insert(0, PlainFontTools)

from fpdf import FPDF

from model_tools import score_words

STATIC = Path(__file__).parent / "static"
INK, PINK, GREY = (58, 15, 34), (246, 184, 203), (100, 85, 93)
AMBER, BLUE = (176, 98, 0), (0, 112, 128)          # darker than on screen, so they are readable on white paper

NOTICE = ("PinkSight is a student prototype trained on public research images. It is not a "
          "medical device and does not give a diagnosis. The final decision rests with a "
          "qualified radiologist.")


def track_record(flagged, details, bold=("<b>", "</b>")):
    """How often this same answer was right in testing, in plain words."""
    r, (on, off) = details["test_results"], bold
    if flagged:
        right = r["true_positives"] / max(r["true_positives"] + r["false_positives"], 1)
        return (f"In testing, {on}{right:.0%}{off} of the spots it called malignant really were. "
                f"The other {1 - right:.0%} were false alarms.")
    right = r["true_negatives"] / max(r["true_negatives"] + r["false_negatives"], 1)
    return (f"In testing, {on}{right:.0%}{off} of the spots it called benign really were. "
            f"The other {1 - right:.0%} were cancers it missed.")


class Page(FPDF):
    """One A4 page with the pink band on top."""

    def __init__(self, title, details, now):
        super().__init__(format="A4")
        for style, name in (("", "Regular"), ("B", "Bold")):
            self.add_font("Atkinson", style, STATIC / f"AtkinsonHyperlegibleNext-{name}.ttf")
        self.set_margins(20, 14, 20)
        self.c_margin = 0
        self.set_auto_page_break(True, 12)
        self.set_title(title)
        self.add_page()
        self.set_fill_color(*PINK)
        self.rect(0, 0, 210, 38, "F")
        self.image(STATIC / "mark.png", x=170, y=9, w=20)
        self.text_block("PinkSight", 26, "B", INK, 11)
        self.text_block(f"{title}, {now:%d %B %Y, %H:%M}", 11, "", INK, 6)
        self.set_y(46)
        if details.get("practice_model"):
            self.text_block("PRACTICE MODEL: this result means nothing.", 11, "B", (180, 30, 30))

    def text_block(self, words, size=11, style="", colour=(30, 20, 26), height=6):
        self.set_font("Atkinson", style, size)
        self.set_text_color(*colour)
        self.multi_cell(0, height, words, new_x="LMARGIN", new_y="NEXT", align="L")

    def notice(self, opinion, notes):
        self.ln(4)
        self.set_draw_color(*PINK)
        self.set_line_width(0.8)
        self.line(20, self.get_y(), 190, self.get_y())
        self.ln(4)
        self.text_block(NOTICE, 11, "B")
        self.ln(3)
        if opinion:
            self.text_block(f"The reader's opinion: {opinion}", 11, "B")
        notes = "".join(c if c == "\n" or ord(c) in self.fonts["atkinson"].cmap else "?" for c in notes.strip())
        self.text_block("Notes from the reader:", 11, "", GREY)
        if notes:
            self.text_block(notes, 11)


def picture_file(pixels, size=None):
    buffer = io.BytesIO()
    picture = Image.fromarray(pixels).convert("RGB")
    (picture.resize(size) if size else picture).save(buffer, "JPEG", quality=90)
    return buffer


def make_report(result, area_picture, heat_picture, details, now=None, opinion=None, notes=""):
    """One page about one checked spot."""
    pdf = Page("Report on one marked spot", details, now or datetime.now())
    colour = AMBER if result.flagged else BLUE
    score, line = score_words(result.score, result.threshold)
    pdf.text_block(result.label + (", but borderline" if result.borderline else ""), 24, "B", colour, 11)
    pdf.text_block(f"Malignancy score: {score} out of 100. PinkSight flags anything from {line}.", 12)
    if result.borderline:
        pdf.text_block(result.doubt, 12)
    pdf.ln(3)

    top = pdf.get_y()                                  # the same score line as on the screen
    pdf.set_fill_color(228, 218, 223)
    pdf.rect(20, top, 170, 4, "F")
    pdf.set_fill_color(*colour)
    pdf.rect(20, top, max(1.7 * float(score), 0.5), 4, "F")
    pdf.set_fill_color(*INK)
    pdf.rect(20 + 1.7 * float(line) - 0.4, top - 1.5, 0.8, 7, "F")
    pdf.set_y(top + 12)

    top = pdf.get_y()
    for column, (picture, caption) in enumerate([(area_picture, "The area it checked"),
                                                 (heat_picture, "Amber: what raised the score")]):
        left = 20 + column * 88
        pdf.image(picture_file(picture, (600, 600)), x=left, y=top, w=82, h=82)
        pdf.set_xy(left, top + 83)
        pdf.set_font("Atkinson", size=10)
        pdf.set_text_color(*GREY)
        pdf.cell(82, 6, caption)
    pdf.set_xy(20, top + 95)

    results = details["test_results"]
    pdf.text_block("How reliable is it?", 14, "B", height=8)
    pdf.text_block(track_record(result.flagged, details, ("", ""))
                   + f" It was tested on {results['images']} pictures it had never seen, and it caught "
                   f"{results['recall'] * 100:.0f}% of the malignant spots.")
    pdf.notice(opinion, notes)
    return bytes(pdf.output())


def make_scan_report(result, marked_picture, detail, details, now=None, opinion=None, notes=""):
    """One page about a whole-mammogram scan."""
    pdf = Page("Experimental scan of a whole mammogram", details, now or datetime.now())
    pdf.text_block(result.headline, 22, "B", AMBER if any(s.flagged for s in result.spots) else BLUE, 10)
    pdf.text_block(detail, 12)
    pdf.ln(3)

    high, wide = marked_picture.shape[:2]
    picture_high = min(112.0, 170.0 * high / wide)
    pdf.image(picture_file(marked_picture), x=20, y=pdf.get_y(), h=picture_high)
    pdf.set_y(pdf.get_y() + picture_high + 4)
    for number, spot in enumerate(result.spots, 1):
        pdf.text_block(f"Spot {number}: {spot.label}, malignancy score {spot.score * 100:.0f} out of 100.")
    pdf.ln(3)

    exam = details["exam_uk"]
    share = lambda v: "an untested share" if v is None else f"{v * 100:.0f}%"
    pdf.text_block("How reliable is it?", 14, "B", height=8)
    pdf.text_block(f"On {exam['mammograms']} UK mammograms it had never seen, PinkSight found {share(exam['malignant_found'])} of the "
                   f"malignant lesions and left {share(exam['healthy_clear'])} of the healthy mammograms clear. "
                   "This scan is experimental. \"No suspicious spot found\" does not mean that the breast is healthy.")
    pdf.notice(opinion, notes)
    return bytes(pdf.output())
