"""Scans a whole mammogram for suspicious spots.

How it works, in order:
1. prepare_whole()  finds the breast, removes film labels and evens out the brightness.
2. The scanner AI slides over the breast and says, for each small area, how much it
   looks like normal tissue, a benign spot or a malignant spot.
3. find_spots()     picks the places that look least like normal tissue.
4. Scanner.scan()   asks the version 2 AI (the "judge") for a second look at each spot.

The training notebook uses these same functions, so the app and the tests always agree.
"""
import json
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HEIGHT, WIDTH = 1152, 896      # every mammogram is fitted into a picture of this size
CELL = 32                      # the scanner gives one answer per 32 x 32 pixel cell
WINDOW = 224                   # each answer is based on the 224 x 224 area around the cell
MAX_SPOTS = 4


@dataclass
class Prepared:
    picture: np.ndarray        # HEIGHT x WIDTH, brightness evened out, black outside the breast
    cells: np.ndarray          # which cells are inside the breast
    scale: float               # original pixels -> prepared pixels
    shift: tuple               # (x, y) added after scaling

    def to_prepared(self, x, y):
        return x * self.scale + self.shift[0], y * self.scale + self.shift[1]

    def to_original(self, x, y):
        return (x - self.shift[0]) / self.scale, (y - self.shift[1]) / self.scale


def remove_bright_edges(gray):
    """Film scans often have a white strip along a side. Paint it black."""
    gray = gray.copy()
    for turn in range(4):                              # look at each of the four sides in turn
        side = np.rot90(gray, turn)                    # a view, so changes apply to gray itself
        deepest = int(side.shape[0] * 0.06)
        bright = (side[:deepest] > 225).mean(axis=1) > 0.6
        if bright.any():
            side[:int(np.flatnonzero(bright).max()) + 3] = 0
    return gray


def find_breast(gray):
    """A mask of the breast: the biggest connected bright area."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 4)
    split, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blurred > max(12, split * 0.45)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    count, areas, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return np.ones_like(gray)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[biggest, cv2.CC_STAT_AREA] < 0.03 * gray.size:
        return np.ones_like(gray)
    return (areas == biggest).astype(np.uint8)


def prepare_whole(gray):
    """Fit a whole mammogram into the standard picture the scanner expects."""
    scale = HEIGHT / gray.shape[0]
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)), HEIGHT), interpolation=method)
    small = remove_bright_edges(small)
    breast = find_breast(small)

    left, top, wide, high = cv2.boundingRect(breast)
    shrink = min(1.0, WIDTH / wide)
    if shrink < 1:                                     # an unusually wide breast: fit it in
        size = (max(1, round(small.shape[1] * shrink)), max(1, round(small.shape[0] * shrink)))
        small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
        breast = cv2.resize(breast, size, interpolation=cv2.INTER_NEAREST)
        left, top, wide, high = cv2.boundingRect(breast)
        scale *= shrink
    wide, high = min(wide, WIDTH), min(high, HEIGHT)

    tissue = small[breast > 0]
    low, top_value = np.percentile(tissue, (1, 99.5))
    even = np.clip((small.astype(np.float32) - low) / max(float(top_value - low), 1.0) * 255, 0, 255)
    even = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(even.astype(np.uint8))   # local contrast
    even = np.where(breast > 0, even, 0).astype(np.uint8)

    x0, y0 = (WIDTH - wide) // 2, (HEIGHT - high) // 2
    picture = np.zeros((HEIGHT, WIDTH), np.uint8)
    inside = np.zeros((HEIGHT, WIDTH), np.float32)
    picture[y0:y0 + high, x0:x0 + wide] = even[top:top + high, left:left + wide]
    inside[y0:y0 + high, x0:x0 + wide] = breast[top:top + high, left:left + wide]
    cells = cv2.resize(inside, (WIDTH // CELL, HEIGHT // CELL), interpolation=cv2.INTER_AREA) > 0.5
    return Prepared(picture, cells, scale, (x0 - left, y0 - top))


def sample_windows(prepared, how_many=9):
    """A few evenly spread windows of the breast, used to check that this really is a mammogram."""
    places = np.argwhere(prepared.cells)
    if len(places) < 12:
        return np.zeros((0, WINDOW, WINDOW), np.uint8)
    half = WINDOW // 2
    padded = cv2.copyMakeBorder(prepared.picture, half, half, half, half, cv2.BORDER_CONSTANT)
    found = []
    for row, column in places[np.linspace(0, len(places) - 1, how_many).astype(int)]:
        y, x = row * CELL + CELL // 2, column * CELL + CELL // 2
        found.append(padded[y:y + WINDOW, x:x + WINDOW])
    return np.stack(found)


def find_spots(answers, cells, line, most=MAX_SPOTS):
    """Pick the most suspicious places. answers: rows x columns x (normal, benign, malignant).

    Returns a list of (x, y, suspicion, lean), in prepared pixels, most suspicious first.
    'lean' is how much the scanner itself leans to malignant, from 0 to 1.
    """
    suspicion = np.where(cells, 1.0 - answers[..., 0], 0.0)
    left_over, spots = suspicion.copy(), []
    rows, columns = np.mgrid[:suspicion.shape[0], :suspicion.shape[1]]
    while len(spots) < most:
        r, c = np.unravel_index(int(np.argmax(left_over)), left_over.shape)
        if left_over[r, c] < max(line, 1e-6):
            break
        distance = (rows - r) ** 2 + (columns - c) ** 2
        # One lesion lights up every window it appears in, so take the middle of the whole hot area...
        weight = np.where((distance <= 9) & (suspicion > 0.6 * suspicion[r, c]), suspicion, 0) ** 2
        x = float((weight * columns).sum() / weight.sum() * CELL + CELL / 2)
        y = float((weight * rows).sum() / weight.sum() * CELL + CELL / 2)
        benign, malignant = answers[r, c, 1], answers[r, c, 2]
        spots.append((x, y, float(suspicion[r, c]), float(malignant / max(benign + malignant, 1e-6))))
        left_over[distance <= 36] = 0                  # ...and look well away from it for the next spot
    return spots


@dataclass
class Spot:
    box: tuple                 # (left, top, right, bottom) in the original picture
    suspicion: float           # how unlike normal tissue, 0 to 1
    score: float               # malignancy score, 0 to 1
    flagged: bool              # True = likely malignant

    @property
    def label(self):
        return "Likely malignant" if self.flagged else "Likely benign"


@dataclass
class ScanResult:
    spots: list = field(default_factory=list)
    seconds: float = 0.0

    @property
    def flagged(self):
        return any(spot.flagged for spot in self.spots)

    @property
    def headline(self):
        if not self.spots:
            return "No suspicious spot found"
        count = "1 suspicious spot" if len(self.spots) == 1 else f"{len(self.spots)} suspicious spots"
        return f"{count} found"


def box_at(prepared, x, y, side, shape):
    """A square box around a point of the prepared picture, in original pixels."""
    centre_x, centre_y = prepared.to_original(x, y)
    side = int(min(max(side / prepared.scale, 24), *shape))
    left = int(np.clip(centre_x - side / 2, 0, shape[1] - side))
    top = int(np.clip(centre_y - side / 2, 0, shape[0] - side))
    return left, top, left + side, top + side


def malignancy(gray, prepared, spot, judge, rule):
    """Malignancy score for one spot, following the rule that did best on the validation patients."""
    x, y, _, lean = spot
    if rule["who"] == "scanner":
        return lean
    looks = []
    for side in rule["sides"]:
        left, top, right, bottom = box_at(prepared, x, y, side, gray.shape)
        looks.append(judge.check(gray[top:bottom, left:right]).score)
    second = float(np.mean(looks))
    return second if rule["who"] == "judge" else (second + lean) / 2


class Scanner:
    def __init__(self, zip_path, judge, engine_class):
        with zipfile.ZipFile(zip_path) as bundle:
            self.details = json.loads(bundle.read("scan_details.json"))
            # One scanner, or a team whose answers are averaged.
            self.engines = [engine_class(bundle.read(n)) for n in ("scanner.tflite", "scanner_2.tflite") if n in bundle.namelist()]
            self.door = engine_class(bundle.read("scan_doorkeeper.tflite"))
            self.samples = [dict(s, data=bundle.read(s["file"])) for s in self.details.get("samples", [])]
        self.judge = judge
        # The lines were tuned with one exact judge. With any other, rely on the scanner alone.
        same_judge = judge is not None and judge.details.get("version", 1) == self.details["judge_version"]
        self.rule = self.details["rule"] if same_judge else self.details["rule_without_judge"]

    def looks_right(self, prepared):
        """Ask the doorkeeper about nine windows. Most must look like mammogram tissue, not a photo."""
        windows = sample_windows(prepared)
        accepted = sum(float(self.door(window)[0]) <= 0.5 for window in windows)
        return len(windows) > 0 and accepted > len(windows) / 2

    def is_mammogram(self, gray):
        return self.looks_right(prepare_whole(gray))

    def answers(self, picture):
        """What each cell looks like. Every scanner looks twice, once in a mirror, and all answers are averaged."""
        looks = [engine(picture)[0] for engine in self.engines]
        if self.details.get("look_twice"):
            looks += [engine(picture[:, ::-1])[0][:, ::-1] for engine in self.engines]
        return np.mean(looks, axis=0)

    def scan(self, gray):
        """Returns a ScanResult, or None if this does not look like a whole mammogram."""
        started = time.perf_counter()
        prepared = prepare_whole(gray)
        if not self.looks_right(prepared):
            return None
        answers = self.answers(prepared.picture)
        spots = []
        for spot in find_spots(answers, prepared.cells, self.details["mark_line"]):
            score = malignancy(gray, prepared, spot, self.judge, self.rule)
            spots.append(Spot(box_at(prepared, spot[0], spot[1], 144, gray.shape), spot[2], score,
                              score >= self.rule["line"]))
        return ScanResult(spots, time.perf_counter() - started)


def find_scanner_file(folder):
    found = sorted(Path(folder).glob("pinksight_scanner*.zip"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None
