"""Loads the trained AI and asks it about one picture.

The training notebook gives you one file, pinksight_model_v2.zip. Put it in the same
folder as app.py. Inside it are the AI (model.tflite), a doorkeeper that refuses
pictures that are not mammograms (doorkeeper.tflite), the real test results
(details.json) and a few test pictures (samples/).
"""
import json
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from image_tools import prepare_image

HERE = Path(__file__).parent


FLIPS = [(), (1,), (0,), (0, 1)]      # as it is, sideways, upside down, both


@dataclass
class Result:
    score: float            # 0 to 1: how strongly the AI leans towards malignant
    threshold: float        # scores at or above this are flagged
    heatmap: np.ndarray     # small map, 0 to 1
    seconds: float
    looks: list = field(default_factory=list)       # the score from each direction, before averaging

    @property
    def flagged(self):
        return self.score >= self.threshold

    @property
    def borderline(self):
        """True when the looks disagree: some are above the line and some are below it."""
        return 0 < self.looks_above < len(self.looks)

    @property
    def looks_above(self):
        return sum(look >= self.threshold for look in self.looks)

    @property
    def doubt(self):
        return (f"PinkSight looked at this spot from {len(self.looks)} directions, and they do not agree: {self.looks_above} "
                f"said malignant and {len(self.looks) - self.looks_above} said benign. Treat it as unclear and look again.")

    @property
    def label(self):
        return "Likely malignant" if self.flagged else "Likely benign"


def score_words(score, line):
    """The score and the flagging line out of 100, as text. A score very close to the line gets
    decimals, so the page never shows "18" as benign next to "18 or more is malignant"."""
    for decimals in range(4):
        shown, shown_line = f"{score * 100:.{decimals}f}", f"{line * 100:.{decimals}f}"
        if (float(shown) >= float(shown_line)) == (score >= line):
            break
    return shown, shown_line


class Engine:
    """Runs one packed network on one prepared picture."""

    def __init__(self, data):
        self.run = Interpreter(model_content=data, num_threads=2)
        self.run.allocate_tensors()
        self.input = self.run.get_input_details()[0]
        self.outputs = self.run.get_output_details()
        self.size = int(self.input["shape"][1])
        self.lock = threading.Lock()        # one picture at a time, even with several users

    def __call__(self, prepared):
        batch = np.repeat(prepared[None, ..., None], 3, axis=3).astype(np.float32)
        with self.lock:
            self.run.set_tensor(self.input["index"], batch)
            self.run.invoke()
            return [self.run.get_tensor(o["index"]).squeeze().copy() for o in self.outputs]


class PinkSightModel:
    def __init__(self, zip_path):
        with zipfile.ZipFile(zip_path) as bundle:
            self.details = json.loads(bundle.read("details.json"))
            self.samples = [dict(s, data=bundle.read(s["file"]))
                            for s in self.details.get("samples", [])]
            self.engine = Engine(bundle.read("model.tflite"))
            has_door = "doorkeeper.tflite" in bundle.namelist()      # new in version 2
            self.door = Engine(bundle.read("doorkeeper.tflite")) if has_door else None
        self.threshold = float(self.details["threshold"])
        self.flips = FLIPS if self.details.get("average_flips") else FLIPS[:1]

    def is_mammogram(self, gray):
        """Ask the doorkeeper. Version 1 models have none, so they accept everything."""
        if self.door is None:
            return True
        first, second = [float(v) for v in self.door(prepare_image(gray, self.door.size))]
        photo_like, strangeness = (first, second) if self.details["doorkeeper"]["photo_first"] else (second, first)
        return photo_like <= 0.5 and strangeness <= 1.0

    def check(self, gray, tell=lambda step, of: None):
        """Prepare the picture, show it to the AI in each direction, average the answers.
        'tell' hears how far it is, for the progress bar."""
        started = time.perf_counter()
        prepared = prepare_image(gray, self.engine.size)
        scores, heats = [], []
        for step, flip in enumerate(self.flips):
            tell(step, len(self.flips))
            answers = self.engine(np.flip(prepared, axis=flip) if flip else prepared)
            scores.append(next(float(a) for a in answers if a.size == 1))
            heat = next(a for a in answers if a.size > 1)
            heats.append(np.flip(heat, axis=flip) if flip else heat)
        heat = np.maximum(np.mean(heats, axis=0), 0)
        if heat.max() > 0:
            heat = heat / heat.max()
        return Result(float(np.mean(scores)), self.threshold, heat, time.perf_counter() - started, scores)


def find_model_file(folder=HERE):
    """The newest version among the pinksight_model*.zip files in the folder."""
    def age(path):
        with zipfile.ZipFile(path) as bundle:
            details = json.loads(bundle.read("details.json"))
        return details.get("version", 1), details.get("created", ""), path.stat().st_mtime
    return max(Path(folder).glob("pinksight_model*.zip"), key=age, default=None)
