"""Loads the trained AI and asks it about one picture.

The training notebook gives you one file, pinksight_model_v2.zip. Put it in the same
folder as app.py. Inside it are the AI (model.tflite), a doorkeeper that refuses
pictures that are not mammograms (doorkeeper.tflite), the real test results
(details.json) and a few test pictures (samples/).

Version 2.1 is a team of networks whose scores are averaged. Each member is a file of its own,
pinksight_part_1_of_10.zip and so on, and pinksight_model_v2_1.zip lists them. Keep them together.

On Windows, the same AIs run on Microsoft's own engine, ONNX Runtime. The usual engine is not
signed by its maker, so Smart App Control in Windows 11 blocks it. The Windows copies of the AIs
are in the folder windows_engine.
"""
import hashlib
import json
import lzma
import os
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from image_tools import prepare_image

HERE = Path(__file__).parent
USE_WINDOWS_ENGINE = os.environ.get("PINKSIGHT_ENGINE", "windows" if sys.platform == "win32" else "usual") == "windows"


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


def windows_copy(data):
    """The Windows copy of one AI. It is named after the original's fingerprint, so the two always belong together."""
    name = hashlib.sha256(data).hexdigest()[:16] + ".onnx.xz"
    for folder in (HERE, Path(os.environ.get("PINKSIGHT_SCANNER_FOLDER", HERE))):
        file = folder / "windows_engine" / name
        if file.exists():
            return lzma.decompress(file.read_bytes())
    raise FileNotFoundError(f"The Windows copy of this AI is missing. PinkSight needs the file windows_engine/{name}.")


class Engine:
    """Runs one packed network on one prepared picture."""

    def __init__(self, data):
        self.lock = threading.Lock()        # one picture at a time, even with several users
        if USE_WINDOWS_ENGINE:
            import onnxruntime
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 2
            run = onnxruntime.InferenceSession(windows_copy(data), options, providers=["CPUExecutionProvider"])
            entry = run.get_inputs()[0]
            self.size = int(entry.shape[1])
            self.ask = lambda batch: run.run(None, {entry.name: batch})
        else:
            from ai_edge_litert.interpreter import Interpreter
            run = Interpreter(model_content=data, num_threads=2)
            run.allocate_tensors()
            entry, outputs = run.get_input_details()[0], run.get_output_details()
            self.size = int(entry["shape"][1])

            def ask(batch):
                run.set_tensor(entry["index"], batch)
                run.invoke()
                return [run.get_tensor(o["index"]).copy() for o in outputs]
            self.ask = ask

    def __call__(self, prepared):
        batch = np.repeat(prepared[None, ..., None], 3, axis=3).astype(np.float32)
        with self.lock:
            return [answer.squeeze() for answer in self.ask(batch)]


class PinkSightModel:
    def __init__(self, zip_path):
        with zipfile.ZipFile(zip_path) as bundle:
            self.details = json.loads(bundle.read("details.json"))
            self.samples = [dict(s, data=bundle.read(s["file"]))
                            for s in self.details.get("samples", [])]
            if "parts" in self.details:                               # a team, one file per member
                self.engines = [Engine(self.read_part(Path(zip_path).parent / name)) for name in self.details["parts"]]
            else:
                self.engines = [Engine(bundle.read("model.tflite"))]
            has_door = "doorkeeper.tflite" in bundle.namelist()      # new in version 2
            self.door = Engine(bundle.read("doorkeeper.tflite")) if has_door else None
        self.threshold = float(self.details["threshold"])
        self.flips = FLIPS if self.details.get("average_flips") else FLIPS[:1]

    @staticmethod
    def read_part(path):
        if not path.exists():
            raise FileNotFoundError(f"One member of the AI team is missing. Put {path.name} in the same folder as app.py.")
        with zipfile.ZipFile(path) as part:
            return part.read("model.tflite")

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
        scores, heats = np.zeros((len(self.engines), len(self.flips))), []
        prepared = {size: prepare_image(gray, size) for size in {e.size for e in self.engines}}
        for member, engine in enumerate(self.engines):
            maps = []
            for step, flip in enumerate(self.flips):
                tell(member * len(self.flips) + step, scores.size)
                picture = prepared[engine.size]
                answers = engine(np.flip(picture, axis=flip) if flip else picture)
                scores[member, step] = next(float(a) for a in answers if a.size == 1)
                heat = next(a for a in answers if a.size > 1)
                maps.append(np.flip(heat, axis=flip) if flip else heat)
            heat = np.maximum(np.mean(maps, axis=0), 0)
            heats.append(heat / heat.max() if heat.max() > 0 else heat)
        if len(heats) > 1:                    # the members' maps differ in size and strength, so bring them together first
            heats = [cv2.resize(heat.astype(np.float32), (10, 10), interpolation=cv2.INTER_LINEAR) for heat in heats]
        heat = np.mean(heats, axis=0)
        if heat.max() > 0:
            heat = heat / heat.max()
        looks = [float(v) for v in scores.mean(axis=0)]       # one score per direction, averaged over the team
        return Result(float(np.mean(looks)), self.threshold, heat, time.perf_counter() - started, looks)


def find_model_file(folder=HERE, version=None):
    """The newest among the pinksight_model*.zip files in the folder, or the newest of one version."""
    def age(path):
        with zipfile.ZipFile(path) as bundle:
            details = json.loads(bundle.read("details.json"))
        return details.get("version", 1), details.get("created", ""), path.stat().st_mtime
    files = Path(folder).glob("pinksight_model*.zip")
    return max((f for f in files if version is None or age(f)[0] == version), key=age, default=None)
