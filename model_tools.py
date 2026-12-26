"""Loads the trained AI and asks it about one picture.

The training notebook gives you one file, pinksight_model.zip. Put it in the same
folder as app.py. Inside it are the AI (model.tflite), its real test results
(details.json) and a few test pictures (samples/).
"""
import json
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from image_tools import prepare_image

HERE = Path(__file__).parent


@dataclass
class Result:
    score: float            # 0 to 1: how strongly the AI leans towards malignant
    threshold: float        # scores at or above this are flagged
    heatmap: np.ndarray     # 7 x 7 map, 0 to 1
    seconds: float

    @property
    def flagged(self):
        return self.score >= self.threshold

    @property
    def label(self):
        return "Likely malignant" if self.flagged else "Likely benign"


class PinkSightModel:
    def __init__(self, zip_path):
        with zipfile.ZipFile(zip_path) as bundle:
            self.details = json.loads(bundle.read("details.json"))
            self.samples = [dict(s, data=bundle.read(s["file"]))
                            for s in self.details.get("samples", [])]
            self.engine = Interpreter(model_content=bundle.read("model.tflite"), num_threads=2)
        self.engine.allocate_tensors()
        self.input = self.engine.get_input_details()[0]
        outputs = self.engine.get_output_details()
        self.score_output = next(o for o in outputs if np.prod(o["shape"]) == 1)
        self.heat_output = next(o for o in outputs if np.prod(o["shape"]) > 1)
        self.threshold = float(self.details["threshold"])
        self.lock = threading.Lock()        # one picture at a time, even with several users

    def check(self, gray):
        """Prepare the picture, run the AI, return a Result."""
        started = time.perf_counter()
        prepared = prepare_image(gray).astype(np.float32)
        batch = np.repeat(prepared[None, ..., None], 3, axis=3)
        with self.lock:
            self.engine.set_tensor(self.input["index"], batch)
            self.engine.invoke()
            score = float(self.engine.get_tensor(self.score_output["index"]).squeeze())
            heat = self.engine.get_tensor(self.heat_output["index"]).squeeze().copy()
        heat = np.maximum(heat, 0)
        if heat.max() > 0:
            heat = heat / heat.max()
        return Result(score, self.threshold, heat, time.perf_counter() - started)


def find_model_file(folder=HERE):
    """Newest pinksight_model*.zip (browsers sometimes add ' (1)' to the name)."""
    found = sorted(Path(folder).glob("pinksight_model*.zip"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None
