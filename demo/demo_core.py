"""Shared code for the demo: lead sets, record reading, scaling and the 7-window prediction.
Every rule here is copied from notebooks/builders/make_step8_nb.py (the code that produced the book's fold 10 results):
  - lead sets: the SETS dict, lead order from config.json
  - scaling: (x - mu) / sd, mu and sd from config.json (folds 1-8 only)
  - prediction: 2.5 s windows (250 samples) starting at 0, 125, ..., 750 (7 windows), highest value per class
  - decision: probability >= threshold from fold 9 (thresholds_fold9.json), as in the F1 line of step 8
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODELS = HERE / "models"
RECORDS = HERE / "records"
SEED = 1                      # fixed rule: seed 1 for every lead set (first seed of the frozen order, not chosen by score)
WIN = 250

CONFIG = json.loads((DATA / "config.json").read_text())
MU, SD, CL, LEADS = CONFIG["mu"], CONFIG["sd"], CONFIG["classes"], CONFIG["leads"]


def pick(*names):
    return [LEADS.index(n) for n in names]


SETS = {"12leads": pick(*LEADS),
        "6limb": pick("I", "II", "III", "aVR", "aVL", "aVF"),
        "I_II_V2": pick("I", "II", "V2"),
        "I_II_V1": pick("I", "II", "V1"),
        "I_II": pick("I", "II")}
for _n in LEADS:
    SETS[_n] = pick(_n)


def record_path(ecg_id):
    return RECORDS / "records100" / f"{ecg_id // 1000 * 1000:05d}" / f"{ecg_id:05d}_lr"


def read_signal(ecg_id):
    """Raw signal in mV, shape (1000, 12), lead order checked against config.json."""
    import wfdb
    sig, meta = wfdb.rdsamp(str(record_path(ecg_id)))
    # same check as step 7: the files write aVR/aVL/aVF as AVR/AVL/AVF, so compare in upper case
    assert [n.upper() for n in meta["sig_name"]] == [n.upper() for n in LEADS], meta["sig_name"]
    assert sig.shape == (1000, 12) and meta["fs"] == 100
    return sig.astype("float32")


def scale(sig):
    return (sig - MU) / SD


def predict(model, x_scaled):
    """x_scaled: (1000, n_leads). Same rule as step 8: 7 half-overlapping windows, highest value per class."""
    # The 7 windows go through the model as one batch of 7 (step 8 sent each window position as one batch over all
    # records); each window is still scored on its own, in inference mode, and the maximum is taken per class.
    windows = np.stack([x_scaled[s:s + WIN] for s in range(0, 1000 - WIN + 1, WIN // 2)])
    parts = model(windows, training=False).numpy()
    return parts.max(axis=0)


def load_models():
    import tensorflow as tf

    @tf.keras.utils.register_keras_serializable("thesis")
    class OneCycle(tf.keras.optimizers.schedules.LearningRateSchedule):
        # Only here so the saved models can load (same as step 8). No training happens in the demo.
        def __init__(self, top, steps):
            self.top, self.steps = top, float(steps)

        def __call__(self, step):
            return self.top

        def get_config(self):
            return {"top": self.top, "steps": self.steps}

    return {s: tf.keras.models.load_model(MODELS / f"{s}_seed{SEED}.keras", compile=False) for s in SETS}
