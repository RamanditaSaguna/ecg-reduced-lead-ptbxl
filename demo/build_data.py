"""Builds the demo's data files from the thesis results (no model is run here).

  python build_data.py --results <path to the repository's results folder>

Writes data/config.json (copy of results/step7/config.json), data/records.json (the 20 demo records and why each was
chosen) and data/data.js (everything the page needs in saved mode: signals, saved step 8 answers, thresholds, labels).

Record rule, fixed before any signal was read: fold 10 records with exactly one true superclass. For each class, in
ascending ecg_id order, the first record that is
  a: exactly right on all 5 decisions for both 12 leads (seed 1) and I+II+V2 (seed 1)
  b: exactly right for 12 leads, not for I+II+V2
  c: wrong for both
  d: exactly right for I+II+V2, not for 12 leads
"Exactly right" = every class decision (probability >= fold 9 threshold) equals the true label.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(HERE.parent / "results"))
RES = Path(ap.parse_args().results)
S8 = RES / "step8"
(HERE / "data").mkdir(exist_ok=True)
shutil.copyfile(RES / "step7" / "config.json", HERE / "data" / "config.json")

import demo_core as dc  # noqa: E402  (reads data/config.json)

CASES = {"a": "12 lead dan I+II+V2 sama-sama tepat",
         "b": "12 lead tepat, I+II+V2 keliru",
         "c": "12 lead dan I+II+V2 sama-sama keliru",
         "d": "I+II+V2 tepat, 12 lead keliru"}
NAMES = {"12leads": "12 lead", "6limb": "6 limb lead", "I_II_V2": "I+II+V2", "I_II_V1": "I+II+V1", "I_II": "I+II"}

ids = np.load(S8 / "fold10_ecg_ids.npy")
Y = np.load(S8 / "fold10_labels.npy").astype(int)
TH = json.loads((S8 / "thresholds_fold9.json").read_text())
P = {s: np.load(S8 / "test_preds" / f"{s}_seed{dc.SEED}.npy") for s in dc.SETS}
th = {s: TH[f"{s}_seed{dc.SEED}"] for s in dc.SETS}


def exact(s):
    return ((P[s] >= np.array(th[s])).astype(int) == Y).all(1)


ok12, okR = exact("12leads"), exact("I_II_V2")
rule = {"a": ok12 & okR, "b": ok12 & ~okR, "c": ~ok12 & ~okR, "d": ~ok12 & okR}
single = Y.sum(1) == 1
order = np.argsort(ids)
chosen = []
for c, cname in enumerate(dc.CL):
    for case in "abcd":
        hit = [i for i in order if single[i] and Y[i, c] == 1 and rule[case][i]]
        chosen.append({"ecg_id": int(ids[hit[0]]) if hit else None, "row": int(hit[0]) if hit else None,
                       "class": cname, "case": case, "pool": len(hit)})

# Book numbers shown on the page: macro-AUC per lead set, mean of 5 seeds (Tabel 4.3), read from per_set.csv.
with open(S8 / "per_set.csv", newline="") as f:
    rows = list(csv.reader(f))
col = rows[0].index("macro_auc")
book = {r[0]: float(r[col]) for r in rows[3:]}

records = []
for ch in chosen:
    if ch["ecg_id"] is None:
        records.append({**ch, "missing": True})
        continue
    sig = dc.read_signal(ch["ecg_id"])
    i = ch["row"]
    records.append({**ch, "truth": Y[i].tolist(),
                    "signal": [[round(float(v), 3) for v in sig[:, k]] for k in range(12)],
                    "saved": {s: [float(v) for v in P[s][i]] for s in dc.SETS}})

meta = {"classes": dc.CL, "leads": dc.LEADS, "seed": dc.SEED, "cases": CASES,
        "sets": [{"key": s, "name": NAMES.get(s, s), "leads": [dc.LEADS[k] for k in dc.SETS[s]]} for s in dc.SETS],
        "thresholds": th, "book_macro_auc": {s: round(book[s], 4) for s in dc.SETS},
        "fold10_records": int(len(ids)), "records": records}
(HERE / "data" / "records.json").write_text(json.dumps(
    [{k: r[k] for k in ("ecg_id", "class", "case", "pool")} for r in records], indent=1))
(HERE / "data" / "data.js").write_text("window.DEMO = " + json.dumps(meta, separators=(",", ":")) + ";\n")
print("records", [(r["class"], r["case"], r["ecg_id"]) for r in records])
print("written data/config.json, data/records.json, data/data.js")
