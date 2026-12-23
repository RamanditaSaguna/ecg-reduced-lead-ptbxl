"""Live check: the models on this computer must repeat the saved step 8 answers.

For every demo record and every one of the 17 lead sets, the live probabilities are compared with the saved fold 10
predictions (results/step8/test_preds/<set>_seed1.npy, carried in data/data.js). Rule fixed before building:
the largest absolute difference must be below 0.001 for EVERY pair, otherwise live mode is not used at all.
Also counted: decisions (20 x 17 x 5 = 1,700) where live and saved fall on different sides of the threshold; for those
the page shows the saved decision and says so.

  python check_live.py        (also run by server.py at start)
Writes data/check_result.json and data/check_result.js (the page shows it).
"""
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 0.001
NEEDED_TF = "2.21.0"


def load_demo():
    txt = (HERE / "data" / "data.js").read_text()
    return json.loads(txt[txt.index("{"):txt.rstrip().rstrip(";").rindex("}") + 1])


def write_result(res):
    (HERE / "data" / "check_result.json").write_text(json.dumps(res, indent=1))
    (HERE / "data" / "check_result.js").write_text("window.CHECK = " + json.dumps(res) + ";\n")


def run_check(progress=print):
    t0 = time.time()
    # "python" is stored with the home folder shortened to ~, so no user folder name is saved
    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.executable.replace(str(Path.home()), "~", 1), "python_version": platform.python_version(),
           "tensorflow": None, "limit": LIMIT, "pairs": 0, "worst": None, "passed": False, "reason": "", "seconds": None,
           "decisions": 0, "flips": [], "per_pair": []}
    try:
        import tensorflow as tf
        res["tensorflow"] = tf.__version__
    except Exception as e:  # TensorFlow missing or broken
        res["reason"] = f"TensorFlow tidak dapat dimuat: {e.__class__.__name__}"
        res["seconds"] = round(time.time() - t0, 1)
        write_result(res)
        return res, None
    if res["tensorflow"] != NEEDED_TF:
        res["reason"] = f"TensorFlow {res['tensorflow']}, bukan {NEEDED_TF} (versi pelatihan)"
        res["seconds"] = round(time.time() - t0, 1)
        write_result(res)
        return res, None
    import numpy as np
    import demo_core as dc
    demo = load_demo()
    # The 17 seed 1 models are not in the repository (Drive ECG-Thesis-v2/step7/models): say so plainly if missing.
    missing = [s for s in dc.SETS if not (dc.MODELS / f"{s}_seed{dc.SEED}.keras").exists()]
    if missing:
        res["reason"] = f"{len(missing)} dari {len(dc.SETS)} model seed {dc.SEED} tidak ada di folder models/"
        res["seconds"] = round(time.time() - t0, 1)
        write_result(res)
        return res, None
    models = dc.load_models()
    progress(f"models loaded: {len(models)}")
    worst = (-1.0, None, None)
    for r in demo["records"]:
        if r.get("missing"):
            continue
        x = dc.scale(dc.read_signal(r["ecg_id"]))
        for s, idx in dc.SETS.items():
            live = dc.predict(models[s], x[:, idx])
            saved = np.array(r["saved"][s])
            d = float(np.abs(live - saved).max())
            res["per_pair"].append({"ecg_id": r["ecg_id"], "set": s, "max_abs_diff": d})
            # Decision check (rule fixed on review): live and saved must fall on the same side of the fold 9 threshold.
            th = np.array(demo["thresholds"][s])
            for c in np.flatnonzero((live >= th) != (saved >= th)):
                res["flips"].append({"ecg_id": r["ecg_id"], "set": s, "class": demo["classes"][c], "class_index": int(c),
                                     "live": float(live[c]), "saved": float(saved[c]), "threshold": float(th[c])})
            res["decisions"] += len(th)
            if d > worst[0]:
                worst = (d, r["ecg_id"], s)
        progress(f"record {r['ecg_id']} done")
    res["pairs"] = len(res["per_pair"])
    res["worst"] = {"max_abs_diff": worst[0], "ecg_id": worst[1], "set": worst[2]}
    res["passed"] = worst[0] < LIMIT
    res["reason"] = "" if res["passed"] else f"selisih {worst[0]:.5f} pada ecg_id {worst[1]}, set {worst[2]} (batas {LIMIT})"
    res["seconds"] = round(time.time() - t0, 1)
    write_result(res)
    return res, (models if res["passed"] else None)


if __name__ == "__main__":
    res, _ = run_check()
    print("python", res["python"], "| tensorflow", res["tensorflow"])
    print("pairs", res["pairs"], "| worst", res["worst"], "| limit", LIMIT, "| PASSED" if res["passed"] else "| FAILED " + res["reason"])
    print("decisions", res["decisions"], "| live and saved on different sides of the threshold:", len(res["flips"]), res["flips"])
    print("seconds", res["seconds"])
