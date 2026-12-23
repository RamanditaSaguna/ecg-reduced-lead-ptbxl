"""Builds colab/rerun_seed1.ipynb: the one-seed re-run check (decision rule set before the run, 15 Nov 2026).
12 leads, seed 1, folds 1-8 for training, scored on fold 9 at epoch 30. Saved value 0.9232; the claim holds inside 0.9192-0.9272.
The download, data, model and training code are copied unchanged from colab/step7_train.ipynb (cells 3, 4, 5 and the
training loop of cell 6). Differences, all on purpose: nothing is written to Drive (say() only prints; config and
fold-9 files are not saved), only the run 12leads_seed1 is trained, and no model is saved. Fold 10 is removed on the
first line after reading, as in step 7. Run: python3 colab/make_rerun_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = json.load(open(HERE / "step7_train.ipynb"))["cells"]
s3, s4, s5, s6 = ("".join(src[i]["source"]) for i in (3, 4, 5, 6))

# cell 4 without its three Drive writes (config.json, fold9 ids, fold9 labels)
cut = s4.index("json.dump({'mu'")
end = s4.index("say('global mean'")
s4 = s4[:cut] + "import os\nOUT = None   # re-run: nothing is saved\n" + s4[end:]
s4 += "\nsay('saved in step 7: mu -0.000825254712253809 sd 0.23222270607948303 (results/config.json)')\n"

# training loop of cell 6 for one run, without saving anything (the per-epoch CSV write becomes a printed line)
loop_start = s6.index("        tf.keras.utils.set_random_seed(r['seed'])")
loop_end = s6.index("        # The last epoch is kept, whatever its score.")
body = s6[loop_start:loop_end]
helpers = s6[s6.index("def pick(*names):"):s6.index("# One full round")]
pred = s6[s6.index("def predict(m, Xv):"):s6.index("def save_model(m, name):")]

train = (helpers + "EPOCHS, BATCH, WIN = 30, 128, 250   # 250 samples at 100 Hz = 2.5 s\n\n" + pred +
         "rows = []\n"
         "for r in [dict(name='12leads_seed1', leads='12leads', seed=1)]:\n" +
         body.replace("            pd.DataFrame(rows).to_csv(CSV, index=False)\n",
                      "            say('epoch', e, 'macro-AUC fold 9', rows[-1]['macro_auc'], '| minutes', rows[-1]['minutes'])\n") +
         "last = rows[-1]\n"
         "say('RESULT 12leads seed 1, fold 9, epoch 30: macro-AUC', last['macro_auc'], '| per class', {c: last[c] for c in CL})\n"
         "say('saved value 0.9232, band 0.9192-0.9272 ->', 'INSIDE' if 0.9192 <= last['macro_auc'] <= 0.9272 else 'OUTSIDE')\n"
         "say('fold 10 loaded: no (removed by df[df.strat_fold <= 9] before any signal was read)')\n")

cells = [
 ("markdown", "# Re-run check: one seed from a blank runtime\n"
  "12 leads, seed 1, folds 1-8, scored on fold 9 at epoch 30. Saved value 0.9232; the claim holds inside 0.9192-0.9272.\n"
  "Code copied unchanged from step 7. Nothing is written to Drive. Fold 10 is never loaded."),
 ("code", "import os, time\ndef say(*a):\n    print(' '.join(str(x) for x in a), flush=True)\nsay('started')"),
 ("code", "!pip -q install wfdb"),
 ("code", s3),
 ("code", s4),
 ("code", s5),
 ("code", train),
]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})}
                for t, s in cells]}
json.dump(nb, open(HERE / "rerun_seed1.ipynb", "w"), indent=1)
print("written", HERE / "rerun_seed1.ipynb", len(cells), "cells")
