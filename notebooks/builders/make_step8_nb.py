# Builds step8_fold10.ipynb: fold 10 is opened here, once. Rules: DESIGN.md, frozen rules 1-8.
import json
import sys

out = sys.argv[1]
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.splitlines(True)}

cells = [
md("""# Step 8: open fold 10, once
Nothing is trained or tuned here. Every rule comes from DESIGN.md, frozen on 31 Oct 2026.

Order of work:
1. Check all 85 models are on Drive.
2. Prove the models still give the saved fold 9 answers. Fold 10 stays closed until this passes.
3. Choose each threshold on fold 9.
4. Open fold 10, predict, save.
5. Score each model, then bootstrap whole patients.
"""),
code("""# Connect Google Drive. Step 7 saved the models there.
from google.colab import drive
drive.mount('/content/drive')
import os
ROOT = '/content/drive/MyDrive/ECG-Thesis-v2'
IN = f'{ROOT}/step7'
OUT = f'{ROOT}/step8'
os.makedirs(f'{OUT}/test_preds', exist_ok=True)
def say(*a):
    text = ' '.join(str(x) for x in a)
    print(text, flush=True)
    with open(f'{OUT}/step8_log.txt', 'a') as f:
        f.write(text + '\\n')
say('started')
"""),
code("""!pip -q install wfdb
"""),
code("""# Download the 100 Hz signals from PhysioNet's AWS copy and check every file's SHA256.
import hashlib, urllib.request, concurrent.futures as cf, time
BASE = 'https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3'
RAW = '/content/ptbxl'
os.makedirs(RAW, exist_ok=True)
sums = urllib.request.urlopen(f'{BASE}/SHA256SUMS.txt', timeout=120).read().decode().split('\\n')
want = {}
for line in sums:
    if line.strip():
        h, name = line.split(maxsplit=1)
        if name in ('ptbxl_database.csv', 'scp_statements.csv') or (name.startswith('records100/') and name.endswith(('.dat', '.hea'))):
            want[name] = h
def get(name):
    path = f'{RAW}/{name}'
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(f'{BASE}/{name}', timeout=60).read()
            if hashlib.sha256(data).hexdigest() != want[name]:
                raise ValueError('fingerprint mismatch')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, 'wb').write(data)
            return True
        except Exception as e:
            last = e
            time.sleep(1 + attempt)
    say('FAILED', name, last)
    return False
t = time.time()
with cf.ThreadPoolExecutor(32) as pool:
    ok = list(pool.map(get, list(want)))
say('files wanted', len(want), 'verified', sum(ok), 'failed', len(ok) - sum(ok), 'seconds', round(time.time() - t))
assert all(ok), 'some files failed'
"""),
code("""# Setup, and check 1: all 85 models are there.
import ast, json, numpy as np, pandas as pd, wfdb, tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score

@tf.keras.utils.register_keras_serializable('thesis')
class OneCycle(tf.keras.optimizers.schedules.LearningRateSchedule):
    # Only here so the saved models can load. No training happens in this notebook.
    def __init__(self, top, steps):
        self.top, self.steps = top, float(steps)
    def __call__(self, step):
        return self.top
    def get_config(self):
        return {'top': self.top, 'steps': self.steps}

cfg = json.load(open(f'{IN}/config.json'))
mu, sd, CL, LEADS = cfg['mu'], cfg['sd'], cfg['classes'], cfg['leads']
def pick(*names):
    return [LEADS.index(n) for n in names]
SETS = {'12leads': pick(*LEADS),
        '6limb': pick('I', 'II', 'III', 'aVR', 'aVL', 'aVF'),
        'I_II_V2': pick('I', 'II', 'V2'),
        'I_II_V1': pick('I', 'II', 'V1'),
        'I_II': pick('I', 'II')}
for n in LEADS:
    SETS[n] = pick(n)
SEEDS = [1, 2, 3, 4, 5]
RUNS = [dict(name=f'{s}_seed{seed}', leads=s, seed=seed) for seed in SEEDS for s in SETS]
missing = [r['name'] for r in RUNS if not os.path.exists(f'{IN}/models/{r["name"]}.keras')]
say('models expected', len(RUNS), 'missing', len(missing))
assert not missing, missing
WIN = 250
def predict(m, Xv):
    # Same rule as training: half-overlapping 2.5 s segments, keep the highest value per class.
    parts = [m.predict(Xv[:, s:s + WIN], batch_size=1024, verbose=0) for s in range(0, 1000 - WIN + 1, WIN // 2)]
    return np.max(parts, axis=0)
"""),
code("""# Read the label table. No signal of fold 10 is read in this cell.
df = pd.read_csv(f'{RAW}/ptbxl_database.csv', index_col='ecg_id')
scp = pd.read_csv(f'{RAW}/scp_statements.csv', index_col=0)
diag = scp[scp.diagnostic == 1]
codes = df.scp_codes.apply(ast.literal_eval)
sup = codes.apply(lambda c: {diag.loc[k, 'diagnostic_class'] for k in c if k in diag.index})
keep = sup.str.len() > 0
df, sup, codes = df[keep], sup[keep], codes[keep]
Y = np.array([[c in s for c in CL] for s in sup], dtype='float32')

# Patient separation: no person in fold 10 may appear in the training folds or in fold 9.
p_tr = set(df.patient_id[df.strat_fold <= 8])
p_va = set(df.patient_id[df.strat_fold == 9])
p_te = set(df.patient_id[df.strat_fold == 10])
say('patients shared: train-test', len(p_tr & p_te), 'val-test', len(p_va & p_te), 'train-val', len(p_tr & p_va))
assert not (p_tr & p_te) and not (p_va & p_te) and not (p_tr & p_va)
def read(mask):
    x = np.stack([wfdb.rdsamp(f'{RAW}/{f}')[0] for f in df.filename_lr[mask]]).astype('float32')
    return (x - mu) / sd   # the scaling saved in step 7, from folds 1-8 only
va = (df.strat_fold == 9).values
te = (df.strat_fold == 10).values
Yva, Yte = Y[va], Y[te]
assert np.array_equal(df.index.values[va], np.load(f'{IN}/fold9_ecg_ids.npy'))
assert np.array_equal(Yva, np.load(f'{IN}/fold9_labels.npy'))
Xva = read(va)
say('fold 9 read', Xva.shape, '| fold 10 signals read: no')
"""),
code("""# Check 2: three models, reloaded, must repeat the fold 9 answers saved in step 7.
# If this fails the notebook stops here and fold 10 stays closed.
for name in ['12leads_seed1', 'V2_seed3', 'V6_seed5']:
    m = tf.keras.models.load_model(f'{IN}/models/{name}.keras', compile=False)
    r = next(x for x in RUNS if x['name'] == name)
    p = predict(m, Xva[:, :, SETS[r['leads']]])
    worst = float(np.abs(p - np.load(f'{IN}/val_preds/{name}.npy')).max())
    say('repeat check', name, 'largest difference', worst)
    assert worst < 1e-3, name
    tf.keras.backend.clear_session()

# Thresholds, fold 9 only: for each model and class, the value with the highest F1.
def best_threshold(y, p):
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    fp = np.cumsum(1 - y[order])
    f1 = 2 * tp / (tp + fp + y.sum())
    return float(p[order][int(np.argmax(f1))])
TH = {r['name']: [best_threshold(Yva[:, c], np.load(f'{IN}/val_preds/{r["name"]}.npy')[:, c]) for c in range(5)]
      for r in RUNS}
json.dump(TH, open(f'{OUT}/thresholds_fold9.json', 'w'), indent=1)
say('thresholds saved before fold 10 was read')
del Xva
"""),
code("""# FOLD 10 IS OPENED HERE. This cell writes a dated line first, and is the only place its signals are read.
assert all(len(TH[r['name']]) == 5 for r in RUNS)
say('OPENING FOLD 10', time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()))
Xte = read(te)
np.save(f'{OUT}/fold10_labels.npy', Yte)
np.save(f'{OUT}/fold10_ecg_ids.npy', df.index.values[te])
np.save(f'{OUT}/fold10_patient_ids.npy', df.patient_id.values[te])
say('fold 10', Xte.shape, 'patients', len(p_te), 'positives', dict(zip(CL, Yte.sum(0).astype(int).tolist())))
for r in RUNS:
    path = f'{OUT}/test_preds/{r["name"]}.npy'
    if os.path.exists(path):
        continue   # a rerun reuses saved answers and never predicts twice
    m = tf.keras.models.load_model(f'{IN}/models/{r["name"]}.keras', compile=False)
    np.save(path, predict(m, Xte[:, :, SETS[r['leads']]]).astype('float32'))
    tf.keras.backend.clear_session()
say('fold 10 predictions saved', len(RUNS))
"""),
code("""# Score each model alone (rule 1, no ensembling).
P = {r['name']: np.load(f'{OUT}/test_preds/{r["name"]}.npy') for r in RUNS}
rows = []
for r in RUNS:
    p = P[r['name']]
    auc = [float(roc_auc_score(Yte[:, c], p[:, c])) for c in range(5)]
    f1 = [float(f1_score(Yte[:, c], p[:, c] >= TH[r['name']][c])) for c in range(5)]
    rows.append({'run': r['name'], 'leads': r['leads'], 'seed': r['seed'], 'macro_auc': float(np.mean(auc)),
                 'macro_f1': float(np.mean(f1)), **{f'auc_{c}': x for c, x in zip(CL, auc)},
                 **{f'f1_{c}': x for c, x in zip(CL, f1)}})
per_model = pd.DataFrame(rows)
per_model.to_csv(f'{OUT}/per_model.csv', index=False)
cols = ['macro_auc', 'macro_f1'] + [f'auc_{c}' for c in CL] + [f'f1_{c}' for c in CL]
per_set = per_model.groupby('leads', sort=False)[cols].agg(['mean', 'std'])
per_set.to_csv(f'{OUT}/per_set.csv')
say(per_set[['macro_auc']].round(4).to_string())
"""),
code("""# Bootstrap of whole patients, 10,000 iterations (rules 5 and 6).
# Each draw gives every record a weight: how many times its patient was drawn.
# The same draws are used for all lead sets, so each difference is paired.
B = 10000
rng = np.random.default_rng(2026)
pid = df.patient_id.values[te]
uniq, inv = np.unique(pid, return_inverse=True)
W = []
while len(W) < B:
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))
    w = counts[inv].astype('float32')
    # Redraw any sample that has no positive record for some class.
    if ((w[:, None] * Yte).sum(0) > 0).all():
        W.append(w)
W = np.stack(W)
say('bootstrap weights', W.shape)

def weighted_auc(y, p, W):
    # AUC = the chance that a positive scores above a negative, counting each record by its weight.
    # Records with the same score are grouped, and a tie counts as half.
    order = np.argsort(p)
    y, p = y[order].astype('float64'), p[order]
    starts = np.r_[0, np.nonzero(np.diff(p))[0] + 1]
    w = W[:, order].astype('float64')
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1 - y), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))

# Proof: on the first 3 draws this must give the same number as scikit-learn with the same weights.
got = weighted_auc(Yte[:, 1], P['12leads_seed1'][:, 1], W[:3])
ref = [roc_auc_score(Yte[:, 1], P['12leads_seed1'][:, 1], sample_weight=w) for w in W[:3]]
say('auc check', got.tolist(), ref)
assert np.allclose(got, ref, atol=1e-6)

# For each lead set: macro-AUC in each draw, averaged over the 5 seeds. Per-class values too.
t = time.time()
BOOT = {}
for s in SETS:
    per_class = np.mean([[weighted_auc(Yte[:, c], P[f'{s}_seed{seed}'][:, c], W) for c in range(5)]
                         for seed in SEEDS], axis=0)   # classes x draws
    BOOT[s] = {'macro': per_class.mean(0), **{c: per_class[i] for i, c in enumerate(CL)}}
    say('bootstrapped', s, round(time.time() - t), 'seconds')
np.savez_compressed(f'{OUT}/bootstrap.npz', **{f'{s}__{k}': v for s, d in BOOT.items() for k, v in d.items()})

# Confidence intervals, and differences against 12 leads.
ALPHA = 0.05 / 16   # Bonferroni over 16 comparisons
rows, diffs = [], []
for s in SETS:
    for k in ['macro'] + CL:
        b = BOOT[s][k]
        rows.append({'leads': s, 'metric': k, 'ci95_low': float(np.percentile(b, 2.5)), 'ci95_high': float(np.percentile(b, 97.5))})
        if s != '12leads':
            d = b - BOOT['12leads'][k]
            low, high = np.percentile(d, [50 * ALPHA, 100 - 50 * ALPHA])
            diffs.append({'leads': s, 'metric': k, 'diff_mean': float(d.mean()), 'ci9969_low': float(low), 'ci9969_high': float(high),
                          'excludes_zero': bool(low > 0 or high < 0)})
pd.DataFrame(rows).to_csv(f'{OUT}/ci95.csv', index=False)
diff = pd.DataFrame(diffs)
diff.to_csv(f'{OUT}/diff_vs_12leads.csv', index=False)
say(diff[diff.metric == 'macro'].round(4).to_string())
"""),
code("""# External check 2: does MI location agree with cardiology?
# Positive = records with a subclass of inferior or anterior MI. Negative = NORM with no MI label.
# Score = the model's MI output. Mean over the 5 seeds, single-lead models only.
sub = codes[te].apply(lambda c: {diag.loc[k, 'diagnostic_subclass'] for k in c if k in diag.index})
imi = sub.apply(lambda s: 'IMI' in s).values
ami = sub.apply(lambda s: 'AMI' in s).values
norm_only = (Yte[:, 0] == 1) & (Yte[:, 1] == 0)
rows = []
for n in LEADS:
    a, b = [], []
    for seed in SEEDS:
        p = P[f'{n}_seed{seed}'][:, 1]
        a.append(roc_auc_score(imi[imi | norm_only], p[imi | norm_only]))
        b.append(roc_auc_score(ami[ami | norm_only], p[ami | norm_only]))
    rows.append({'lead': n, 'IMI_vs_NORM': float(np.mean(a)), 'AMI_vs_NORM': float(np.mean(b))})
mi = pd.DataFrame(rows)
mi.to_csv(f'{OUT}/mi_location.csv', index=False)
say('records IMI', int(imi.sum()), 'AMI', int(ami.sum()), 'NORM only', int(norm_only.sum()))
say(mi.round(4).to_string())
say('ALL DONE')
"""),
code("""# Write what is on Drive to disk, then switch the runtime off so it stops using compute units.
say('shutting down')
drive.flush_and_unmount()
from google.colab import runtime
runtime.unassign()
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "name": "step8_fold10.ipynb"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
