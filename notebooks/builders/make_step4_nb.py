# Builds step4_tests.ipynb. Fold 10 is never loaded by this notebook.
import json
import sys

out = sys.argv[1]
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.splitlines(True)}

cells = [
md("""# Step 4 tests, before the plan is frozen
These numbers are for design decisions only. They do NOT go in the thesis as results.

- Data: PTB-XL 1.0.3, 100 Hz, official folds. Train = folds 1-8. Score = fold 9.
- Fold 10 (official test set) is removed right after reading and never loaded.
- Results go to Drive after every epoch. A rerun skips finished runs.

Questions:
- A. Why did the pilot's shuffled-label control give HYP 0.739?
- B. Global scaling or per-record scaling?
- C. Does the benchmark setup (2.5 s windows) reach the expected level, compared with full 10 s?
- D. How many epochs?
"""),
code("""# Connect Google Drive so results survive if Colab disconnects.
from google.colab import drive
drive.mount('/content/drive')
import os
OUT = '/content/drive/MyDrive/ECG-Thesis-v2/step4'
os.makedirs(OUT, exist_ok=True)
LOG = open(f'{OUT}/step4_log.txt', 'a', buffering=1)
def say(*a):
    text = ' '.join(str(x) for x in a)
    print(text, flush=True)
    LOG.write(text + '\\n')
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
code("""# Load labels. Fold 10 is removed on the very first line after reading.
import ast, json, numpy as np, pandas as pd, wfdb, tensorflow as tf
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
say('tensorflow', tf.__version__, 'gpu', tf.config.list_physical_devices('GPU'))
df = pd.read_csv(f'{RAW}/ptbxl_database.csv', index_col='ecg_id')
scp = pd.read_csv(f'{RAW}/scp_statements.csv', index_col=0)
df = df[df.strat_fold <= 9]
diag = scp[scp.diagnostic == 1]
codes = df.scp_codes.apply(ast.literal_eval)
CL = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
sup = codes.apply(lambda c: {diag.loc[k, 'diagnostic_class'] for k in c if k in diag.index})
keep = sup.str.len() > 0
say('folds 1-9 records', len(df), 'with no diagnostic statement', int((~keep).sum()))
df, sup = df[keep], sup[keep]
Y = np.array([[c in s for c in CL] for s in sup], dtype='float32')
t = time.time()
RAWX = np.stack([wfdb.rdsamp(f'{RAW}/{f}')[0] for f in df.filename_lr]).astype('float32')
say('loaded', RAWX.shape, 'seconds', round(time.time() - t), '| fold 10 loaded: no')
tr = df.strat_fold.values <= 8
va = df.strat_fold.values == 9
say('train', int(tr.sum()), 'val', int(va.sum()), 'positives in train', dict(zip(CL, Y[tr].sum(0).astype(int).tolist())))
"""),
code("""# Test with no model at all: how well does signal height alone rank each class on fold 9?
# AMP = the spread of the signal, averaged over the 12 leads, for each record.
AMP = RAWX.std(axis=1).mean(axis=1)
for i, c in enumerate(CL):
    say('height alone, AUC on fold 9', c, round(roc_auc_score(Y[va, i], AMP[va]), 4))
"""),
code("""# The two ways of scaling the signal.
# global: one mean and one spread from folds 1-8. Tall signals stay tall.
# record: each lead of each record is scaled by its own mean and spread. Height is removed.
mu, sd = RAWX[tr].mean(), RAWX[tr].std()
XG = (RAWX - mu) / sd
XR = (RAWX - RAWX.mean(axis=1, keepdims=True)) / (RAWX.std(axis=1, keepdims=True) + 1e-6)
say('global mean', float(mu), 'global sd', float(sd))
"""),
code("""# Models.
L = tf.keras.layers

# The pilot model, so its shuffled control can be repeated exactly as it was built.
def pilot_block(x, f, k=7):
    s = L.Conv1D(f, 1, padding='same')(x) if x.shape[-1] != f else x
    x = L.ReLU()(L.BatchNormalization()(L.Conv1D(f, k, padding='same', use_bias=False)(x)))
    x = L.BatchNormalization()(L.Conv1D(f, k, padding='same', use_bias=False)(x))
    return L.MaxPool1D(2)(L.ReLU()(L.Add()([x, s])))
def make_pilot(n):
    i = tf.keras.Input((None, n))
    x = L.Conv1D(32, 15, strides=2, padding='same')(i)
    for f in (32, 64, 128):
        x = pilot_block(x, f)
    o = L.Dense(5, activation='sigmoid')(L.GlobalAveragePooling1D()(x))
    m = tf.keras.Model(i, o)
    m.compile(tf.keras.optimizers.Adam(1e-3), 'binary_crossentropy')
    return m

# 1-cycle learning rate: rises for the first 30% of steps, then falls smoothly.
class OneCycle(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, top, steps):
        self.top, self.steps = top, float(steps)
    def __call__(self, step):
        p = tf.cast(step, tf.float32) / self.steps
        up = self.top / 25 + (self.top - self.top / 25) * p / 0.3
        down = self.top * 0.5 * (1 + tf.cos(3.14159265 * (p - 0.3) / 0.7))
        return tf.where(p < 0.3, up, down)

# The planned model: Wang 2017 ResNet (3 blocks, 3 conv layers, filters 64, 128, 128)
# with the Strodthoff 2021 changes: kernel 5, average + max pooling, 128-unit head.
def final_block(x, f, k=5):
    s = L.BatchNormalization()(L.Conv1D(f, 1, padding='same', use_bias=False)(x))
    for i in range(3):
        x = L.BatchNormalization()(L.Conv1D(f, k, padding='same', use_bias=False)(x))
        if i < 2:
            x = L.ReLU()(x)
    return L.ReLU()(L.Add()([x, s]))
def make_final(n, steps):
    i = tf.keras.Input((None, n))
    x = i
    for f in (64, 128, 128):
        x = final_block(x, f)
    x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x)])
    x = L.Dropout(0.25)(L.BatchNormalization()(x))
    x = L.Dropout(0.5)(L.BatchNormalization()(L.Dense(128, activation='relu')(x)))
    o = L.Dense(5, activation='sigmoid')(x)
    m = tf.keras.Model(i, o)
    m.compile(tf.keras.optimizers.AdamW(OneCycle(1e-3, steps), weight_decay=0.01), 'binary_crossentropy')
    return m
say('parameters: pilot', make_pilot(12).count_params(), 'final', make_final(12, 100).count_params())
"""),
code("""# Each run is one training. kind: pilot or final. win: window length in samples (1000 = 10 s).
RUNS = []
for seed in range(1, 9):
    RUNS.append(dict(name=f'pilot_shuffled_{seed}', kind='pilot', scale='global', win=1000, shuffled=True, seed=seed, epochs=8))
RUNS.append(dict(name='final_real_win250_global', kind='final', scale='global', win=250, shuffled=False, seed=1, epochs=30))
RUNS.append(dict(name='final_real_win1000_global', kind='final', scale='global', win=1000, shuffled=False, seed=1, epochs=30))
RUNS.append(dict(name='final_real_win250_record', kind='final', scale='record', win=250, shuffled=False, seed=1, epochs=30))
for seed in range(1, 4):
    RUNS.append(dict(name=f'final_shuffled_global_{seed}', kind='final', scale='global', win=250, shuffled=True, seed=seed, epochs=30))
for seed in range(1, 4):
    RUNS.append(dict(name=f'final_shuffled_record_{seed}', kind='final', scale='record', win=250, shuffled=True, seed=seed, epochs=30))

CSV = f'{OUT}/step4_epochs.csv'
done = set()
if os.path.exists(CSV):
    old = pd.read_csv(CSV)
    done = {r['name'] for r in RUNS if ((old.run == r['name']) & (old.epoch == r['epochs'])).any()}
    rows = old[old.run.isin(done)].to_dict('records')
else:
    rows = []
say('runs', len(RUNS), 'already finished', len(done))

BATCH = 128
def predict(m, Xv, win):
    # Full record: one prediction. Windows: half-overlapping segments, keep the highest value per class.
    if win == 1000:
        return m.predict(Xv, batch_size=256, verbose=0)
    parts = [m.predict(Xv[:, s:s + win], batch_size=1024, verbose=0) for s in range(0, 1000 - win + 1, win // 2)]
    return np.max(parts, axis=0)

try:
    for r in RUNS:
        if r['name'] in done:
            continue
        tf.keras.utils.set_random_seed(r['seed'])
        rng = np.random.default_rng(r['seed'])
        X = XG if r['scale'] == 'global' else XR
        Xtr, Xva = X[tr], X[va]
        Ytr = Y[tr][rng.permutation(int(tr.sum()))] if r['shuffled'] else Y[tr]
        steps = r['epochs'] * int(np.ceil(len(Xtr) / BATCH))
        m = make_pilot(12) if r['kind'] == 'pilot' else make_final(12, steps)
        t = time.time()
        for e in range(1, r['epochs'] + 1):
            if r['win'] == 1000:
                batch_x = Xtr
            else:
                # A new random 2.5 s window from every record, each epoch.
                starts = rng.integers(0, 1000 - r['win'] + 1, len(Xtr))
                batch_x = np.stack([x[s:s + r['win']] for x, s in zip(Xtr, starts)])
            m.fit(batch_x, Ytr, batch_size=BATCH, epochs=1, verbose=0)
            p = predict(m, Xva, r['win'])
            a = [float(roc_auc_score(Y[va, c], p[:, c])) for c in range(5)]
            rows.append({'run': r['name'], 'epoch': e, 'macro_auc': round(float(np.mean(a)), 4),
                         **{c: round(x, 4) for c, x in zip(CL, a)},
                         'corr_pHYP_height': round(float(spearmanr(p[:, 4], AMP[va]).statistic), 4),
                         'minutes': round((time.time() - t) / 60, 2)})
            pd.DataFrame(rows).to_csv(CSV, index=False)
        say(json.dumps(rows[-1]))
        tf.keras.backend.clear_session()
    say('ALL DONE')
except Exception as e:
    say('ERROR', repr(e))
"""),
code("""# Write what is on Drive to disk, then switch the runtime off so it stops using compute units.
say('shutting down')
LOG.close()
drive.flush_and_unmount()
from google.colab import runtime
runtime.unassign()
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "name": "step4_tests.ipynb"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
