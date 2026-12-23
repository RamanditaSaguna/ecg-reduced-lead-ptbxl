# Builds step7_train.ipynb: the 85 final trainings. Fold 10 is never loaded by this notebook.
import json
import sys

out = sys.argv[1]
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.splitlines(True)}

cells = [
md("""# Step 7: the final trainings
The settings come from DESIGN.md, frozen on 31 Oct 2026. Nothing is tuned here.

- Data: PTB-XL 1.0.3, 100 Hz, official folds. Train = folds 1-8. Validation = fold 9.
- Fold 10 (official test set) is removed right after reading and never loaded here.
- 17 lead sets x 5 seeds = 85 trainings, 30 epochs each.
- Each finished training saves its model and its fold 9 predictions to Drive.
- If Colab stops, run this notebook again: finished trainings are skipped.
"""),
code("""# Connect Google Drive so results survive if Colab disconnects.
from google.colab import drive
drive.mount('/content/drive')
import os
OUT = '/content/drive/MyDrive/ECG-Thesis-v2/step7'
os.makedirs(f'{OUT}/models', exist_ok=True)
os.makedirs(f'{OUT}/val_preds', exist_ok=True)
def say(*a):
    text = ' '.join(str(x) for x in a)
    print(text, flush=True)
    # Open and close the file each time, so Drive sees every line straight away.
    with open(f'{OUT}/step7_log.txt', 'a') as f:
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
code("""# Load labels and signals. Fold 10 is removed on the very first line after reading.
import ast, json, numpy as np, pandas as pd, wfdb, tensorflow as tf
from sklearn.metrics import roc_auc_score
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

# The leads, in the order they are stored in each file. The check below proves the order.
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
t = time.time()
signals = []
for f in df.filename_lr:
    x, info = wfdb.rdsamp(f'{RAW}/{f}')
    assert [s.upper() for s in info['sig_name']] == [l.upper() for l in LEADS], f
    signals.append(x)
RAWX = np.stack(signals).astype('float32')
del signals
say('loaded', RAWX.shape, 'seconds', round(time.time() - t), '| lead order checked on every record | fold 10 loaded: no')
tr = df.strat_fold.values <= 8
va = df.strat_fold.values == 9
assert set(df.strat_fold.unique()) == set(range(1, 10))
say('train', int(tr.sum()), 'val', int(va.sum()), 'positives in train', dict(zip(CL, Y[tr].sum(0).astype(int).tolist())))

# Global scaling: one mean and one spread, from folds 1-8 only. Saved, because step 8 must reuse them.
mu, sd = float(RAWX[tr].mean()), float(RAWX[tr].std())
X = (RAWX - mu) / sd
json.dump({'mu': mu, 'sd': sd, 'classes': CL, 'leads': LEADS, 'tensorflow': tf.__version__},
          open(f'{OUT}/config.json', 'w'), indent=1)
np.save(f'{OUT}/fold9_ecg_ids.npy', df.index.values[va])
np.save(f'{OUT}/fold9_labels.npy', Y[va])
say('global mean', mu, 'global sd', sd)
"""),
code("""# The model: Wang 2017 ResNet (3 blocks, 3 conv layers, filters 64, 128, 128)
# with the Strodthoff 2021 changes: kernel 5, average + max pooling, 128-unit head.
L = tf.keras.layers

# 1-cycle learning rate: rises for the first 30% of steps, then falls smoothly.
@tf.keras.utils.register_keras_serializable('thesis')
class OneCycle(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, top, steps):
        self.top, self.steps = top, float(steps)
    def __call__(self, step):
        p = tf.cast(step, tf.float32) / self.steps
        up = self.top / 25 + (self.top - self.top / 25) * p / 0.3
        down = self.top * 0.5 * (1 + tf.cos(3.14159265 * (p - 0.3) / 0.7))
        return tf.where(p < 0.3, up, down)
    def get_config(self):
        # Needed so the model can be saved to a file and loaded again.
        return {'top': self.top, 'steps': self.steps}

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
say('parameters on 12 leads', make_final(12, 100).count_params(), 'on 1 lead', make_final(1, 100).count_params())
"""),
code("""# The 17 lead sets. Each set is a list of positions in LEADS.
def pick(*names):
    return [LEADS.index(n) for n in names]
SETS = {'12leads': pick(*LEADS),
        '6limb': pick('I', 'II', 'III', 'aVR', 'aVL', 'aVF'),
        'I_II_V2': pick('I', 'II', 'V2'),
        'I_II_V1': pick('I', 'II', 'V1'),
        'I_II': pick('I', 'II')}
for n in LEADS:
    SETS[n] = pick(n)
assert len(SETS) == 17

# One full round of all 17 sets per seed, so a partial result is still balanced.
SEEDS = [1, 2, 3, 4, 5]
RUNS = [dict(name=f'{s}_seed{seed}', leads=s, seed=seed) for seed in SEEDS for s in SETS]
assert len(RUNS) == 85

EPOCHS, BATCH, WIN = 30, 128, 250   # 250 samples at 100 Hz = 2.5 s
CSV = f'{OUT}/step7_epochs.csv'

def is_done(name):
    return os.path.exists(f'{OUT}/models/{name}.keras') and os.path.exists(f'{OUT}/val_preds/{name}.npy')
done = {r['name'] for r in RUNS if is_done(r['name'])}
rows = []
if os.path.exists(CSV):
    old = pd.read_csv(CSV)
    rows = old[old.run.isin(done)].to_dict('records')
say('runs', len(RUNS), 'already finished', len(done))

def predict(m, Xv):
    # Half-overlapping 2.5 s segments, keep the highest value per class.
    parts = [m.predict(Xv[:, s:s + WIN], batch_size=1024, verbose=0) for s in range(0, 1000 - WIN + 1, WIN // 2)]
    return np.max(parts, axis=0)

def bce(y, p):
    # Binary cross-entropy on fold 9: this is the val loss.
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def save_model(m, name):
    # Save on the fast local disk first, then copy, so Drive never holds half a file.
    import shutil
    local = f'/content/{name}.keras'
    m.save(local)
    shutil.copy(local, f'{OUT}/models/{name}.keras')
    os.remove(local)

def proof_of_saving():
    # Before hours of training: save a tiny model, load it back, and compare its answers.
    m = make_final(2, 10)
    m.fit(X[tr][:256, :WIN, :2], Y[tr][:256], batch_size=128, epochs=1, verbose=0)
    save_model(m, 'proof')
    back = tf.keras.models.load_model(f'{OUT}/models/proof.keras')
    a = m.predict(X[va][:64, :WIN, :2], verbose=0)
    b = back.predict(X[va][:64, :WIN, :2], verbose=0)
    assert np.allclose(a, b), 'loaded model gives different answers'
    os.remove(f'{OUT}/models/proof.keras')
    tf.keras.backend.clear_session()
    say('save and load proof passed')

try:
    proof_of_saving()
    for r in RUNS:
        if r['name'] in done:
            continue
        tf.keras.utils.set_random_seed(r['seed'])
        rng = np.random.default_rng(r['seed'])
        idx = SETS[r['leads']]
        Xtr, Xva = X[tr][:, :, idx], X[va][:, :, idx]
        Ytr, Yva = Y[tr], Y[va]
        steps = EPOCHS * int(np.ceil(len(Xtr) / BATCH))
        m = make_final(len(idx), steps)
        t = time.time()
        for e in range(1, EPOCHS + 1):
            # A new random 2.5 s window from every record, each epoch.
            starts = rng.integers(0, 1000 - WIN + 1, len(Xtr))
            batch_x = np.stack([x[s:s + WIN] for x, s in zip(Xtr, starts)])
            hist = m.fit(batch_x, Ytr, batch_size=BATCH, epochs=1, verbose=0)
            p = predict(m, Xva)
            a = [float(roc_auc_score(Yva[:, c], p[:, c])) for c in range(5)]
            rows.append({'run': r['name'], 'leads': r['leads'], 'seed': r['seed'], 'epoch': e,
                         'train_loss': round(float(hist.history['loss'][0]), 5),
                         'val_loss': round(bce(Yva, p), 5),
                         'macro_auc': round(float(np.mean(a)), 4),
                         **{c: round(x, 4) for c, x in zip(CL, a)},
                         'minutes': round((time.time() - t) / 60, 2)})
            pd.DataFrame(rows).to_csv(CSV, index=False)
        # The last epoch is kept, whatever its score. Predictions first, model last:
        # a run only counts as finished when the model file exists.
        np.save(f'{OUT}/val_preds/{r["name"]}.npy', p.astype('float32'))
        save_model(m, r['name'])
        say(json.dumps(rows[-1]))
        tf.keras.backend.clear_session()
        del Xtr, Xva, m
    say('ALL DONE')
except Exception as e:
    say('ERROR', repr(e))
"""),
code("""# Write what is on Drive to disk, then switch the runtime off so it stops using compute units.
say('shutting down')
drive.flush_and_unmount()
from google.colab import runtime
runtime.unassign()
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "name": "step7_train.ipynb"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
