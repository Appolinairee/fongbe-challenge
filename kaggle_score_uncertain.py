# Fongbe A1 — Kernel de notation de Train_uncertain (etape 2.1)
#
# Modele : v2 (dataset fongbe-model-w2vbert) — JAMAIS expose a Train_uncertain,
# donc scorer honnete pour le filtrage A1 (v4 est contamine).
#
# Sortie : /kaggle/working/uncertain_scores.csv
#   id,prediction,ctc_conf   (greedy CTC + confiance moyenne par frame)
#
# Reprenable : les ids deja dans le CSV sont sautes.
# SHARD='i/n' pour paralleliser sur plusieurs kernels si besoin.

import csv, glob, os, subprocess, sys, time
from pathlib import Path

# ---------- reglages ----------
SHARD = '0/1'          # 'i/n' : traite les lignes i mod n
BATCH = 16
MAX_SECONDS = 15.0
# -----------------------------

WORK = Path('/kaggle/working')
DATA_DIR = WORK / 'fongbe'
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = WORK / 'uncertain_scores.csv'

# ---------- 0. Localiser les datasets joints ----------
import shutil

inp = Path('/kaggle/input')

def find(pattern):
    return sorted(inp.rglob(pattern)) if inp.exists() else []

# CSV meta (Train_uncertain.csv + scripts utiles)
meta_hits = find('Train_uncertain.csv')
assert meta_hits, 'dataset fongbe-challenge-meta absent'
SRC = meta_hits[0].parent
for f in SRC.iterdir():
    dst = DATA_DIR / f.name
    if not dst.exists():
        shutil.copy2(f, dst)
print('meta ok:', SRC, flush=True)

# modele v2
ms = find('model.safetensors')
assert ms, 'poids modele absents'
MODEL_DIR = ms[0].parent
print('modele:', MODEL_DIR, flush=True)

# audio uncertain : datasets re-uploades (meme audio que le bucket officiel)
unc_dirs = find('audio/train_uncertain')
assert unc_dirs, 'audio train_uncertain absent des datasets joints'
dst = DATA_DIR / 'audio' / 'train_uncertain'
dst.mkdir(parents=True, exist_ok=True)
nlink = 0
for d in unc_dirs:
    for f in d.glob('*.wav'):
        link = dst / f.name
        if not link.exists():
            link.symlink_to(f)
            nlink += 1
print(f'audio uncertain lie: {nlink} wav depuis {len(unc_dirs)} datasets', flush=True)

# ---------- 1. dependances ----------
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'transformers==5.14.1', 'soundfile', 'librosa',
                'rapidfuzz==3.14.5'], check=True)

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2BertProcessor, Wav2Vec2BertForCTC

torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, flush=True)
processor = Wav2Vec2BertProcessor.from_pretrained(str(MODEL_DIR))
model = Wav2Vec2BertForCTC.from_pretrained(str(MODEL_DIR)).to(device).eval()

# ---------- 2. rows + reprise ----------
df = pd.read_csv(DATA_DIR / 'Train_uncertain.csv')
si, sn = (int(x) for x in SHARD.split('/'))
df = df.iloc[si::sn].reset_index(drop=True)

done = set()
if OUT_CSV.exists():
    with open(OUT_CSV, encoding='utf-8') as f:
        done = {r['id'] for r in csv.DictReader(f)}
todo = df[~df.id.isin(done) & (df.duration <= MAX_SECONDS)]
print(f'{len(df)} lignes shard {si}/{sn}, {len(todo)} a noter '
      f'({len(done)} deja faites)', flush=True)

# ---------- 3. inference par batches de duree proche ----------
infos = []
for _, r in todo.iterrows():
    p = DATA_DIR / r.audio_path
    if not p.exists():
        p = dst / Path(r.audio_path).name
    try:
        info = sf.info(str(p))
        infos.append((info.frames / info.samplerate, str(p), r['id']))
    except Exception as e:
        print('skip', r['id'], e, flush=True)
infos.sort()
print(f'{len(infos)} wav trouves', flush=True)

new = not OUT_CSV.exists()
fout = open(OUT_CSV, 'a', encoding='utf-8', newline='')
w = csv.writer(fout)
if new:
    w.writerow(['id', 'prediction', 'ctc_conf'])
    fout.flush()

t0 = time.time(); n = 0; i = 0
while i < len(infos):
    batch, total = [], 0.0
    while i < len(infos) and len(batch) < BATCH and total < 60.0:
        d, p, rid = infos[i]; i += 1
        if d <= 0:
            continue
        batch.append((p, rid)); total += d
    if not batch:
        continue
    waves = []
    for p, _ in batch:
        x, sr = sf.read(p, dtype='float32')
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        waves.append(x)
    feats = processor(waves, sampling_rate=16000, return_tensors='pt',
                      padding=True)
    with torch.no_grad():
        logits = model(input_features=feats.input_features.to(device),
                       attention_mask=feats.attention_mask.to(device)).logits
        lp = torch.log_softmax(logits.float(), dim=-1)
        conf = lp.max(-1).values.mean(-1).cpu().numpy()
        ids = logits.argmax(-1).cpu()
    hyps = processor.batch_decode(ids, skip_special_tokens=True)
    for (_, rid), h, c in zip(batch, hyps, conf):
        w.writerow([rid, h, f'{c:.4f}']); n += 1
    fout.flush()
    el = time.time() - t0
    print(f'{n} ok · {el/60:.1f} min · {n/max(el,1)*3600:.0f} utt/h', flush=True)

fout.close()
print('TERMINE', flush=True)
