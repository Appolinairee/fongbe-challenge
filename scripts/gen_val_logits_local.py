"""Génère les logits CTC d'un modèle HF sur les 300 val, en local CPU.

Usage:
  .venv/bin/python scripts/gen_val_logits_local.py --model ckpt_hf/soup_v2v4 \
      --out lm/soup_logits --shard 0/3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2BertForCTC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()

    torch.set_num_threads(4)
    val = pd.read_csv(ROOT / "val" / "valid_reference.csv")
    ids = val["id"].tolist()
    si, sn = (int(x) for x in args.shard.split("/"))
    ids = [u for i, u in enumerate(ids) if i % sn == si]

    proc = AutoProcessor.from_pretrained(args.model)
    model = Wav2Vec2BertForCTC.from_pretrained(args.model).eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = ROOT / "data" / "audio_dl" / "extracted" / "audio" / "train_reliable"
    import time
    t0 = time.time()
    for i, uid in enumerate(ids):
        w, sr = sf.read(base / f"{uid}.wav")
        if w.ndim > 1:
            w = w.mean(axis=1)
        inp = proc(w.astype(np.float32), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inp).logits
        np.save(out / f"{uid}.npy", logits[0].numpy())
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"{i+1}/{len(ids)} · {el/60:.1f} min · ETA {(len(ids)-i-1)/(el/(i+1))*60/60:.1f} h", flush=True)
    print("terminé", args.out)


if __name__ == "__main__":
    main()
