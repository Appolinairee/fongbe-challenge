#!/usr/bin/env python3
"""Extrait hidden_states[23] et [24] par frame pour les 300 val -> data/hs/{k:03d}.npz.

Même forward que layer_probe.py mais on stocke les tenseurs d'embedding
(1024-d) au lieu des logits — pour le test du correcteur de tons
(papier n°2 : embedding SSL par syllabe).
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL_DIR = ROOT / "ckpt_hf/v2_kaggle/outputs/w2vbert/model"
AUDIO = DATA / "audio_dl/extracted/audio"
OUT = DATA / "hs"
CH = 16000 * 20
LAYERS = (23, 24)


def load_val():
    val = pd.read_csv(ROOT / "val/valid_reference.csv")
    rel = pd.read_csv(DATA / "Train_reliable.csv").set_index("id")
    val["audio_path"] = val.id.map(rel.audio_path)
    return val


def main():
    from transformers import Wav2Vec2BertProcessor, Wav2Vec2BertForCTC
    torch.set_num_threads(8)
    processor = Wav2Vec2BertProcessor.from_pretrained(MODEL_DIR)
    model = Wav2Vec2BertForCTC.from_pretrained(MODEL_DIR).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_val()

    @torch.no_grad()
    def extract(path):
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        parts = {li: [] for li in LAYERS}
        for st in range(0, len(x), CH):
            seg = x[st:st + CH]
            if len(seg) < 1600:
                seg = np.pad(seg, (0, 1600 - len(seg)))
            f = processor(seg, sampling_rate=16000, return_tensors="pt")
            out = model(input_features=f.input_features,
                        attention_mask=f.attention_mask,
                        output_hidden_states=True)
            mask = f.attention_mask
            vlen = int(model._get_feat_extract_output_lengths(mask.sum(-1))[0])
            for li in LAYERS:
                parts[li].append(out.hidden_states[li][0, :vlen].cpu().numpy())
        return {f"h{li}": np.concatenate(parts[li], axis=0).astype(np.float16)
                for li in LAYERS}

    t0 = time.time()
    for k, row in enumerate(val.itertuples()):
        npz = OUT / f"{k:03d}.npz"
        if npz.exists():
            continue
        wav = AUDIO / row.audio_path.replace("audio/", "", 1)
        hs = extract(wav)
        np.savez_compressed(npz, **hs)
        if (k + 1) % 10 == 0 or k == len(val) - 1:
            el = time.time() - t0
            print(f"{k+1}/{len(val)} · {el/60:.1f} min", flush=True)
    print("terminé")


if __name__ == "__main__":
    main()
