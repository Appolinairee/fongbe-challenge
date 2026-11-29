#!/usr/bin/env python3
"""Sonde par couche (Dynamic Layer Selection) — inférence + score, local CPU.

Phase 1 (--infer) : pour chaque utterance de val, un forward avec
output_hidden_states=True, lm_head appliquée aux 25 sorties -> logits
sauvés dans data/probe/{k:03d}.npz (reprise possible).

Phase 2 (--score) : greedy decode + score.py officiel par couche ->
data/layer_probe_results.csv + data/layer_probe_hyps.json.

Usage :
  .venv/bin/python scripts/layer_probe.py --infer
  .venv/bin/python scripts/layer_probe.py --score
"""
import argparse, csv, json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL_DIR = ROOT / "ckpt_hf/v2_kaggle/outputs/w2vbert/model"
AUDIO = DATA / "audio_dl/extracted/audio"
PROBE = DATA / "probe"
N_LAYERS = 25
CH = 16000 * 20  # chunks de 20 s


def load_val():
    val = pd.read_csv(ROOT / "val/valid_reference.csv")
    rel = pd.read_csv(DATA / "Train_reliable.csv").set_index("id")
    val["audio_path"] = val.id.map(rel.audio_path)
    return val


def infer():
    from transformers import Wav2Vec2BertProcessor, Wav2Vec2BertForCTC
    torch.set_num_threads(8)
    device = "cpu"
    processor = Wav2Vec2BertProcessor.from_pretrained(MODEL_DIR)
    model = Wav2Vec2BertForCTC.from_pretrained(MODEL_DIR).to(device).eval()
    lm_head = model.lm_head
    adapter = model.wav2vec2_bert.adapter  # conv stride 2 : sous-échantillonne
    n_layers = model.config.num_hidden_layers + 1
    assert n_layers == N_LAYERS, n_layers
    k_size = model.config.adapter_kernel_size      # 3
    k_stride = model.config.adapter_stride         # 2
    k_pad = k_size // 2                            # 1
    n_ad = model.config.num_adapter_layers         # 1
    PROBE.mkdir(parents=True, exist_ok=True)

    val = load_val()

    @torch.no_grad()
    def layer_logits(path):
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        per_layer = [[] for _ in range(n_layers)]
        for st in range(0, len(x), CH):
            seg = x[st:st + CH]
            if len(seg) < 1600:
                seg = np.pad(seg, (0, 1600 - len(seg)))
            f = processor(seg, sampling_rate=16000, return_tensors="pt")
            feats = f.input_features.to(device)
            mask = f.attention_mask.to(device)
            out = model(input_features=feats, attention_mask=mask,
                        output_hidden_states=True)
            # hidden_states[i] = sortie encodeur AVANT adapter ; lm_head
            # attend la sortie adapter (conv stride 2). On rejoue le même
            # post-traitement pour chaque couche.
            vlen_enc = int(mask.sum(-1)[0])
            for _ in range(n_ad):
                vlen_enc = (vlen_enc + 2 * k_pad - k_size) // k_stride + 1
            for i, h in enumerate(out.hidden_states):
                h_ad = adapter(h, attention_mask=mask)
                per_layer[i].append(lm_head(h_ad[0, :vlen_enc]).cpu().numpy())
        return [np.concatenate(parts, axis=0) for parts in per_layer]

    t0 = time.time()
    for k, row in enumerate(val.itertuples()):
        npz = PROBE / f"{k:03d}.npz"
        if npz.exists():
            continue
        wav = AUDIO / row.audio_path.replace("audio/", "", 1)
        if not wav.exists():
            print("MANQUANT", wav, flush=True)
            continue
        lgs = layer_logits(wav)
        np.savez_compressed(npz, **{f"L{i:02d}": lg.astype(np.float16)
                                    for i, lg in enumerate(lgs)})
        if (k + 1) % 10 == 0 or k == len(val) - 1:
            el = time.time() - t0
            print(f"{k+1}/{len(val)} · {el/60:.1f} min · "
                  f"ETA {(len(val)-k-1)/max(el/(k+1),1)*60/60:.1f} h", flush=True)
    print("inférence terminée")


def score():
    from transformers import Wav2Vec2BertProcessor
    processor = Wav2Vec2BertProcessor.from_pretrained(MODEL_DIR)
    val = load_val()
    ids_val = val.id.tolist()
    refs = val.transcription.tolist()

    sys.path.insert(0, str(DATA))
    results = []
    all_hyps = {}
    for li in range(N_LAYERS):
        hyps = []
        for k in range(len(val)):
            p = PROBE / f"{k:03d}.npz"
            if not p.exists():
                hyps.append("")
                continue
            lg = np.load(p)[f"L{li:02d}"].astype(np.float32)
            ids = lg.argmax(-1)
            hyps.append(processor.batch_decode(
                torch.from_numpy(ids.astype("int64"))[None],
                skip_special_tokens=True)[0])
        all_hyps[li] = hyps

        pd.DataFrame({"id": ids_val, "transcription": refs}).to_csv(
            DATA / "_ref.csv", index=False)
        pd.DataFrame({"id": ids_val, "transcription": hyps}).to_csv(
            DATA / "_sub.csv", index=False)
        r = subprocess.run(
            [sys.executable, str(DATA / "score.py"),
             "--reference", str(DATA / "_ref.csv"),
             "--submission", str(DATA / "_sub.csv")],
            capture_output=True, text=True, cwd=str(DATA))
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() \
            else r.stderr[-300:]
        print(f"couche L{li:02d} : {last}", flush=True)
        m = re.search(r"score ([\d.]+)", r.stdout)
        results.append({"layer": li, "score_line": last,
                        "score": float(m.group(1)) if m else float("nan")})

    res_df = pd.DataFrame(results).sort_values("score")
    print("\n===== CLASSEMENT PAR COUCHE =====")
    print(res_df.to_string(index=False))
    res_df.to_csv(DATA / "layer_probe_results.csv", index=False)
    json.dump({str(k): v for k, v in all_hyps.items()},
              open(DATA / "layer_probe_hyps.json", "w"), ensure_ascii=False)
    print("résultats → data/layer_probe_results.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.infer:
        infer()
    if a.score:
        score()


if __name__ == "__main__":
    main()
