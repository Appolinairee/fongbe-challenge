#!/usr/bin/env python3
"""Note un corpus train (ex. Train_uncertain) avec un modèle CTC :
prédiction greedy + confiance CTC par énoncé -> CSV de scores.

Usage :
    python scripts/score_train.py --model ckpt_hf/v2_kaggle/outputs/w2vbert/model \
        --csv data/Train_uncertain.csv --root data --out lm/uncertain_scores.csv \
        [--shard 0/2] [--max-rows N]

- fp32, batching dynamique par longueur, checkpoint incrémental (reprenable)
- sortie : id,prediction,ctc_conf  (ctc_conf = moyenne des log-prob max par frame)
- --shard i/n : ne traite que les lignes i mod n (parallélisation Kaggle)
"""
import argparse, csv, os, sys, time
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))


def load_rows(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {r["id"] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True, help="racine contenant audio/...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--shard", default="0/1", help="i/n")
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import Wav2Vec2BertProcessor, Wav2Vec2BertForCTC
    processor = Wav2Vec2BertProcessor.from_pretrained(a.model)
    model = Wav2Vec2BertForCTC.from_pretrained(a.model).to(device).eval()

    rows = load_rows(a.csv)
    si, sn = (int(x) for x in a.shard.split("/"))
    rows = [r for i, r in enumerate(rows) if i % sn == si]
    if a.max_rows:
        rows = rows[: a.max_rows]
    todo = [r for r in rows if r["id"] not in done_ids(a.out)]
    print(f"{len(rows)} lignes (shard {si}/{sn}), {len(todo)} à noter", flush=True)

    infos = []
    for r in todo:
        p = os.path.join(a.root, r["audio_path"])
        try:
            info = sf.info(p)
            infos.append((info.frames / info.samplerate, p, r["id"]))
        except Exception as e:
            print("skip", r["id"], e, flush=True)
    infos.sort()

    new = not os.path.exists(a.out)
    fout = open(a.out, "a", encoding="utf-8", newline="")
    w = csv.writer(fout)
    if new:
        w.writerow(["id", "prediction", "ctc_conf"]); fout.flush()

    t0 = time.time(); n = 0; i = 0
    confs = []
    total_audio_h = sum(d for d, _, _ in infos)
    done_audio_h = 0.0
    while i < len(infos):
        batch, total = [], 0.0
        while i < len(infos) and len(batch) < a.batch and total < 40.0:
            d, p, rid = infos[i]; i += 1
            if d <= 0:
                continue
            batch.append((p, rid, d)); total += d
        if not batch:
            continue
        waves = []
        for p, _, _ in batch:
            x, sr = sf.read(p, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != 16000:
                import librosa
                x = librosa.resample(x, orig_sr=sr, target_sr=16000)
            waves.append(x)
        feats = processor(waves, sampling_rate=16000, return_tensors="pt",
                          padding=True)
        with torch.no_grad():
            logits = model(input_features=feats.input_features.to(device),
                           attention_mask=feats.attention_mask.to(device)).logits
            # confiance : moyenne des max log-prob par frame (hors padding)
            lp = torch.log_softmax(logits.float(), dim=-1)
            conf = lp.max(-1).values.mean(-1).cpu().numpy()
            ids = logits.argmax(-1).cpu()
        hyps = processor.batch_decode(ids, skip_special_tokens=True)
        for (_, rid, _d), h, c in zip(batch, hyps, conf):
            w.writerow([rid, h, f"{c:.4f}"]); n += 1
            confs.append(float(c)); done_audio_h += _d
        fout.flush()
        el = time.time() - t0
        rate = n / max(el, 1) * 3600
        frac = done_audio_h / max(total_audio_h, 1e-9)
        eta_h = (total_audio_h - done_audio_h) / max(done_audio_h / max(el, 1), 1e-9) / 3600
        extra = ""
        if len(confs) >= 200 and n % 500 < a.batch:
            q = np.percentile(confs, [10, 50, 90])
            extra = (f"  conf μ={np.mean(confs):.3f} "
                     f"p10/50/90={q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}")
        print(f"{n} ok · {frac*100:4.1f}% audio · {el/60:.1f} min · "
              f"{rate:.0f} utt/h · ETA {eta_h:.1f} h{extra}", flush=True)
    fout.close()
    if confs:
        q = np.percentile(confs, [5, 25, 50, 75, 95])
        print(f"RESUME: {n} énoncés, {done_audio_h/3600:.1f} h audio · "
              f"conf μ={np.mean(confs):.3f} "
              f"p5/25/50/75/95={q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}/{q[3]:.3f}/{q[4]:.3f}",
              flush=True)
    print("termine", flush=True)


if __name__ == "__main__":
    main()
