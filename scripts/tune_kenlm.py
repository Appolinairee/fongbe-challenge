"""Grid search alpha/beta du décodage KenLM sur un jeu de logits + référence.

Usage:
  .venv/bin/python scripts/tune_kenlm.py --logits-dir lm/val_logits \
      --reference val/valid_reference.csv --out lm/tune_results.csv
"""
import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
import score as official  # noqa: E402

LM = ROOT / "lm"


def decode_all(args):
    alpha, beta, gamma, beam_width, logits_dir, shard, lm_bin, tone_lm, tone_unk = args
    sys.path.insert(0, str(ROOT / "scripts"))
    from tone_lm import build_decoder
    labels = json.load(open(LM / "labels.json", encoding="utf-8"))
    unigrams = set((LM / "unigrams.txt").read_text(encoding="utf-8").split())
    dec = build_decoder(labels, lm_bin, unigrams, alpha=alpha, beta=beta,
                        tone_lm_bin=tone_lm, gamma=gamma, tone_unk_log10=tone_unk)
    files = sorted(Path(logits_dir).glob("*.npy"))
    si, sn = (int(x) for x in shard.split("/"))
    files = [f for i, f in enumerate(files) if i % sn == si]
    out = {}
    for f in files:
        try:
            out[f.stem] = dec.decode(np.load(f).astype(np.float32), beam_width=beam_width)
        except Exception:
            out[f.stem] = ""
    return alpha, beta, gamma, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-dir", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", default="lm/tune_results.csv")
    ap.add_argument("--alphas", default="0.3,0.5,0.7,1.0")
    ap.add_argument("--betas", default="0.5,1.0,1.5,2.5,4.0")
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lm-bin", default=None)
    ap.add_argument("--tone-lm", default=None, help="binaire KenLM tonal (active le 3e terme)")
    ap.add_argument("--gammas", default="0.0", help="poids gamma du LM tonal")
    ap.add_argument("--tone-unk", type=float, default=-8.0)
    args = ap.parse_args()

    refs = {r["id"]: r["transcription"] for r in official.read_csv(args.reference)}
    alphas = [float(x) for x in args.alphas.split(",")]
    betas = [float(x) for x in args.betas.split(",")]
    lm_bin = args.lm_bin or str(LM / "lm.bin")
    gammas = [float(x) for x in args.gammas.split(",")]
    jobs = []
    for a in alphas:
        for b in betas:
            for g in gammas:
                for i in range(args.workers):
                    jobs.append((a, b, g, args.beam_width, args.logits_dir,
                                 f"{i}/{args.workers}", lm_bin, args.tone_lm, args.tone_unk))

    t0 = time.time()
    results = {}
    with Pool(args.workers) as pool:
        for a, b, g, part in pool.imap_unordered(decode_all, jobs):
            results.setdefault((a, b, g), {}).update(part)
            done = sum(len(v) for v in results.values())
            print(f"progress {done}/{len(refs) * len(jobs) // args.workers} · {time.time()-t0:.0f}s", flush=True)

    rows = []
    for (a, b, g), hyps in sorted(results.items()):
        pairs = [(refs.get(k, ""), hyps.get(k, "")) for k in refs]
        m = official.measure(pairs)
        rows.append({"alpha": a, "beta": b, "gamma": g, "beam": args.beam_width,
                     "score": round(m["score"], 4), "TSER": round(m["TSER"], 4),
                     "TER_cond": round(m["TER_conditional"], 4)})
        print(f"alpha={a} beta={b} gamma={g} -> score={m['score']:.4f} TSER={m['TSER']:.4f} TER={m['TER_conditional']:.4f}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("écrit", args.out)


if __name__ == "__main__":
    main()
