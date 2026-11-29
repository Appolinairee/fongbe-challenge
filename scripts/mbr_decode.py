#!/usr/bin/env python
"""C11 v2 — MBR facon WAXAL-2e, avec le vrai decodeur de production.

- decodeur = scripts/tone_lm.build_decoder (meme LM/alpha/beta que la prod)
- candidats : decode_beams a plusieurs blank penalties (logit blank += bp)
- poids : softmax du score combine (acoustique+LM) DANS chaque decode,
  pool par max-poids -> chaque config de decode pese egalement
- distance : Levenshtein caractere normalisee (rapidfuzz), texte brut NFC

Usage: .venv/bin/python scripts/mbr_decode.py --logits lm/v4_logits \
       --blanks -1,0,1,2 --beam-width 100 --topk 30 --out lm/mbr2_v4.csv
"""
import argparse, json, sys, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from tone_lm import build_decoder  # noqa: E402

BLANK_IDX = 36  # '[PAD]'


def char_dist(a, b):
    if a == b:
        return 0.0
    return Levenshtein.distance(a, b) / max(len(a), len(b), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", default="lm/v4_logits")
    ap.add_argument("--out", default="lm/mbr2_v4.csv")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--beam-width", type=int, default=100)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--blanks", default="-1,0,1,2")
    ap.add_argument("--alpha", type=float, default=1.2)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--lm-bin", default="lm/corpus_relonly.bin")
    args = ap.parse_args()

    labels = json.loads((ROOT / "lm/labels.json").read_text())
    unigrams = set((ROOT / "lm/unigrams.txt").read_text().split())
    blanks = [float(x) for x in args.blanks.split(",")]
    files = sorted((ROOT / args.logits).glob("*.npy"))[: args.n]

    dec = build_decoder(labels, str(ROOT / args.lm_bin), unigrams,
                        alpha=args.alpha, beta=args.beta)
    rows, stats = [], {"diff": 0, "cands": []}
    for i, f in enumerate(files):
        lg = np.load(f).astype(np.float32)

        # reference beam-1 : decode standard (bp=0)
        beam1 = dec.decode(lg, beam_width=args.beam_width)

        # pool de candidats : chaque blank penalty -> topk beams, poids = softmax
        # du score combine DANS ce decode ; on garde le poids max par texte
        cand_w = {}
        for bp in blanks:
            lg2 = lg.copy()
            lg2[:, BLANK_IDX] += bp
            beams = dec.decode_beams(lg2, beam_width=args.beam_width)[: args.topk]
            if not beams:
                continue
            scores = np.array([float(b[4]) for b in beams])  # combined score
            w = np.exp(scores - scores.max())
            w /= w.sum()
            for (text, _state, _frames, _ac, _comb), wi in zip(beams, w):
                t = unicodedata.normalize("NFC", text)
                if t not in cand_w or wi > cand_w[t]:
                    cand_w[t] = float(wi)

        items = sorted(cand_w.items(), key=lambda kv: -kv[1])
        texts = [t for t, _ in items]
        w = np.array([x for _, x in items])
        # MBR : argmin_i sum_j w_j * d(i,j)
        best_i, best_risk = 0, np.inf
        for ii, ti in enumerate(texts):
            risk = float(np.dot(w, [char_dist(ti, tj) for tj in texts]))
            if risk < best_risk - 1e-12:
                best_risk, best_i = risk, ii
        mbr = texts[best_i]

        stats["diff"] += int(mbr != beam1)
        stats["cands"].append(len(items))
        rows.append({"file": f.stem, "beam1": beam1, "mbr": mbr,
                     "n_cands": len(items)})
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(files)}] cands={np.mean(stats['cands']):.1f} "
                  f"diff={stats['diff']}", flush=True)

    out = ROOT / args.out
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"ecrit {out} — cands moy {np.mean(stats['cands']):.1f}, "
          f"mbr!=beam1 sur {stats['diff']}/{len(files)}")


if __name__ == "__main__":
    main()
