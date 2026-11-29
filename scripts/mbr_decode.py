#!/usr/bin/env python
"""C11 — sélection MBR (minimum Bayes risk) sur les n-best CTC+KenLM.

Pour chaque logits .npy : decode_beams -> top-K hypotheses uniques ->
selection de la candidate minimisant la somme des distances d'edition
(niveau syllabe, base+ton — aligne sur TSER) vers toutes les autres.

Usage : .venv/bin/python scripts/mbr_decode.py --logits-dir lm/v4_logits \
        --out lm/mbr_v4.csv [--alpha 1.2 --beta 3.0 --beam 100 --topk 30]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
LM = ROOT / "lm"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data"))
from tone_lm import build_decoder  # noqa: E402
from syllabify import syllabify  # noqa: E402


def mbr_select(cands: list[str]) -> str:
    """Candidate minimisant la somme des distances normalisees aux autres."""
    if len(cands) == 1:
        return cands[0]
    keys = [syllabify(c) for c in cands]
    best_i, best_cost = 0, float("inf")
    n = len(cands)
    for i in range(n):
        cost = 0.0
        for j in range(n):
            if i == j:
                continue
            d = Levenshtein.distance(keys[i], keys[j])
            cost += d / max(len(keys[j].split()), 1)
        if cost < best_cost:
            best_cost, best_i = cost, i
    return cands[best_i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lm-bin", default=str(LM / "corpus_relonly.bin"))
    ap.add_argument("--alpha", type=float, default=1.2)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--beam", type=int, default=100)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()

    labels = json.load(open(LM / "labels.json", encoding="utf-8"))
    unigrams = set((LM / "unigrams.txt").read_text(encoding="utf-8").split())
    dec = build_decoder(labels, args.lm_bin, unigrams, args.alpha, args.beta)

    files = sorted(Path(args.logits_dir).glob("*.npy"))
    si, sn = (int(x) for x in args.shard.split("/"))
    files = [f for i, f in enumerate(files) if i % sn == si]
    print(f"{len(files)} logits (shard {si}/{sn})", flush=True)

    rows = []
    t0 = time.time()
    for i, f in enumerate(files):
        try:
            lg = np.load(f).astype(np.float32)
            beams = dec.decode_beams(lg, beam_width=args.beam)
            seen, cands = set(), []
            for b in beams:
                txt = b[0]
                if txt and txt not in seen:
                    seen.add(txt)
                    cands.append(txt)
                if len(cands) >= args.topk:
                    break
            best = mbr_select(cands) if cands else ""
            greedy = cands[0] if cands else ""
            rows.append((f.stem, best, greedy, len(cands)))
        except Exception as e:
            print("ERR", f.name, e, flush=True)
            rows.append((f.stem, "", "", 0))
        if (i + 1) % 50 == 0 or i == len(files) - 1:
            el = time.time() - t0
            print(f"{i+1}/{len(files)} · {el/60:.1f} min · "
                  f"ETA {(len(files)-i-1)/(el/max(i+1,1))*60/60:.1f} h", flush=True)

    with open(args.out, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["id", "mbr", "greedy_beam1", "n_cands"])
        w.writerows(rows)
    print("->", args.out)


if __name__ == "__main__":
    main()
