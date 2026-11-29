#!/usr/bin/env python3
"""Filtre Train_uncertain a partir des scores du modele (etape A1).

Pour chaque énoncé : pseudo-distances entre la prediction du modele et le
label fourni, calculees en unites syllabiques (meme segmentation que
l'organisateur via data/score.py) :

- seg_err  : Levenshtein sur les bases (sans ton) / nb syllabes ref
            -> robuste au bruit de tons des labels incertains
- tser     : Levenshtein sur base|ton / nb syllabes ref
            -> la metrique officielle par énoncé

Sorties :
- <out-prefix>_scored.csv : id + toutes les metriques + ctc_conf
- data/Train_uncertain_q<Q>.csv : sous-ensemble aux Q% meilleurs seg_err
  (format identique a Train_uncertain.csv, pret pour --uncertain-csv)

Calibration optionnelle : --cal-scores/--cal-ref produisent la distribution
de reference sur des labels sains (ex. val300) pour choisir le seuil.

Usage :
  .venv/bin/python scripts/filter_uncertain.py \
      --scores lm/uncertain_scores.csv --ref-csv data/Train_uncertain.csv \
      --out-prefix lm/uncertain --quantiles 25,50,75
"""
import argparse, csv, sys
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from score import syllables  # noqa: E402  (meme segmentation que l'organisateur)


def units_of(text):
    """(bases, bases|ton) pour un texte -> deux sequences comparables."""
    syl = syllables(text or "")
    base = [b for b, _ in syl]
    tonal = [b + "|" + t for b, t in syl]
    return base, tonal


def pseudo_metrics(ref, hyp):
    rb, rt = units_of(str(ref) if pd.notna(ref) else "")
    hb, ht = units_of(str(hyp) if pd.notna(hyp) else "")
    n = max(1, len(rb))
    return {
        "seg_err": Levenshtein.distance(rb, hb) / n,
        "tser": Levenshtein.distance(rt, ht) / n,
        "n_syl": len(rb),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="CSV id,prediction,ctc_conf")
    ap.add_argument("--ref-csv", required=True)
    ap.add_argument("--out-prefix", default="lm/uncertain")
    ap.add_argument("--quantiles", default="25,50,75")
    ap.add_argument("--cal-scores", default=None,
                    help="CSV id,prediction sur labels sains (ex. val)")
    ap.add_argument("--cal-ref", default=None, help="CSV id,transcription de reference")
    args = ap.parse_args()

    ref = pd.read_csv(ROOT / args.ref_csv)
    scores = pd.read_csv(ROOT / args.scores)
    ref = ref.merge(scores, on="id", how="inner")
    print(f"{len(ref)} énoncés notés joints")

    rows = []
    for _, r in ref.iterrows():
        m = pseudo_metrics(r["transcription"], r["prediction"])
        rows.append({"id": r["id"], **m, "ctc_conf": r.get("ctc_conf", "")})
    df = pd.DataFrame(rows)

    scored_path = ROOT / f"{args.out_prefix}_scored.csv"
    df.to_csv(scored_path, index=False)
    print(f"ecrit {scored_path}")
    print(df[["seg_err", "tser"]].describe().round(4).to_string())

    # calibration sur labels sains
    if args.cal_scores and args.cal_ref:
        cal_ref = pd.read_csv(ROOT / args.cal_ref)
        cal = pd.read_csv(ROOT / args.cal_scores)
        idcol = "ID" if "ID" in cal_ref.columns else "id"
        tcol = "Target" if "Target" in cal_ref.columns else "transcription"
        cal_ref = cal_ref.rename(columns={idcol: "id", tcol: "transcription"})
        cal = cal_ref.merge(cal, on="id", how="inner")
        crows = [pseudo_metrics(r["transcription"], r["prediction"])
                 for _, r in cal.iterrows()]
        cdf = pd.DataFrame(crows)
        print(f"\ncalibration ({len(cdf)} énoncés, labels sains) :")
        print(cdf.describe().round(4).to_string())
        for q in (50, 75, 90):
            print(f"  quantile {q} : seg_err={cdf.seg_err.quantile(q/100):.4f} "
                  f"tser={cdf.tser.quantile(q/100):.4f}")

    # sous-ensembles filtres (tri sur seg_err — robuste au bruit de tons)
    df = df.sort_values("seg_err")
    ref_full = pd.read_csv(ROOT / args.ref_csv)
    for q in [int(x) for x in args.quantiles.split(",")]:
        keep = df.head(int(len(df) * q / 100))
        out = ref_full[ref_full.id.isin(keep.id)]
        out_path = ROOT / "data" / f"Train_uncertain_q{q}.csv"
        out.to_csv(out_path, index=False)
        print(f"q{q} : {len(out)} lignes -> {out_path} "
              f"(seg_err max={keep.seg_err.max():.4f}, "
              f"duree~{out.duration.sum()/3600:.1f} h)")


if __name__ == "__main__":
    main()
