"""Analyse fine des erreurs KenLM sur la val : alignement syllabe par syllabe.

Usage: .venv/bin/python scripts/analyze_errors.py --pred lm/kenlm_val_a11.csv \
    --reference val/valid_reference.csv
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
import score as official  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402


def syl_str(s):
    return [b + "|" + t for b, t in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()

    refs = {r["id"]: r["transcription"] for r in official.read_csv(args.reference)}
    preds = {r["id"]: r["transcription"] for r in official.read_csv(args.pred)}

    cat = Counter()               # delete, insert, sub_base, sub_tone, sub_both
    base_conf = Counter()         # (ref_base -> hyp_base)
    tone_conf = Counter()         # (ref_tone -> hyp_tone)
    per_tone_err = Counter(); per_tone_tot = Counter()
    n_ref = n_hyp = n_files = 0
    worst = []
    rep_files = 0

    for rid, ref in refs.items():
        hyp = preds.get(rid, "")
        r, h = official.syllables(ref), official.syllables(hyp)
        n_ref += len(r); n_hyp += len(h); n_files += 1
        # répétition : hyp contient 2x le même trigramme de syllabes
        hs = syl_str(h)
        if len(hs) >= 6:
            grams = Counter(tuple(hs[i:i+3]) for i in range(len(hs)-2))
            if grams and grams.most_common(1)[0][1] >= 2:
                rep_files += 1
        d = Levenshtein.distance(syl_str(r), syl_str(h))
        worst.append((d, rid, ref, hyp))

        for op in Levenshtein.opcodes(syl_str(r), syl_str(h)):
            tag = op.tag
            if tag == "equal":
                for k in range(op.src_end - op.src_start):
                    i, j = op.src_start + k, op.dest_start + k
                    tr, th = r[i][1], h[j][1]
                    cat_tone = "+".join(official.TONES[x] for x in tr) or "unmarked"
                    per_tone_tot[cat_tone] += 1
                    if tr != th:
                        per_tone_err[cat_tone] += 1
                        tone_conf[(tr, th)] += 1
                continue
            if tag == "delete":
                cat["delete"] += op.src_end - op.src_start
                for i in range(op.src_start, op.src_end):
                    tone_conf[(r[i][1], "<del>")] += 1
            elif tag == "insert":
                cat["insert"] += op.dest_end - op.dest_start
                for j in range(op.dest_start, op.dest_end):
                    tone_conf[("<ins>", h[j][1])] += 1
            else:  # replace
                for k in range(min(op.src_end - op.src_start, op.dest_end - op.dest_start)):
                    i, j = op.src_start + k, op.dest_start + k
                    rb, hb = r[i][0], h[j][0]
                    rt, ht = r[i][1], h[j][1]
                    if rb != hb:
                        cat["sub_base"] += 1
                        base_conf[(rb, hb)] += 1
                        tone_conf[(rt, ht)] += 1 if rt != ht else 0
                    elif rt != ht:
                        cat["sub_tone"] += 1
                        tone_conf[(rt, ht)] += 1
                extra = abs((op.src_end - op.src_start) - (op.dest_end - op.dest_start))
                cat["delete" if op.src_end - op.src_start > op.dest_end - op.dest_start else "insert"] += extra

    total_err = sum(v for k, v in cat.items())
    print(f"=== {n_files} fichiers · {n_ref} syllabes ref · {n_hyp} hyp · {total_err} erreurs ({total_err/max(1,n_ref)*100:.1f}%) ===")
    print(f"fichiers avec trigramme répété ≥2x : {rep_files}")
    print("\n--- Répartition ---")
    for k in ["sub_base", "sub_tone", "delete", "insert"]:
        print(f"  {k:10s} {cat[k]:5d}  ({cat[k]/max(1,total_err)*100:.1f}%)")
    print(f"  {'TOTAL':10s} {total_err:5d}")

    print("\n--- Top confusions de base (ref -> hyp) ---")
    for (rb, hb), n in base_conf.most_common(args.top):
        print(f"  {rb:12s} -> {hb:12s} {n}")

    print("\n--- Confusions de ton (sur syllabes à base correcte) ---")
    tone_sub = Counter()
    for (rt, ht), n in tone_conf.items():
        if rt not in ("<del>", "<ins>") and ht not in ("<del>", "<ins>"):
            tone_sub[(rt, ht)] += n
    for (rt, ht), n in tone_sub.most_common(20):
        print(f"  {rt or 'unmarked':10s} -> {ht or 'unmarked':10s} {n}")

    print("\n--- TER par ton (base correcte) ---")
    for t in sorted(per_tone_tot):
        print(f"  {t:10s} {per_tone_err[t]}/{per_tone_tot[t]} = {per_tone_err[t]/per_tone_tot[t]*100:.1f}%")

    print("\n--- 15 pires fichiers ---")
    for d, rid, ref, hyp in sorted(worst, reverse=True)[:15]:
        print(f"\n[{d} err] {rid}\n  REF: {ref[:160]}\n  HYP: {hyp[:160]}")


if __name__ == "__main__":
    main()
