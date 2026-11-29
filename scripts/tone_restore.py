#!/usr/bin/env python
"""D5 — restauration textuelle des tons par lookup dans lm/lexique_tons.json.

Pour chaque mot de l'hypothèse : forme segmentale -> patron tonal atteste ->
reapplication des marques sur les syllabes. Deterministe (0 ambiguite mesuree
au test 3.1). Les mots absents du lexique ou a nombre de syllabes different
sont laisses tels quels.

Usage : .venv/bin/python scripts/tone_restore.py --in pred.csv --out out.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from normalize import tonal_target  # noqa: E402
from syllabify import syllables  # noqa: E402

TONE_MARK = {"1": "́", "2": "̀", "3": "̌", "4": "̂", "5": "̄"}
VOWELS = frozenset("aeiouɛɔə")


def strip_marks(word: str) -> str:
    return unicodedata.normalize(
        "NFC", "".join(c for c in word if not unicodedata.category(c).startswith("M"))
    )


def restore_word(word: str, lex: dict) -> str:
    """Réapplique le patron tonal du lexique sur les syllabes du mot."""
    seg = strip_marks(word)
    pat = lex.get(seg)
    if pat is None:
        return word
    digits = pat.split(".")
    syls = syllables(word)
    if len(syls) != len(digits):
        return word
    out = []
    for (base, _tone), d in zip(syls, digits):
        if d == "0":
            out.append(base)
            continue
        mark = TONE_MARK.get(d)
        if mark is None:
            out.append(base)
            continue
        # marque sur la derniere voyelle de la base, sinon en fin de base
        # (consonne syllabique : ń, m̀...)
        idx = max((i for i, c in enumerate(base) if c in VOWELS), default=len(base) - 1)
        # base est NFC : la voyelle peut etre suivie de 'n' final -> insérer avant
        pos = idx + 1
        out.append(base[:pos] + mark + base[pos:])
    return "".join(out)


def restore_text(text: str, lex: dict) -> str:
    return " ".join(restore_word(w, lex) for w in tonal_target(text).split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexique", default=str(ROOT / "lm" / "lexique_tons.json"))
    args = ap.parse_args()

    lex = json.load(open(args.lexique, encoding="utf-8"))
    with open(args.inp, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    col = "transcription" if "transcription" in rows[0] else "Target"
    idcol = "id" if "id" in rows[0] else "ID"

    stats = {"mots": 0, "restaures": 0, "oov": 0, "skipped": 0}
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([idcol, "transcription"])
        for r in rows:
            words = tonal_target(r.get(col) or "").split()
            stats["mots"] += len(words)
            for word in words:
                seg = strip_marks(word)
                pat = lex.get(seg)
                if pat is None:
                    stats["oov"] += 1
                elif len(pat.split(".")) != len(syllables(word)):
                    stats["skipped"] += 1
                else:
                    stats["restaures"] += 1
            w.writerow([r[idcol], restore_text(r.get(col) or "", lex)])
    print(stats)


if __name__ == "__main__":
    main()
