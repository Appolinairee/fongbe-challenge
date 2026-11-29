#!/usr/bin/env python
"""Construit lm/lexique_tons.json : forme segmentale -> patron tonal.

Corrige le bug de tone_stats.py : les marques combinerent sont category 'Mn'
(pas 'M') — le stripping doit utiliser startswith('M').

En cas de collision (meme segmental, plusieurs patrons) on garde le patron
le plus frequent et on le signale.

Usage : .venv/bin/python scripts/build_tone_lexicon.py [csv ...] [--out lm/lexique_tons.json]
"""
from __future__ import annotations

import csv
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from normalize import tonal_target  # noqa: E402
from syllabify import syllables  # noqa: E402

TONE_DIGIT = {"́": "1", "̀": "2", "̌": "3", "̂": "4", "̄": "5"}


def strip_marks(word: str) -> str:
    return unicodedata.normalize(
        "NFC", "".join(c for c in word if not unicodedata.category(c).startswith("M"))
    )


def word_pattern(word: str) -> str:
    return ".".join(
        "".join(TONE_DIGIT.get(t, "") for t in tone) or "0"
        for _base, tone in syllables(word)
    )


def main() -> None:
    out = str(ROOT / "lm" / "lexique_tons.json")
    if "--out" in sys.argv:
        i = sys.argv.index("--out")
        out = sys.argv[i + 1]
        sys.argv = sys.argv[:i] + sys.argv[i + 2 :]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    csvs = args or [
        str(ROOT / "data" / "Train_reliable.csv"),
        str(ROOT / "data" / "Train_religious.csv"),
    ]

    lexeme_pat: dict[str, Counter] = {}
    n_words = 0
    for csv_path in csvs:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for w in tonal_target(row.get("transcription") or "").split():
                    pat = word_pattern(w)
                    if not pat:
                        continue
                    n_words += 1
                    lexeme_pat.setdefault(strip_marks(w), Counter())[pat] += 1

    lex, conflicts = {}, 0
    for seg, pats in lexeme_pat.items():
        pat, cnt = pats.most_common(1)[0]
        lex[seg] = pat
        if len(pats) > 1:
            conflicts += 1

    Path(out).write_text(json.dumps(lex, ensure_ascii=False, sort_keys=True))
    print(f"{len(lex)} formes <- {n_words} mots ({len(csvs)} csv) -> {out}")
    print(f"conflits segmental->tonal : {conflicts}")


if __name__ == "__main__":
    main()
