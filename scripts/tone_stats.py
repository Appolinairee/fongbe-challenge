#!/usr/bin/env python
"""Test 3.1 — caracteriser les regularites tonales du corpus fiable.

Extrait les signatures tonales par mot depuis les transcriptions, puis mesure :
- distribution unigramme des tons (par syllabe)
- distribution des patrons tonals de mots (top-N, couverture)
- ambiguites tonales du lexique (meme forme segmentale, plusieurs patrons)
- transitions de tons intra-mot et inter-mots (bigrammes), lift vs independance
- transitions absentes = candidates "impossibles" pour C2 (KenLM contraint)

Usage : .venv/bin/python scripts/tone_stats.py [csv ...] [--json sortie.json]
"""
from __future__ import annotations

import csv
import json
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from syllabify import syllables, tonal_target  # noqa: E402

TONE_DIGIT = {"́": "1", "̀": "2", "̌": "3", "̂": "4", "̄": "5"}
VOWELS = frozenset("aeiou") | {"ɔ", "ɖ", "ɛ"}


def word_signature(word: str) -> tuple[str, ...]:
    """Une syllabe = un chiffre de ton ('0' = non marque)."""
    return tuple(
        "".join(TONE_DIGIT.get(t, "") for t in tone) or "0"
        for _base, tone in syllables(word)
    )


def strip_tone_marks(word: str) -> str:
    """Forme segmentale : lettres seules (NFC pour lisibilite)."""
    return unicodedata.normalize(
        "NFC", "".join(c for c in word if not unicodedata.category(c).startswith("M"))
    )


def entropy(counter: Counter) -> float:
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values() if c)


def lift_table(pair_counts: Counter, unigram: Counter, n: int, min_count: int):
    """Retourne les transitions tries par lift decroissant."""
    rows = []
    for (a, b), c in pair_counts.items():
        if c < min_count:
            continue
        exp = unigram[a] * unigram[b] / n
        rows.append((a, b, c, c / exp if exp else float("inf")))
    rows.sort(key=lambda r: -r[3])
    return rows


def main() -> None:
    json_out = None
    if "--json" in sys.argv:
        i = sys.argv.index("--json")
        json_out = sys.argv[i + 1]
        sys.argv = sys.argv[:i] + sys.argv[i + 2 :]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    csvs = args or [str(ROOT / "data" / "Train_reliable.csv")]

    syl_tone = Counter()          # ton par syllabe
    word_pat = Counter()          # patron tonal du mot (tuple->str)
    word_count = Counter()        # occurrences par patron
    lexeme_pat = {}               # forme segmentale -> Counter de patrons
    lexeme_count = Counter()      # occurrences par forme segmentale
    intra = Counter()             # transition ton_i -> ton_{i+1} dans un mot
    intra_ctx = Counter()         # contexte (position relative) pour intra
    inter = Counter()             # dernier ton mot -> premier ton mot suivant
    syl_in_word = Counter()       # (rang, ton) pour profil positionnel
    word_len = Counter()          # nombre de syllabes par mot
    n_utt = n_words = n_syl = 0

    for csv_path in csvs:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                text = tonal_target(row.get("transcription") or "")
                words = text.split()
                if not words:
                    continue
                n_utt += 1
                prev_last = None
                for w in words:
                    sig = word_signature(w)
                    if not sig:
                        continue
                    n_words += 1
                    pat = ".".join(sig)
                    word_pat[pat] += 1
                    word_count[pat] += 1
                    word_len[len(sig)] += 1
                    seg = strip_tone_marks(w)
                    lexeme_pat.setdefault(seg, Counter())[pat] += 1
                    lexeme_count[seg] += 1
                    # tons par syllabe + transitions intra-mot
                    for i, t in enumerate(sig):
                        syl_tone[t] += 1
                        n_syl += 1
                        syl_in_word[(i + 1, t)] += 1
                        if i:
                            intra[(sig[i - 1], t)] += 1
                            intra_ctx[(i, sig[i - 1], t)] += 1
                    # transition inter-mots
                    if prev_last is not None:
                        inter[(prev_last, sig[0])] += 1
                    prev_last = sig[-1]

    print(f"== Corpus : {n_utt} énoncés, {n_words} mots, {n_syl} syllabes ==")

    # 1. Unigramme des tons
    print("\n-- Distribution des tons par syllabe --")
    for t, c in syl_tone.most_common():
        print(f"  ton {t or '(vide)'}: {c:>8} ({100*c/n_syl:.1f} %)" if t else f"  vide: {c:>8}")
    H1 = entropy(syl_tone)
    print(f"  entropie unigramme : {H1:.3f} bits")

    # 2. Patrons tonals de mots
    print("\n-- Patrons tonals de mots --")
    print(f"  types distincts : {len(word_pat)}")
    cum = 0
    for k in (10, 50, 100, 500, 1000):
        top = word_pat.most_common(k)
        cum = sum(c for _, c in top)
        print(f"  top {k:>5} : {cum:>8} occurrences ({100*cum/n_words:.1f} %)")
    print("  top 20 :", ", ".join(f"{p}({c})" for p, c in word_pat.most_common(20)))
    print("  longueurs de mots (syllabes) :", dict(sorted(word_len.items())))

    # 3. Ambiguïté tonale du lexique
    n_types = len(lexeme_count)
    amb_types = sum(1 for s, c in lexeme_pat.items() if len(c) > 1)
    amb_tok = sum(lexeme_count[s] for s, c in lexeme_pat.items() if len(c) > 1)
    print("\n-- Ambiguïté tonale (même segmental, plusieurs patrons) --")
    print(f"  types segmentaux : {n_types}")
    print(f"  types ambigus   : {amb_types} ({100*amb_types/n_types:.1f} %)")
    print(f"  tokens ambigus  : {amb_tok} ({100*amb_tok/n_words:.1f} %)")
    worst = sorted(((s, c) for s, c in lexeme_pat.items() if len(c) > 1),
                   key=lambda x: -sum(x[1].values()))[:10]
    for s, c in worst:
        print(f"    {s} : {dict(c.most_common(4))}")

    # 4. Transitions intra-mot
    print("\n-- Transitions intra-mot (bigrammes de tons) --")
    n_intra = sum(intra.values())
    for a, b, c, l in lift_table(intra, syl_tone, n_intra, 50)[:15]:
        print(f"  {a}->{b}: {c:>7}  lift {l:5.2f}")
    print("  ... transitions les MOINS attestées (hors les rares) :")
    rows = lift_table(intra, syl_tone, n_intra, 200)
    for a, b, c, l in sorted(rows, key=lambda r: r[3])[:15]:
        print(f"  {a}->{b}: {c:>7}  lift {l:5.2f}")
    # transitions totalement absentes parmi les tons fréquents
    present = set(intra)
    tones = [t for t, _ in syl_tone.most_common()]
    absent = [(a, b) for a in tones for b in tones if (a, b) not in present]
    print(f"  transitions absentes (tons fréquents) : {len(absent)}/{len(tones)**2}")
    print("   ", " ".join(f"{a}{b}" for a, b in absent[:40]))

    # 5. Transitions inter-mots
    print("\n-- Transitions inter-mots (dernier ton -> premier ton) --")
    n_inter = sum(inter.values())
    print(f"  {n_inter} transitions")
    for a, b, c, l in lift_table(inter, syl_tone, n_inter, 50)[:15]:
        print(f"  {a}->{b}: {c:>7}  lift {l:5.2f}")
    print("  les moins attestées :")
    rows_i = lift_table(inter, syl_tone, n_inter, 200)
    for a, b, c, l in sorted(rows_i, key=lambda r: r[3])[:15]:
        print(f"  {a}->{b}: {c:>7}  lift {l:5.2f}")
    present_i = set(inter)
    absent_i = [(a, b) for a in tones for b in tones if (a, b) not in present_i]
    print(f"  transitions absentes : {len(absent_i)}/{len(tones)**2}")
    print("   ", " ".join(f"{a}{b}" for a, b in absent_i[:40]))

    # 6. Profil positionnel (1re / dernière syllabe du mot)
    print("\n-- Profil positionnel --")
    first = Counter(); last = Counter()
    for pat, c in word_pat.items():
        parts = pat.split(".")
        first[parts[0]] += c
        last[parts[-1]] += c
    print("  1re syllabe :", dict(first.most_common()))
    print("  der. syllabe :", dict(last.most_common()))

    if json_out:
        data = {
            "n_utt": n_utt, "n_words": n_words, "n_syl": n_syl,
            "syl_tone": dict(syl_tone.most_common()),
            "word_pat_top": word_pat.most_common(500),
            "intra_top": lift_table(intra, syl_tone, n_intra, 20)[:200],
            "inter_top": lift_table(inter, syl_tone, n_inter, 20)[:200],
            "lexique_ambigus": {
                s: dict(c.most_common()) for s, c in lexeme_pat.items() if len(c) > 1
            },
        }
        Path(json_out).write_text(json.dumps(data, ensure_ascii=False, indent=1))
        print(f"\nJSON -> {json_out}")


if __name__ == "__main__":
    main()
