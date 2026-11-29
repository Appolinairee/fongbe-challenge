"""Test post-traitement anti-répétition sur des transcriptions KenLM.

Deux granularités : niveau mot (split) et niveau syllabe (score.syllables),
deux modes : delete (garde 1 occurrence) et truncate (coupe la suite).

Usage :
  .venv/bin/python scripts/anti_repetition_test.py \
      --pred lm/val_corpus_relonly_a1.2b3.0.csv \
      --reference val/valid_reference.csv
"""
import argparse
import csv
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
import score as official  # noqa: E402


def dedup_words(words, min_p=2, max_p=8, min_reps=2):
    res = list(words)
    i = 0
    while i < len(res):
        hit = False
        for p in range(min_p, min(max_p, (len(res) - i) // min_reps) + 1):
            pat = res[i:i + p]
            reps = 1
            while i + (reps + 1) * p <= len(res) and res[i + reps * p:i + (reps + 1) * p] == pat:
                reps += 1
            if reps >= min_reps:
                del res[i + p:i + reps * p]
                hit = True
                break
        if not hit:
            i += 1
    return res


def dedup_syls(syls, min_p=2, max_p=15, min_reps=2, mode='delete'):
    res = list(syls)
    i = 0
    while i < len(res):
        hit = False
        for p in range(min_p, min(max_p, (len(res) - i) // min_reps) + 1):
            pat = res[i:i + p]
            reps = 1
            while i + (reps + 1) * p <= len(res) and res[i + reps * p:i + (reps + 1) * p] == pat:
                reps += 1
            if reps >= min_reps:
                if mode == 'delete':
                    del res[i + p:i + reps * p]
                else:
                    del res[i + p:]
                hit = True
                break
        if not hit:
            i += 1
    return res


VOWELS = set("aeiouɛɔə")


def _with_tone(base, tone):
    """Replace la syllabe (base, tone) par du texte : les marques de ton se
    placent juste après la voyelle (pas après un n final ni une consonne)."""
    if not tone:
        return unicodedata.normalize('NFC', base)
    vi = next((i for i, c in enumerate(base) if c in VOWELS), None)
    if vi is None:  # syllabe consonantique : le ton porte sur la consonne
        return unicodedata.normalize('NFC', base) + ''.join(tone)
    return unicodedata.normalize('NFC', base[:vi + 1]) + ''.join(tone) + base[vi + 1:]


def rebuild(syls):
    return ' '.join(_with_tone(b, t) for b, t in syls)


def count_true_loops(rows, refs, p=3):
    """Fichiers avec trigramme de syllabes répété absent de la référence."""
    n = 0
    for r in rows:
        rid = r['id']
        rs = set(tuple(b + '|' + t for b, t in official.syllables(refs.get(rid, ''))[i:i + p])
                 for i in range(max(0, len(official.syllables(refs.get(rid, ''))) - p + 1)))
        hs = [b + '|' + t for b, t in official.syllables(r['transcription'])]
        seen = set()
        bad = False
        for i in range(len(hs) - p + 1):
            g = tuple(hs[i:i + p])
            if g in seen and g not in rs:
                bad = True
                break
            seen.add(g)
        n += bad
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--reference', required=True)
    args = ap.parse_args()

    refs = {r['id']: r['transcription'] for r in official.read_csv(args.reference)}
    rows = list(csv.DictReader(open(args.pred, encoding='utf-8')))
    print('baseline:', round(official.measure([(refs.get(r['id'], ''), r['transcription']) for r in rows])['score'], 4))
    print('vrais trigrammes répétés absents de la réf :', count_true_loops(rows, refs))

    variants = [
        ('mots p>=2', 'words', lambda t: ' '.join(dedup_words(t.split()))),
        ('syl delete p>=3 r>=2', 'syl', lambda t: rebuild(dedup_syls(official.syllables(t), 3, 15, 2, 'delete'))),
        ('syl delete p>=4 r>=2', 'syl', lambda t: rebuild(dedup_syls(official.syllables(t), 4, 15, 2, 'delete'))),
        ('syl delete p>=5 r>=2', 'syl', lambda t: rebuild(dedup_syls(official.syllables(t), 5, 15, 2, 'delete'))),
        ('syl delete p>=6 r>=2', 'syl', lambda t: rebuild(dedup_syls(official.syllables(t), 6, 15, 2, 'delete'))),
        ('syl delete p>=3 r>=3', 'syl', lambda t: rebuild(dedup_syls(official.syllables(t), 3, 15, 3, 'delete'))),
        ('syl truncate p>=5', 'syl', lambda t: rebuild(dedup_syls(official.syllables(t), 5, 15, 2, 'truncate'))),
    ]
    for label, kind, fn in variants:
        hyps = []
        nchg = 0
        for r in rows:
            h = fn(r['transcription'])
            hyps.append(h)
            if kind == 'syl':
                nchg += official.syllables(h) != official.syllables(r['transcription'])
            else:
                nchg += h != r['transcription']
        m = official.measure([(refs.get(r['id'], ''), h) for r, h in zip(rows, hyps)])
        print(f'{label}: score={m["score"]:.4f} TSER={m["TSER"]:.4f} TER={m["TER_conditional"]:.4f} modifiés={nchg}')


if __name__ == '__main__':
    main()
