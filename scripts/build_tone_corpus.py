"""Extrait un corpus de "tokens tonals" depuis les transcriptions Fongbe.

Chaque mot orthographique -> un token = une signature tonale par syllabe,
séparées par "." : 1=high(acute) 2=low(grave) 3=rising(caron) 4=falling 5=mid 0=non marqué.
Ex. "nɔ́ dó mɛ" -> "1.0 1 0" (3 lignes de tokens, un par mot).

Sortie : une ligne par énoncé, tokens séparés par espace (un token par mot),
prêt pour lmplz. Usage :

    .venv/bin/python scripts/build_tone_corpus.py data/Train_reliable.csv /tmp/corpus_tone.txt
    .venv/bin/python scripts/build_tone_corpus.py data/Train_reliable.csv data/Train_religious.csv /tmp/corpus_tone_relrel.txt
"""
import csv
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
from syllabify import syllables, tonal_target  # noqa: E402

TONE_DIGIT = {"́": "1", "̀": "2", "̌": "3", "̂": "4", "̄": "5"}


def word_tone_token(word: str) -> str:
    """Signature tonale d'un mot : '1.0.2' (une syllabe = un champ)."""
    parts = []
    for _base, tone in syllables(word):
        sig = "".join(TONE_DIGIT.get(t, "") for t in tone) or "0"
        parts.append(sig)
    return ".".join(parts) if parts else "0"


def utterance_tone_tokens(text: str) -> str:
    return " ".join(word_tone_token(w) for w in tonal_target(text or "").split())


def main():
    out_path = Path(sys.argv[-1])
    n_lines = 0
    with out_path.open('w', encoding='utf-8') as out:
        for csv_path in sys.argv[1:-1]:
            with open(csv_path, encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    toks = utterance_tone_tokens(row.get('transcription', ''))
                    if toks:
                        out.write(toks + '\n')
                        n_lines += 1
    print(f'{n_lines} énoncés -> {out_path}')


if __name__ == '__main__':
    main()
