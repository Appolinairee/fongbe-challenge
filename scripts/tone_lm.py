"""LM composite : KenLM syllabique + KenLM tonal (score = syl + gamma * tonal).

Le KenLM tonal est entraîné sur des "tokens tonals" par mot
(voir scripts/build_tone_corpus.py) : chaque mot -> signature tonale de ses
syllabes, ex. "1.0.2". Comme le LM syllabique score mot à mot, le LM tonal
score la même granularité et sa contribution s'ajoute au score global.
"""
import sys
from pathlib import Path

import kenlm
from pyctcdecode.alphabet import Alphabet
from pyctcdecode.constants import LOG_BASE_CHANGE_FACTOR
from pyctcdecode.decoder import BeamSearchDecoderCTC
from pyctcdecode.language_model import AbstractLanguageModel, LanguageModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'data'))
sys.path.insert(0, str(ROOT / 'scripts'))
from build_tone_corpus import word_tone_token  # noqa: E402


class ToneGuidedLM(AbstractLanguageModel):
    """Enrobe un LanguageModel syllabique et ajoute gamma * score d'un KenLM tonal."""

    def __init__(self, syl_lm: LanguageModel, tone_model: "kenlm.Model",
                 gamma: float = 1.0, tone_unk_log10: float = -8.0):
        self.syl = syl_lm
        self.tone = tone_model
        self.gamma = gamma
        self.tone_unk_log10 = tone_unk_log10  # log10, remplace le -100 de kenlm pour les OOV

    @property
    def order(self) -> int:
        return max(self.syl.order, 4)

    def get_start_state(self):
        tone_state = kenlm.State()
        self.tone.BeginSentenceWrite(tone_state)
        return (self.syl.get_start_state(), tone_state)

    def score_partial_token(self, partial_token: str) -> float:
        # un token partiel n'a pas de signature tonale fiable : on délègue au LM syllabique
        return self.syl.score_partial_token(partial_token)

    def reset_params(self, **params):
        self.syl.reset_params(**params)
        if "gamma" in params:
            self.gamma = params["gamma"]

    def _tone_word_score(self, tone_state, token: str, is_last_word: bool):
        end_state = kenlm.State()
        raw = self.tone.BaseScore(tone_state, token, end_state)  # log10
        if token not in self.tone:
            raw = self.tone_unk_log10
        if is_last_word:
            tmp = kenlm.State()
            raw += self.tone.BaseScore(end_state, "</s>", tmp)
        return raw * LOG_BASE_CHANGE_FACTOR * self.gamma, end_state

    def score(self, prev_state, word: str, is_last_word: bool = False):
        syl_state, tone_state = prev_state
        syl_score, syl_end = self.syl.score(syl_state, word, is_last_word=is_last_word)
        token = word_tone_token(word)
        tone_score, tone_end = self._tone_word_score(tone_state, token, is_last_word)
        return syl_score + tone_score, (syl_end, tone_end)


class ConstrainedLM(AbstractLanguageModel):
    """Pénalise les mots hors vocabulaire à la complétion (C6 lexique contraint).

    Contrairement à unk_score_offset, n'affecte que le score du mot complet,
    pas les tokens partiels du beam.
    """

    def __init__(self, lm: AbstractLanguageModel, vocab, oov_penalty: float):
        self.lm = lm
        self.vocab = vocab
        self.oov_penalty = oov_penalty

    @property
    def order(self) -> int:
        return self.lm.order

    def get_start_state(self):
        return self.lm.get_start_state()

    def score_partial_token(self, partial_token: str) -> float:
        return self.lm.score_partial_token(partial_token)

    def reset_params(self, **params):
        self.lm.reset_params(**params)

    def score(self, prev_state, word: str, is_last_word: bool = False):
        s, end = self.lm.score(prev_state, word, is_last_word=is_last_word)
        if word not in self.vocab:
            s += self.oov_penalty
        return s, end


def build_decoder(labels, syl_lm_bin: str, unigrams, alpha: float, beta: float,
                  tone_lm_bin: str = None, gamma: float = 1.0,
                  tone_unk_log10: float = -8.0,
                  unk_score_offset: float = None,
                  oov_penalty: float = None) -> BeamSearchDecoderCTC:
    alphabet = Alphabet.build_alphabet(labels)
    lm_kwargs = dict(alpha=alpha, beta=beta)
    if unk_score_offset is not None:
        lm_kwargs["unk_score_offset"] = unk_score_offset
    syl_lm = LanguageModel(kenlm.Model(syl_lm_bin), unigrams, **lm_kwargs)
    if tone_lm_bin is None:
        lm = syl_lm
    else:
        lm = ToneGuidedLM(syl_lm, kenlm.Model(tone_lm_bin), gamma=gamma,
                          tone_unk_log10=tone_unk_log10)
    if oov_penalty is not None:
        lm = ConstrainedLM(lm, set(unigrams), oov_penalty)
    return BeamSearchDecoderCTC(alphabet, lm)
