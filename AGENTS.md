# Règles du projet Fongbe ASR

## Soumissions Zindi — INTERDICTION STRICTE

- **AUCUNE soumission sur Zindi tant qu'une amélioration n'est pas validée localement** sur le jeu de validation (300 voix, `val/valid_reference.csv`, score officiel `data/score.py`).
- Pas de soumission "pour voir", "pour tester" ou "pour information".
- Une soumission n'est autorisée que si le gain est mesuré et reproductible en local.
- Les soumissions déjà faites restent dans l'historique ; ne jamais écraser les artefacts (modèles, logits, scripts, CSV) — tout est versionné.

## Artefacts volumineux (modèles, zips)

- Tout poids de modèle, archive ou gros binaire va dans `.gitignore` — jamais commité (voir `ckpt_hf/`, `lm/lm.bin`, etc.).
