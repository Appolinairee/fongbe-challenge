"""Model soup (E5) : moyenne pondérée de state_dicts safetensors de même archi.

Chargement paresseux (safe_open) pour rester sous ~3 Go de RAM.

Usage:
  .venv/bin/python scripts/soup_models.py \
      --models ckpt_hf/v2_kaggle/outputs/w2vbert/model /tmp/kout_v4_model/outputs/w2vbert/model \
      --weights 0.5 0.5 --out ckpt_hf/soup_v2_v4
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="dossiers HF (model.safetensors)")
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dirs = [Path(d) for d in args.models]
    n = len(dirs)
    weights = args.weights or [1.0 / n] * n
    assert len(weights) == n and abs(sum(weights) - 1.0) < 1e-6, "poids doivent sommer à 1"

    handles = [safe_open(str(d / "model.safetensors"), framework="pt") for d in dirs]
    keys = sorted(set().union(*[set(h.keys()) for h in handles]))
    # une clé absente d'un modèle = param non sauvegardé (ex. masked_spec_embed)
    # -> on la prend du premier modèle qui l'a, sans moyenne

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "model.safetensors"

    # save_file exige un dict complet : on accumule par tenseur dans un dict
    # mais on le remplit tensor par tensor -> pic = taille du modèle final seulement
    # astuce : safetensors.save_file n'accepte pas de writer streaming simple,
    # on garde donc un dict de tenseurs (2,3 Go) — acceptable.
    soup = {}
    for i, k in enumerate(keys):
        present = [(h, w) for h, w in zip(handles, weights) if k in h.keys()]
        if len(present) == 1:
            soup[k] = present[0][0].get_tensor(k)
            continue
        wsum = sum(w for _, w in present)
        acc = None
        for h, w in present:
            t = h.get_tensor(k)
            acc = t * (w / wsum) if acc is None else acc + t * (w / wsum)
        soup[k] = acc
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(keys)} tenseurs", flush=True)

    save_file(soup, str(tmp), metadata={"format": "pt"})
    del soup
    for f in dirs[0].iterdir():
        if f.name != "model.safetensors":
            shutil.copy2(f, out / f.name)
    print("soup écrit dans", out)


if __name__ == "__main__":
    main()
