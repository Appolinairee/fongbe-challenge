#!/usr/bin/env python3
"""Test B1 — Dynamic Layer Selection (LREC 2026) implémenté fidèlement.

Architecture (papier : Bengono Obiang et al., LREC 2026) :
    hidden_states[0..24] --softmax(lambda/T)--> somme ponderee
        --> adapter (conv stride 2, du modele) --> BiGRU --> Linear --> CTC

Modes :
    --mode sum   : poids de couches APPIS (25 lambda, T=1.0) — la methode du papier
    --mode last  : seule la derniere couche (L24) — baseline controlee, meme decodeur

L'encodeur est fine-tune end-to-end (comme le papier : aucune couche gelee),
sauf si --freeze-encoder (variante diagnostique rapide).

Donnees/recette identiques a train_w2vbert.py (Train_reliable seul, memes
hyperparametres par defaut) pour comparaison directe avec v2 = 0.1354.

Usage (Kaggle) :
    python train_layersum.py --data-dir /kaggle/working/fongbe \
        --work-dir /kaggle/working/outputs/layersum \
        --sync-dir ... --mode sum --max-steps 4000
"""

import argparse
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    SeamlessM4TFeatureExtractor,
    Wav2Vec2BertModel,
    Wav2Vec2BertProcessor,
    Wav2Vec2CTCTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_w2vbert import (  # noqa: E402  machinery de checkpoint/sync reutilisee
    Syncer, HfSyncer, RcloneSyncer, save_checkpoint, prune_checkpoints,
    latest_checkpoint, latest_hf_checkpoint, latest_rclone_checkpoint,
    atomic_copy, _step_of,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--sync-dir", default=None)
    p.add_argument("--hf-repo", default=None)
    p.add_argument("--sync-remote", default=None)
    p.add_argument("--base-model", default="facebook/w2v-bert-2.0")
    p.add_argument("--mode", choices=["sum", "last"], default="sum",
                   help="sum = layer-sum appris (papier) ; last = L24 seul (baseline)")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="Encodeur gele : n'entraine que lambda + BiGRU + tete (test rapide)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gru-hidden", type=int, default=512)
    p.add_argument("--gru-layers", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=None,
                   help="LR separe pour lambda+BiGRU+tete (defaut: --learning-rate)")
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--n-validation", type=int, default=300)
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--keep-checkpoints", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--mask-time-prob", type=float, default=0.0)
    p.add_argument("--mask-feature-prob", type=float, default=0.0)
    return p.parse_args()


class LayerSumCTC(nn.Module):
    """w2v-bert-2.0 -> (layer-sum | L24) -> adapter -> BiGRU -> Linear -> CTC."""

    def __init__(self, base_model, mode, temperature, gru_hidden, gru_layers,
                 vocab_size, pad_token_id, mask_time_prob=0.0, mask_feature_prob=0.0):
        super().__init__()
        self.mode = mode
        self.wav2vec2_bert = Wav2Vec2BertModel.from_pretrained(
            base_model,
            mask_time_prob=mask_time_prob,
            mask_feature_prob=mask_feature_prob,
            apply_spec_augment=(mask_time_prob > 0 or mask_feature_prob > 0),
            add_adapter=True,
        )
        n_layers = self.wav2vec2_bert.config.num_hidden_layers + 1
        self.layer_logits = nn.Parameter(torch.zeros(n_layers)) if mode == "sum" else None
        self.temperature = temperature
        hidden = self.wav2vec2_bert.config.hidden_size  # 1024
        self.gru = nn.GRU(hidden, gru_hidden, num_layers=gru_layers,
                          batch_first=True, bidirectional=True,
                          dropout=0.1 if gru_layers > 1 else 0.0)
        self.head = nn.Linear(gru_hidden * 2, vocab_size)
        self.pad_token_id = pad_token_id

    def forward(self, input_features, attention_mask, labels=None,
                labels_lengths=None):
        out = self.wav2vec2_bert(
            input_features=input_features, attention_mask=attention_mask,
            output_hidden_states=True, return_dict=True)
        hs = out.hidden_states  # tuple de 25 tenseurs [B,T,1024] pre-adapter
        self._dbg = {}
        if self.mode == "sum":
            w = torch.softmax(self.layer_logits / self.temperature, dim=0)
            stacked = torch.stack(hs, dim=0).float()   # [25,B,T,D] fp32
            h = torch.einsum("l,lbtd->btd", w, stacked)
        else:
            h = hs[-1]
        self._dbg["h"] = h
        # adapter : conv stride 2, lengths recalculees depuis le mask
        try:
            h_ad = self.wav2vec2_bert.adapter(h, attention_mask=attention_mask)
        except TypeError:
            h_ad = self.wav2vec2_bert.adapter(h)
        self._dbg["h_ad"] = h_ad
        gru_out, _ = self.gru(h_ad)
        self._dbg["gru"] = gru_out
        logits = self.head(gru_out)                    # [B,T',V]
        self._dbg["logits"] = logits

        if labels is None:
            return {"logits": logits}

        # longueurs post-adapter (meme formule que layer_probe.py)
        cfg = self.wav2vec2_bert.config
        vlen = attention_mask.sum(-1).float()
        for _ in range(cfg.num_adapter_layers):
            vlen = (vlen + 2 * (cfg.adapter_kernel_size // 2)
                    - cfg.adapter_kernel_size) / cfg.adapter_stride + 1
        input_lengths = vlen.long().clamp(min=1)

        # loss CTC en fp32 : log_softmax/ctc_loss en fp16 produisent des nan
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=False):
            log_probs = torch.log_softmax(
                logits.float().transpose(0, 1), dim=-1)  # [T',B,V]
            targets = labels.to(torch.long)
            target_lengths = (targets != -100).sum(-1)
            targets = targets[targets != -100]
            loss = nn.functional.ctc_loss(
                log_probs, targets, input_lengths, target_lengths,
                blank=self.pad_token_id, reduction="mean", zero_infinity=True)
        return {"loss": loss, "logits": logits}

    def nan_report(self):
        """Identifie le premier tenseur non fini dans le forward."""
        try:
            stages = getattr(self, "_dbg", {})
            bad = [k for k, v in stages.items()
                   if isinstance(v, torch.Tensor)
                   and not torch.isfinite(v).all().item()]
            extra = ""
            if self.layer_logits is not None:
                w = torch.softmax(self.layer_logits, dim=0)
                if not torch.isfinite(w).all().item():
                    extra = " | λ non finies"
            if "layer_logits" in str(bad) or extra:
                pass
            print(f"🔬 nan_report: étapes non finies = {bad or 'aucune'}{extra}",
                  flush=True)
            lw = getattr(self, "layer_logits", None)
            if lw is not None and not torch.isfinite(lw).all().item():
                print("🔬 layer_logits:", lw.detach().cpu().tolist(), flush=True)
        except Exception as e:
            print("nan_report error:", e, flush=True)

    def transcribe_logits(self, logits):
        """Greedy CTC decode : argmax + collapse repeats + retire blank."""
        ids = logits.argmax(-1).cpu()
        out = []
        for row in ids:
            prev, chars = -1, []
            for t in row.tolist():
                if t != prev and t != self.pad_token_id:
                    chars.append(t)
                prev = t
            out.append(chars)
        return out


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    work_dir = Path(args.work_dir)
    local_ckpt = work_dir / "checkpoints"
    work_dir.mkdir(parents=True, exist_ok=True)

    syncers = []
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    sync_ckpt = sync_dir / "checkpoints" if sync_dir else None
    if sync_dir:
        syncers.append(Syncer(sync_dir))
    if args.hf_repo:
        try:
            syncers.append(HfSyncer(args.hf_repo))
            print(f"sync HF → {args.hf_repo}", flush=True)
        except Exception as e:
            print(f"⚠️  HF sync indisponible ({e})", flush=True)
    if args.sync_remote:
        try:
            from train_w2vbert import _rclone
            _rclone("listremotes", check=True)
            syncers.append(RcloneSyncer(args.sync_remote))
            print(f"sync rclone → {args.sync_remote}", flush=True)
        except Exception as e:
            print(f"⚠️  rclone indisponible ({e}) — ignoré", flush=True)

    if not torch.cuda.is_available():
        sys.exit("⛔ CUDA indisponible — GPU requis.")
    device = "cuda"
    print(f"device: {device} {torch.cuda.get_device_name(0)} | mode={args.mode} "
          f"| freeze={args.freeze_encoder}", flush=True)

    sys.path.insert(0, str(data_dir))
    from normalize import tonal_target  # noqa: E402

    # ---------- Donnees (identique a v2 : Train_reliable seul) ----------
    reliable = pd.read_csv(data_dir / "Train_reliable.csv")
    reliable["target"] = reliable.transcription.map(tonal_target).str.strip()
    reliable["wav"] = reliable.audio_path.map(lambda p: str(data_dir / p))
    available = reliable[reliable.wav.map(lambda p: Path(p).exists())
                         & (reliable.target != "")]
    train_df = available[(available.recommended_validation == 0)
                         & (available.duration <= args.max_seconds)]
    valid_df = available[available.recommended_validation == 1]
    valid_df = valid_df.sample(min(args.n_validation, len(valid_df)),
                               random_state=args.seed)
    print(f"train: {len(train_df):,} utts, {train_df.duration.sum()/3600:.1f} h | "
          f"valid: {len(valid_df)} utts", flush=True)

    # ---------- Tokenizer (identique a v2 -> meme vocab.json) ----------
    chars = sorted(set("".join(train_df.target)) - {" "})
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["|"] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    vocab_path = work_dir / "vocab.json"
    if not vocab_path.exists():
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False))
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_path), unk_token="[UNK]",
                                     pad_token="[PAD]", word_delimiter_token="|",
                                     bos_token=None, eos_token=None)

    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(args.base_model)
    processor = Wav2Vec2BertProcessor(feature_extractor=feature_extractor,
                                      tokenizer=tokenizer)

    def load_audio(path):
        import soundfile as sf
        audio, sr = sf.read(path, dtype="float32")
        assert sr == 16000, path
        return audio if audio.ndim == 1 else audio.mean(axis=1)

    class SpeechSet(Dataset):
        def __init__(self, df, with_labels=True):
            self.paths = df.wav.tolist()
            self.texts = df.target.tolist() if with_labels else None

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            item = {"input_features": feature_extractor(
                load_audio(self.paths[i]), sampling_rate=16000).input_features[0]}
            if self.texts is not None:
                item["labels"] = tokenizer(self.texts[i]).input_ids
            return item

    def collate(items):
        batch = processor.pad([{"input_features": x["input_features"]}
                               for x in items], padding=True, return_tensors="pt")
        if "labels" in items[0]:
            labels = processor.pad(labels=[{"input_ids": x["labels"]}
                                           for x in items],
                                   padding=True, return_tensors="pt")
            batch["labels"] = labels["input_ids"].masked_fill(
                labels.attention_mask.ne(1), -100)
        return batch

    def length_batches(durations, batch_size, shuffle):
        order = np.argsort(durations)
        batches = [order[i:i + batch_size].tolist()
                   for i in range(0, len(order), batch_size)]
        if shuffle:
            random.shuffle(batches)
        return batches

    # ---------- Modele ----------
    model = LayerSumCTC(args.base_model, args.mode, args.temperature,
                        args.gru_hidden, args.gru_layers, len(tokenizer),
                        tokenizer.pad_token_id,
                        mask_time_prob=args.mask_time_prob,
                        mask_feature_prob=args.mask_feature_prob).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{n_params:.0f} M parameters", flush=True)

    if args.freeze_encoder:
        for p in model.wav2vec2_bert.parameters():
            p.requires_grad = False
        # adapter est dans wav2vec2_bert -> gele aussi ; on n'entraine que
        # layer_logits + gru + head
        print("encodeur+adapter geles — params actifs : "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f} M",
              flush=True)
    try:
        model.wav2vec2_bert.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        print("gradient checkpointing actif", flush=True)
    except Exception as e:
        print(f"⚠️ gradient checkpointing indisponible ({e})", flush=True)

    head_params = (list(model.gru.parameters()) + list(model.head.parameters())
                   + ([model.layer_logits] if model.layer_logits is not None else []))
    enc_params = [p for p in model.wav2vec2_bert.parameters() if p.requires_grad]
    head_lr = args.head_lr if args.head_lr is not None else args.learning_rate
    try:
        from bitsandbytes.optim import AdamW8bit
        opt1 = AdamW8bit(enc_params, lr=args.learning_rate, weight_decay=0.0)
        opt2 = AdamW8bit(head_params, lr=head_lr, weight_decay=0.0)
        print("optimiseur: 2x AdamW8bit (encodeur / tete)", flush=True)
        optimizers = [opt1, opt2]
    except Exception as e:
        opt1 = torch.optim.AdamW(enc_params, lr=args.learning_rate, weight_decay=0.0)
        opt2 = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=0.0)
        print(f"optimiseur: 2x AdamW ({e})", flush=True)
        optimizers = [opt1, opt2]
    scheduler = get_linear_schedule_with_warmup(
        optimizers[0], args.warmup_steps, args.max_steps)
    scheduler2 = get_linear_schedule_with_warmup(
        optimizers[1], args.warmup_steps, args.max_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")

    # ---------- Reprise ----------
    step, start_time = 0, time.time()
    if not args.no_resume:
        ckpt = latest_checkpoint(local_ckpt, sync_ckpt)
        if args.hf_repo:
            hf_ckpt = latest_hf_checkpoint(args.hf_repo, work_dir)
            if hf_ckpt and (ckpt is None or _step_of(hf_ckpt) > _step_of(ckpt)):
                ckpt = hf_ckpt
        if args.sync_remote:
            from train_w2vbert import latest_rclone_checkpoint
            rc_ckpt = latest_rclone_checkpoint(args.sync_remote, local_ckpt)
            if rc_ckpt and (ckpt is None or _step_of(rc_ckpt) > _step_of(ckpt)):
                ckpt = rc_ckpt
        if ckpt is not None:
            if ckpt.parent == sync_ckpt:
                local_ckpt.mkdir(parents=True, exist_ok=True)
                atomic_copy(ckpt, local_ckpt / ckpt.name)
                ckpt = local_ckpt / ckpt.name
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            for opt, key in zip(optimizers, ("optimizer", "optimizer2")):
                try:
                    opt.load_state_dict(state[key])
                except Exception as e:
                    print(f"⚠️ état optim {key} non restauré ({e})", flush=True)
            try:
                scheduler.load_state_dict(state["scheduler"])
                scheduler2.load_state_dict(state["scheduler2"])
            except Exception:
                pass
            scaler.load_state_dict(state["scaler"])
            try:
                random.setstate(state["rng"]["python"])
                np.random.set_state(state["rng"]["numpy"])
                t = state["rng"]["torch"]
                if not torch.is_tensor(t):
                    t = torch.tensor(t, dtype=torch.uint8)
                torch.set_rng_state(t)
                if device == "cuda" and state["rng"].get("cuda") is not None:
                    c = state["rng"]["cuda"]
                    torch.cuda.set_rng_state(c if torch.is_tensor(c)
                                             else torch.tensor(c, dtype=torch.uint8))
            except Exception:
                pass
            step = state["step"]
            del state
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"↻ reprise depuis {ckpt.name} (step {step})", flush=True)

    # ---------- Boucle ----------
    print(f"=== TRAINING {step} → {args.max_steps} steps ===", flush=True)
    model.train()
    micro, running = 0, []
    consec_bad = 0
    all_failed = lambda: bool(syncers) and all(s.failed for s in syncers)
    any_pending = lambda p: any(s.is_pending(p) for s in syncers)
    total_q = lambda: sum(s._q.qsize() for s in syncers)

    def save_all(step_):
        """Checkpoint unique : modele + 2 optimiseurs + 2 schedulers + scaler + rng."""
        path = local_ckpt / f"step_{step_}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({
            "step": step_,
            "model": model.state_dict(),
            "optimizer": optimizers[0].state_dict(),
            "optimizer2": optimizers[1].state_dict(),
            "scheduler": scheduler.state_dict(),
            "scheduler2": scheduler2.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": {"python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if device == "cuda" else None},
        }, tmp)
        os.replace(tmp, path)

    while step < args.max_steps and not all_failed():
        loader = DataLoader(SpeechSet(train_df),
                            batch_sampler=length_batches(train_df.duration.values,
                                                         args.batch_size, True),
                            collate_fn=collate, num_workers=2)
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            try:
                with torch.autocast(device_type="cuda", dtype=torch.float16,
                                    enabled=device == "cuda"):
                    out = model(input_features=batch["input_features"],
                                attention_mask=batch["attention_mask"],
                                labels=batch["labels"])
                    loss = out["loss"] / args.grad_accum
                if not torch.isfinite(out["loss"]):
                    model.nan_report()
                    consec_bad += 1
                    if consec_bad > 300:
                        raise RuntimeError(
                            "300 batches non finis consécutifs — arrêt")
                    for o in optimizers:
                        o.zero_grad(set_to_none=True)
                    continue
                consec_bad = 0
                scaler.scale(loss).backward()
            except torch.cuda.OutOfMemoryError:
                print(f"⚠️  OOM — batch ignoré (step ~{step})", flush=True)
                del batch
                torch.cuda.empty_cache()
                for o in optimizers:
                    o.zero_grad(set_to_none=True)
                continue
            running.append(loss.item() * args.grad_accum)
            micro += 1
            if micro % args.grad_accum:
                continue
            for o in optimizers:
                scaler.unscale_(o)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                print(f"⚠️  grad norm non finie ({grad_norm.item()}) — "
                      f"update sauté (step ~{step})", flush=True)
                for o in optimizers:
                    o.zero_grad(set_to_none=True)
                scaler.update()
                continue
            for o in optimizers:
                scaler.step(o)
            scaler.update()
            for o in optimizers:
                o.zero_grad(set_to_none=True)
            scheduler.step()
            scheduler2.step()
            step += 1
            if all_failed():
                break
            if step % 20 == 0:
                elapsed = time.time() - start_time
                sec_per_step = elapsed / max(step, 1)
                gpu = torch.cuda.memory_allocated() / 1e9
                extra = ""
                if model.layer_logits is not None:
                    w = torch.softmax(model.layer_logits, dim=0)
                    top = torch.topk(w, 3)
                    extra = (" | λ top3: " + ", ".join(
                        f"L{i.item()}={v.item():.2f}"
                        for i, v in zip(top.indices, top.values)))
                print(f"step {step:5d}/{args.max_steps}  loss {np.mean(running):.3f}  "
                      f"GPU {gpu:4.1f} Go  ETA {(args.max_steps-step)*sec_per_step/60:5.1f} min"
                      f"{extra}", flush=True)
                running = []
            if step % args.checkpoint_every == 0:
                try:
                    save_all(step)
                    prune_checkpoints(local_ckpt, args.keep_checkpoints,
                                      protect=any_pending if syncers else None)
                    for s in syncers:
                        s.submit(local_ckpt / f"step_{step}.pt",
                                 f"checkpoints/step_{step}.pt")
                        s.submit(work_dir / "vocab.json", "vocab.json")
                    print(f"💾 checkpoint step_{step}", flush=True)
                except Exception as e:
                    print(f"⚠️ checkpoint step_{step} échoué ({e})", flush=True)
            if step >= args.max_steps:
                break

    # ---------- Evaluation ----------
    print(f"=== EVALUATION sur {len(valid_df)} utterances ===", flush=True)

    @torch.no_grad()
    def transcribe(df, batch_size=8):
        model.eval()
        data = SpeechSet(df, with_labels=False)
        batches = length_batches(df.duration.values, batch_size, False)
        out = [""] * len(df)
        for idx in batches:
            batch = collate([data[i] for i in idx])
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=device == "cuda"):
                res = model(input_features=batch["input_features"].to(device),
                            attention_mask=batch["attention_mask"].to(device))
            seqs = model.transcribe_logits(res["logits"])
            for i, ids in zip(idx, seqs):
                # ids = liste de token-ids ; decode via tokenizer
                out[i] = tokenizer.decode(ids, skip_special_tokens=True)
        return out

    import subprocess
    valid_df = valid_df.copy()
    valid_df["prediction"] = transcribe(valid_df)
    valid_df[["id", "transcription"]].to_csv(work_dir / "valid_reference.csv",
                                            index=False)
    valid_df[["id", "prediction"]].rename(
        columns={"prediction": "transcription"}).to_csv(
        work_dir / "valid_prediction.csv", index=False)
    score_proc = subprocess.run(
        [sys.executable, str(data_dir / "score.py"),
         "--reference", str(work_dir / "valid_reference.csv"),
         "--submission", str(work_dir / "valid_prediction.csv")],
        capture_output=True, text=True)
    print(score_proc.stdout, flush=True)
    (work_dir / "score_output.txt").write_text(score_proc.stdout + score_proc.stderr)

    for _, r in valid_df.head(5).iterrows():
        print("REF:", r.transcription, "\nHYP:", r.prediction, "\n")

    # ---------- Sauvegarde ----------
    model_dir = work_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "layersum_model.pt")
    meta = {"mode": args.mode, "temperature": args.temperature,
            "gru_hidden": args.gru_hidden, "gru_layers": args.gru_layers,
            "base_model": args.base_model, "vocab_size": len(tokenizer),
            "pad_token_id": tokenizer.pad_token_id,
            "layer_logits": (model.layer_logits.detach().cpu().tolist()
                             if model.layer_logits is not None else None)}
    (model_dir / "layersum_config.json").write_text(json.dumps(meta, indent=2))
    if model.layer_logits is not None:
        w = torch.softmax(model.layer_logits, dim=0)
        print("λ finaux :", {f"L{i}": round(v, 4) for i, v in
                              enumerate(w.tolist())}, flush=True)
        (work_dir / "layer_weights.json").write_text(json.dumps(
            {"weights": w.tolist(),
             "logits": model.layer_logits.detach().cpu().tolist()}, indent=2))
    processor.save_pretrained(model_dir)
    print(f"✅ terminé en {(time.time()-start_time)/60:.0f} min — {model_dir}",
          flush=True)

    if syncers:
        for name in ["valid_reference.csv", "valid_prediction.csv",
                     "score_output.txt", "layer_weights.json"]:
            f = work_dir / name
            if f.exists():
                for s in syncers:
                    s.submit(f, name)
        for f in model_dir.iterdir():
            for s in syncers:
                s.submit(f, f"model/{f.name}")
        for s in syncers:
            s.wait(timeout=1800)
        print("☁️  artefacts synchronisés", flush=True)


if __name__ == "__main__":
    main()
