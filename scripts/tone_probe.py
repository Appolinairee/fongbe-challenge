#!/usr/bin/env python3
"""Prototype correcteur de tons (papier n°2 : prosodie + SSL par syllabe).

Étapes :
  --align   : pour chaque val, aligne les syllabes de l'hypothèse L24 avec
              les frames CTC -> data/tone_syllables.csv (span temps par syllabe)
  --f0      : extraction F0 (librosa.pyin) -> data/f0/{k:03d}.npz
  --features: joint syllabes + F0 + contexte -> data/tone_features.csv
  --analyze : stats + classifieur rapide (ton ref vs features)
"""
import argparse, difflib, json, re, sys, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(DATA))
from syllabify import (TONES, TONE_DIGIT, LETTERS, SPURIOUS, MARKUP,
                       VOWELS, syllables, tonal_target)

MODEL_DIR = ROOT / "ckpt_hf/v2_kaggle/outputs/w2vbert/model"
PROBE = DATA / "probe"
F0DIR = DATA / "f0"
AUDIO = DATA / "audio_dl/extracted/audio"
BLANK, UNK, PIPE = 36, 35, 34

VOWELS = set("aeiouɛɔə")


# ---------- utilitaires ----------

def load_val():
    val = pd.read_csv(ROOT / "val/valid_reference.csv")
    rel = pd.read_csv(DATA / "Train_reliable.csv").set_index("id")
    val["audio_path"] = val.id.map(rel.audio_path)
    return val


def ctc_runs(ids):
    """Collapse CTC -> [(tok_id, f_start, f_end)] sans blank/UNK."""
    out, s = [], 0
    T = len(ids)
    for i in range(1, T + 1):
        if i == T or ids[i] != ids[s]:
            t = int(ids[s])
            if t not in (BLANK, UNK):
                out.append((t, s, i - 1))
            s = i
    return out


def norm_map(text):
    """Filtre tonal_target -> (chaine_norm, map idx_norm -> idx_orig)."""
    out, mp = [], []
    for j, c in enumerate(text):
        if c in TONES:
            if out and out[-1] != " ":
                out.append(c); mp.append(j)
        elif c in LETTERS or c == " ":
            out.append(c); mp.append(j)
        elif c.isdigit() or c in SPURIOUS or c in MARKUP or unicodedata.category(c).startswith("P"):
            continue
        elif c.isspace():
            out.append(" "); mp.append(j)
    # collapse espaces multiples
    res, resmp = [], []
    for c, j in zip(out, mp):
        if c == " " and (not res or res[-1] == " "):
            continue
        res.append(c); resmp.append(j)
    while res and res[-1] == " ":
        res.pop(); resmp.pop()
    return "".join(res), resmp


def syl_spans(norm):
    """Comme syllables() mais avec spans (start,end) en coords de norm.
    Retourne [(base, tone_marks, start, end)]."""
    res = []
    for m in re.finditer(r"\S+", norm):
        w0 = m.start()
        word = m.group(0)
        # unités : (char, [marks], char_start, char_end) relatifs au mot
        units = []
        for j, c in enumerate(word):
            if unicodedata.category(c).startswith("M") and units:
                units[-1][1].append(c)
                units[-1][3] = j + 1
            else:
                units.append([c, [], j, j + 1])
        seg = 0
        i = 0
        while i < len(units):
            b, mk, u0, u1 = units[i]
            tone = "".join(sorted(x for x in mk if x in TONES))
            other = "".join(x for x in mk if x not in TONES)
            def base_of(a, z):
                return "".join(units[k][0] + "".join(x for x in units[k][1] if x not in TONES)
                               for k in range(a, z + 1))
            if b in VOWELS:
                end = i
                if (i + 1 < len(units) and units[i + 1][0] == "n" and not units[i + 1][1]
                        and (i + 2 >= len(units) or units[i + 2][0] not in VOWELS)):
                    end = i + 1
                res.append((base_of(seg, end), tone,
                            w0 + units[seg][2], w0 + units[end][3]))
                i = end + 1; seg = i
            elif tone:
                res.append((base_of(seg, i), tone,
                            w0 + units[seg][2], w0 + units[i][3]))
                i += 1; seg = i
            else:
                i += 1
        if seg < len(units):
            res.append((base_of(seg, len(units) - 1), "",
                        w0 + units[seg][2], w0 + units[-1][3]))
    return res


def tone_digit(tone_marks):
    return "".join(TONE_DIGIT[t] for t in tone_marks)


def canon_tone(s):
    s = str(s)
    if s.endswith(".0"):
        s = s[:-2]
    return s if s in ("", "1", "2", "3", "4", "5") else ""


# ---------- --align ----------

def align():
    vocab = json.load(open(MODEL_DIR / "vocab.json"))
    id2tok = {i: t for t, i in vocab.items()}
    hyps = json.load(open(DATA / "layer_probe_hyps.json"))["24"]
    val = load_val()

    rows = []
    for k, row in enumerate(val.itertuples()):
        p = PROBE / f"{k:03d}.npz"
        wav = AUDIO / row.audio_path.replace("audio/", "", 1)
        if not p.exists() or not wav.exists():
            continue
        x, sr = sf.read(str(wav), dtype="float32")
        dur = len(x) / sr
        lg = np.load(p)["L24"].astype(np.float32)
        ids = lg.argmax(-1)
        runs = ctc_runs(ids)
        # tokens -> chars + frame de fin de run
        chars, cframes = [], []
        for t, a, b in runs:
            tok = id2tok.get(t, "")
            ch = " " if tok == "|" else tok
            chars.append(ch); cframes.append(b)
        text = "".join(chars)
        # vérif : le texte reconstruit doit ≈ hyp batch_decode
        norm, nmap = norm_map(text)
        # frames par index de char original
        # nmap[j] = index dans `text` ; chars/cframes indexés pareil
        syls = syl_spans(norm)
        # fps : frames logit / durée audio
        fps = len(ids) / dur if dur > 0 else 0
        hyp_bases, hyp_tones, spans = [], [], []
        for base, tm, s, e in syls:
            orig_idx = [nmap[j] for j in range(s, e) if j < len(nmap)]
            fr = [cframes[j] for j in orig_idx if j < len(cframes)]
            hyp_bases.append(base)
            hyp_tones.append(tone_digit(tm))
            if fr:
                t0, t1 = min(fr) / fps, (max(fr) + 1) / fps
            else:
                t0 = t1 = 0.0
            spans.append((t0, t1))
        # référence : syllables() -> (base, tone_marks)
        ref = [(b, tm) for b, tm in syllables(row.transcription)]
        ref_bases = [b for b, _ in ref]
        ref_tones = [tone_digit(tm) for _, tm in ref]
        # alignement bases
        sm = difflib.SequenceMatcher(None, hyp_bases, ref_bases, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                continue
            for di in range(i2 - i1):
                hi, ri = i1 + di, j1 + di
                t0, t1 = spans[hi]
                rows.append({
                    "utt": row.id, "k": k, "syl_idx": hi,
                    "base": hyp_bases[hi],
                    "hyp_tone": hyp_tones[hi], "ref_tone": ref_tones[ri],
                    "t0": round(t0, 3), "t1": round(t1, 3),
                    "dur": round(t1 - t0, 3),
                    "n_syl": len(hyp_bases),
                    "match": "tone_ok" if hyp_tones[hi] == ref_tones[ri] else "tone_err",
                })
        if (k + 1) % 50 == 0:
            print(f"{k+1}/300 · {len(rows)} syllabes", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "tone_syllables.csv", index=False)
    print("écrit", DATA / "tone_syllables.csv", len(df), "syllabes")


# ---------- --f0 ----------

def f0():
    import librosa
    F0DIR.mkdir(parents=True, exist_ok=True)
    val = load_val()
    for k, row in enumerate(val.itertuples()):
        out = F0DIR / f"{k:03d}.npz"
        if out.exists():
            continue
        wav = AUDIO / row.audio_path.replace("audio/", "", 1)
        x, sr = sf.read(str(wav), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        f0, vflag, vprob = librosa.pyin(
            x, fmin=60, fmax=450, sr=sr, frame_length=1024, hop_length=160)
        times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=160)
        np.savez_compressed(out, f0=f0.astype(np.float32),
                            times=times.astype(np.float32),
                            vflag=vflag.astype(np.float32))
        if (k + 1) % 25 == 0:
            print(f"{k+1}/300", flush=True)
    print("F0 terminé")


# ---------- --features ----------

def features():
    syl = pd.read_csv(DATA / "tone_syllables.csv")
    val = load_val().reset_index(drop=True)
    for c in ["hyp_tone", "ref_tone"]:
        syl[c] = syl[c].map(canon_tone)
    # contexte : tons voisins dans l'hypothèse (on recharge tout par utt)
    all_syl = syl.sort_values(["k", "syl_idx"])
    recs = []
    for k, g in all_syl.groupby("k", sort=True):
        arr = g.reset_index(drop=True)
        fp = F0DIR / f"{k:03d}.npz"
        if not fp.exists():
            continue
        z = np.load(fp)
        f0, times, vf = z["f0"], z["times"], z["vflag"]
        med = np.nanmedian(f0[f0 > 0]) if np.any(f0 > 0) else np.nan
        # embedding SSL par syllabe : hidden_states[24] si dispo, sinon logits
        hs_path = DATA / "hs" / f"{k:03d}.npz"
        if hs_path.exists():
            emb = np.load(hs_path)["h24"].astype(np.float32)   # [T_enc, 1024]
            emb_cols = [f"h24_{j:04d}" for j in range(emb.shape[1])]
        else:
            emb = np.load(PROBE / f"{k:03d}.npz")["L24"].astype(np.float32)
            emb_cols = [f"lg_{j:02d}" for j in range(emb.shape[1])]
        wavp = AUDIO / val.iloc[k].audio_path.replace("audio/", "", 1)
        info = sf.info(str(wavp))
        file_dur = info.frames / info.samplerate
        fps = emb.shape[0] / file_dur if file_dur > 0 else 0
        tones = arr.hyp_tone.tolist()
        for i, r in arr.iterrows():
            m = (times >= r.t0) & (times < r.t1) & (vf > 0.5) & (f0 > 0)
            fv = f0[m]
            if len(fv) >= 2 and med and med > 0:
                st = 12 * np.log2(fv / med)
                f_mean, f_min, f_max = float(np.mean(st)), float(np.min(st)), float(np.max(st))
                f_rng = f_max - f_min
                slope = float(np.polyfit(np.arange(len(st)), st, 1)[0]) if len(st) > 2 else 0.0
                vfrac = float(len(fv) / max(m.sum(), 1))
            else:
                f_mean = f_min = f_max = f_rng = slope = vfrac = np.nan
            # frames couvertes par la syllabe -> moyenne de l'embedding
            emean = np.full(emb.shape[1], np.nan)
            fi0 = int(np.clip(np.floor(r.t0 * fps), 0, emb.shape[0] - 1))
            fi1 = int(np.clip(np.ceil(r.t1 * fps), fi0 + 1, emb.shape[0]))
            if fi1 > fi0:
                emean = emb[fi0:fi1].mean(axis=0)
            recs.append({
                "utt": r.utt, "k": k, "syl_idx": r.syl_idx, "base": r.base,
                "hyp_tone": r.hyp_tone, "ref_tone": r.ref_tone, "match": r.match,
                "dur": r.dur, "f0_mean": f_mean, "f0_min": f_min, "f0_max": f_max,
                "f0_range": f_rng, "f0_slope": slope, "voiced_frac": vfrac,
                "prev_tone": tones[i - 1] if i > 0 else "",
                "next_tone": tones[i + 1] if i + 1 < len(tones) else "",
                "syl_idx_in_utt": i, "n_syl": r.n_syl,
                **{c: float(emean[j]) for j, c in enumerate(emb_cols)},
            })
    df = pd.DataFrame(recs)
    df.to_csv(DATA / "tone_features.csv", index=False)
    print("écrit", DATA / "tone_features.csv", len(df), "lignes")


# ---------- --analyze ----------

def analyze():
    df = pd.read_csv(DATA / "tone_features.csv")
    for c in ["hyp_tone", "ref_tone", "prev_tone", "next_tone"]:
        df[c] = df[c].map(canon_tone)
    df["tone_ok"] = (df.hyp_tone == df.ref_tone).astype(int)
    print(f"{len(df)} syllabes matchées · tone_ok={df.tone_ok.mean():.3f}")
    print("\nConfusion hyp_tone -> ref_tone :")
    print(pd.crosstab(df.hyp_tone, df.ref_tone, margins=True))

    # séparabilité F0 par ton de référence (sur syllabes correctes)
    ok = df[df.tone_ok == 1]
    print("\nStats F0 (semitones relatifs) par ton ref — syllabes correctes :")
    print(ok.groupby("ref_tone")[["f0_mean", "f0_min", "f0_max", "f0_range", "dur"]]
          .agg(["mean", "std"]).round(3))

    # classifieur : prédire ref_tone depuis features (CV par utt)
    d = df.dropna(subset=["f0_mean"]).copy()
    embcols = [c for c in d.columns if c.startswith("h24_") or c.startswith("lg_")]
    feats = ["f0_mean", "f0_min", "f0_max", "f0_range", "f0_slope",
             "voiced_frac", "dur", "prev_tone", "next_tone"] + embcols
    # tons voisins -> codes numériques
    for c in ["hyp_tone", "ref_tone", "prev_tone", "next_tone"]:
        d[c + "_c"] = d[c].replace({"": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}).astype(int)
    X = d[feats].copy()
    for c in ["prev_tone", "next_tone"]:
        X[c] = d[c + "_c"]
    y = d.ref_tone_c.values
    kfold = d.k.values
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import accuracy_score
    gkf = GroupKFold(n_splits=5)
    pred = np.zeros(len(d), dtype=int)
    for tr, te in gkf.split(X, y, kfold):
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        clf.fit(X.iloc[tr], y[tr])
        pred[te] = clf.predict(X.iloc[te])
    acc_clf = accuracy_score(y, pred)
    acc_base = accuracy_score(y, d.hyp_tone_c.values)  # garder le ton de l'hyp
    print(f"\nPrécision ton (sur syllabes matchées, 5-fold par utt) :")
    print(f"  baseline (ton hyp inchangé) : {acc_base:.4f}")
    print(f"  classifieur F0+contexte       : {acc_clf:.4f}")
    # sur les seules erreurs tonales : que corrige le classifieur ?
    err_mask = (d.hyp_tone_c != d.ref_tone_c).values
    ok_mask = ~err_mask
    pred_s = pd.Series(pred, index=d.index)
    err_fixed = (pred_s[err_mask] == d.ref_tone_c[err_mask]).sum()
    ok_broken = (pred_s[ok_mask] != d.ref_tone_c[ok_mask]).sum()
    print(f"\nErreurs tonales: {err_mask.sum()} · classifieur en corrige {err_fixed} "
          f"({err_fixed/max(err_mask.sum(),1):.3f})")
    print(f"Bons tons cassés: {ok_broken} / {ok_mask.sum()} "
          f"({ok_broken/ok_mask.sum():.4f}) · gain net = {err_fixed - ok_broken:+d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--f0", action="store_true")
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.align: align()
    if a.f0: f0()
    if a.features: features()
    if a.analyze: analyze()


if __name__ == "__main__":
    main()
