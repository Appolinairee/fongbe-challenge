import io, os, sys, csv, time
import numpy as np
import soundfile as sf
import torch
from flask import Flask, request, jsonify, send_from_directory
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "..", "ckpt_hf", "v2_kaggle", "outputs", "w2vbert", "model")
TEST_DIR = os.path.join(ROOT, "..", "data", "test_audio", "audio", "test")
TEST_CSV = os.path.join(ROOT, "..", "data", "Test.csv")

torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
app = Flask(__name__)

print("chargement du modèle...", flush=True)
processor = Wav2Vec2BertProcessor.from_pretrained(MODEL_DIR)
model = Wav2Vec2BertForCTC.from_pretrained(MODEL_DIR).eval()
print("modèle prêt", flush=True)

DANIEL_ROOT = os.path.join(ROOT, "..", "..", "zindi-fongbe-asr", "systems",
                           "daniel-w2vbert-int8-cpu-ckpt4000")
_daniel = {"decoder": None}


def get_daniel_decoder():
    if _daniel["decoder"] is None:
        print("chargement du système Daniel (ONNX int8 + KenLM)...", flush=True)
        sys.path.insert(0, os.path.join(DANIEL_ROOT, "code"))
        from pathlib import Path
        from infer import Decoder
        _daniel["decoder"] = Decoder(
            system=Path(DANIEL_ROOT) / "system",
            chunk_seconds=10.0, overlap_seconds=1.0,
            arena=True, mem_pattern=True, prepacking=False,
            lm=Path(DANIEL_ROOT) / "lm" / "4.bin",
            unigrams=Path(DANIEL_ROOT) / "lm" / "words.unigrams.txt",
            beam=50, alpha=0.5, beta=1.5)
        print("système Daniel prêt", flush=True)
    return _daniel["decoder"]


def transcribe_daniel(audio):
    t0 = time.time()
    text = get_daniel_decoder()(audio)
    dt = time.time() - t0
    return text, syllabify(text or ""), dt


def load_audio(path_or_file):
    if hasattr(path_or_file, "read"):
        data, sr = sf.read(io.BytesIO(path_or_file.read()), dtype="float32")
    else:
        data, sr = sf.read(path_or_file, dtype="float32")
    if sr != 16000:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


sys.path.insert(0, os.path.join(ROOT, "..", "data"))
from syllabify import syllabify  # noqa: E402


def transcribe(audio):
    feats = processor(audio, sampling_rate=16000, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        ids = model(input_features=feats.input_features,
                    attention_mask=feats.attention_mask).logits.argmax(-1)
    dt = time.time() - t0
    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    return text, syllabify(text or ""), dt


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


VAL_DIR = os.path.join(ROOT, "..", "ckpt_hf", "v2_kaggle", "outputs", "w2vbert")
DATA_DIR = os.path.join(ROOT, "..", "data")
sys.path.insert(0, DATA_DIR)
from score import syllables  # noqa: E402  (script officiel de scoring)
from rapidfuzz.distance import Levenshtein  # noqa: E402


def _read_trans_csv(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r["transcription"] for r in csv.DictReader(f)}


def _units(text):
    return [f"{b}|{t}" for b, t in syllables(text)]


def _align(ref, hyp):
    """Alignement officiel (mêmes units que score.py) -> ops colorés + TSER par item."""
    a, b = _units(ref), _units(hyp)
    ra, rb = [], []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(a, b):
        if tag == "equal":
            for k in range(i2 - i1):
                ra.append([a[i1 + k], "eq"]); rb.append([b[j1 + k], "eq"])
        elif tag == "delete":
            ra += [[a[i1 + k], "del"] for k in range(i2 - i1)]
        elif tag == "insert":
            rb += [[b[j1 + k], "ins"] for k in range(j2 - j1)]
        else:
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                ra.append([a[i1 + k], "sub"]); rb.append([b[j1 + k], "sub"])
            ra += [[a[i1 + k], "del"] for k in range(n, i2 - i1)]
            rb += [[b[j1 + k], "ins"] for k in range(n, j2 - j1)]
    dist = Levenshtein.distance(a, b)
    return ra, rb, dist / max(1, len(a))


@app.route("/api/val")
def val_items():
    d = VAL_DIR
    ref = _read_trans_csv(os.path.join(d, "valid_reference.csv"))
    hyp = _read_trans_csv(os.path.join(d, "valid_prediction.csv"))
    out = []
    for i in ref:
        if i not in hyp:
            continue
        ra, rb, wer = _align(ref[i], hyp[i])
        out.append({"id": i, "ref": ref[i], "hyp": hyp[i],
                    "ra": ra, "rb": rb, "wer": round(wer, 4)})
    return jsonify(out)


@app.route("/icons/<path:fname>")
def icons(fname):
    return send_from_directory(os.path.join(ROOT, "icons"), fname)


@app.route("/api/testfiles")
def testfiles():
    rows = []
    with open(TEST_CSV, encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= 200:
                break
            p = os.path.join(TEST_DIR, os.path.basename(r["audio_path"]))
            if os.path.exists(p):
                rows.append({"id": r["id"], "file": os.path.basename(r["audio_path"])})
    return jsonify(rows)


@app.route("/api/audio/<path:fname>")
def audio(fname):
    return send_from_directory(TEST_DIR, fname)


@app.route("/api/transcribe", methods=["POST"])
def do_transcribe():
    if "file" in request.files:
        audio = load_audio(request.files["file"])
        name = request.files["file"].filename
    else:
        name = request.form.get("name", "test.wav")
        path = os.path.join(TEST_DIR, os.path.basename(name))
        if not os.path.exists(path):
            return jsonify({"error": "fichier introuvable"}), 404
        audio = load_audio(path)
    engine = request.form.get("model", "v2")
    if engine == "daniel":
        text, syl, dt = transcribe_daniel(audio)
    else:
        text, syl, dt = transcribe(audio)
    dur = len(audio) / 16000
    return jsonify({"name": name, "duration": round(dur, 2),
                    "infer_time": round(dt, 2), "rtf": round(dt / dur, 2),
                    "model": "daniel-int8" if engine == "daniel" else "v2-w2vbert",
                    "transcription": text, "syllabified": syl})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
