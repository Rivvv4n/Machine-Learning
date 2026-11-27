from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, redirect, request, send_from_directory
from flask_cors import CORS
from PIL import Image


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "hasil" / "model" / "daun_cabai.onnx"
METADATA_PATH = ROOT / "hasil" / "model" / "classes.json"
DEFAULT_CLASSES = ["Sehat", "Layu", "Bercak", "Kering"]

session: ort.InferenceSession | None = None
model_error: str | None = None
class_names: list[str] = DEFAULT_CLASSES
input_size = (224, 224)

app = Flask("Deteksi Daun Cabai API")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
CORS(
    app,
    resources={r"/api/*": {"origins": ["http://127.0.0.1:5173", "http://localhost:5173"]}},
    methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

FRONTEND_DIST = ROOT / "frontend" / "dist"


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    values = values - np.max(values)
    exponent = np.exp(values)
    return exponent / np.sum(exponent)


@app.get("/")
def index():
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return send_from_directory(FRONTEND_DIST, "index.html")
    return redirect("http://127.0.0.1:5173")


@app.get("/assets/<path:filename>")
def frontend_assets(filename: str):
    return send_from_directory(FRONTEND_DIST / "assets", filename)


def load_model() -> None:
    global session, model_error, class_names, input_size
    if not MODEL_PATH.is_file():
        model_error = f"Model tidak ditemukan di {MODEL_PATH}"
        logger.warning(model_error)
        return
    try:
        session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        model_error = None
        if METADATA_PATH.is_file():
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            class_names = metadata.get("classes", DEFAULT_CLASSES)
            input_size = tuple(metadata.get("input_size", [224, 224]))
        logger.info("Model daun cabai berhasil dimuat: %s", MODEL_PATH)
    except Exception as error:
        model_error = f"{type(error).__name__}: {error}"
        logger.exception("Model daun cabai gagal dimuat")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": session is not None,
        "model_error": model_error,
    })


@app.post("/api/predict")
def predict():
    if session is None:
        return jsonify({
            "detail": "Model belum tersedia. Letakkan model daun_cabai.onnx di hasil/model.",
        }), 503

    file = request.files.get("file")
    if file is None:
        return jsonify({"detail": "File gambar wajib diunggah."}), 422
    if not file.mimetype or not file.mimetype.startswith("image/"):
        return jsonify({"detail": "File harus berupa gambar."}), 422

    try:
        image = Image.open(file.stream).convert("RGB")
        image.thumbnail((1200, 1200))
        prepared = image.resize(input_size, Image.Resampling.BILINEAR)
        array = np.asarray(prepared, dtype=np.float32) / 255.0
        array = np.transpose(array, (2, 0, 1))[None, ...]
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: array})[0]
        scores = np.asarray(output).reshape(-1).astype(np.float32)
        scores = softmax(scores)
        index = int(np.argmax(scores))
        label = class_names[index] if index < len(class_names) else f"Kelas {index + 1}"
        if scores.size == 1:
            probability = float(scores[0])
        else:
            probability = float(scores[index])
    except Exception as error:
        logger.exception("Prediksi gambar gagal")
        return jsonify({
            "detail": f"Gambar tidak dapat diproses: {type(error).__name__}",
        }), 500

    ranked = [
        {
            "label": class_names[i] if i < len(class_names) else f"Kelas {i + 1}",
            "probability": round(float(value) * 100, 2),
        }
        for i, value in enumerate(scores)
    ]
    ranked.sort(key=lambda item: item["probability"], reverse=True)
    return jsonify({
        "filename": file.filename or "gambar-daun.jpg",
        "label": label,
        "probability": round(probability * 100, 2),
        "ranked": ranked,
    })


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"detail": "Ukuran gambar maksimal 10 MB."}), 413


load_model()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"Server Flask berjalan di http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=True)
