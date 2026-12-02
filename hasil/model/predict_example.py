"""Contoh inferensi model_daun_cabai_final.keras sesuai model_metadata.json.
Pemakaian: python predict_example.py foto1.jpg foto2.png
"""
import json
import os
import sys

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "model_metadata.json"), encoding="utf-8") as f:
    META = json.load(f)

MODEL = tf.keras.models.load_model(os.path.join(BASE, "model_daun_cabai_final.keras"), compile=False)
SIZE = META["input_size"][0]
CLASS_NAMES = META["class_names"]
THRESH = META["confidence_threshold"]
REJECT = META["reject_class"]
LETTERBOX = META["preprocessing"]["letterbox"]


def siap_input(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    if LETTERBOX:
        w, h = im.size
        m = max(w, h)
        canvas = Image.new("RGB", (m, m), (255, 255, 255))
        canvas.paste(im, ((m - w) // 2, (m - h) // 2))
        im = canvas
    im = im.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(im, dtype=np.float32), axis=0)  # skala 0-255, TANPA dibagi 255


def prediksi(path):
    p = MODEL.predict(siap_input(path), verbose=0)[0]
    idx = int(np.argmax(p))
    conf = float(p[idx])
    kelas = CLASS_NAMES[idx]
    ditolak = (kelas == REJECT) or (conf < THRESH)
    return {"kelas_top1": kelas, "confidence": round(conf, 4), "ditolak": ditolak}


if __name__ == "__main__":
    for foto in sys.argv[1:]:
        print(foto, prediksi(foto))
