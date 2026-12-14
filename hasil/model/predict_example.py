"""Contoh inferensi model_daun_cabai_final.keras sesuai model_metadata.json (Crop 1:1 + TTA 4 variasi).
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
CENTER_CROP = META["preprocessing"].get("center_crop_square", True)
USE_TTA = META["preprocessing"].get("tta", True)
TTA_MIN_AGREE = META["preprocessing"].get("tta_min_agreement", 3)


def siap_input(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    if CENTER_CROP:
        w, h = im.size
        if w != h:
            side = min(w, h)
            im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    if USE_TTA:
        w, h = im.size
        z = max(1, int(round(min(w, h) * 0.90)))
        zoom90 = im.crop(((w - z) // 2, (h - z) // 2, (w + z) // 2, (h + z) // 2))
        views = (im, ImageOps.mirror(im), ImageOps.flip(im), zoom90)
        return np.stack([
            np.asarray(v.resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32)
            for v in views
        ], axis=0)
    im = im.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(im, dtype=np.float32), axis=0)  # skala 0-255, TANPA dibagi 255


def prediksi(path):
    batch_probs = MODEL.predict(siap_input(path), verbose=0)
    p = np.mean(batch_probs, axis=0)
    idx = int(np.argmax(p))
    conf = float(p[idx])
    kelas = CLASS_NAMES[idx]
    n_views = int(batch_probs.shape[0])
    sepakat = int(np.sum(np.argmax(batch_probs, axis=1) == idx))
    konsisten = (n_views <= 1) or (sepakat >= TTA_MIN_AGREE)
    ditolak = (kelas == REJECT) or (conf < THRESH) or (not konsisten)
    return {
        "kelas_top1": kelas,
        "confidence": round(conf, 4),
        "tta_sepakat": f"{sepakat}/{n_views}",
        "ditolak": ditolak,
    }


if __name__ == "__main__":
    for foto in sys.argv[1:]:
        print(foto, prediksi(foto))
