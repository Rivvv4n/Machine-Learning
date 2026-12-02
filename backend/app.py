from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import logging
import re
import threading
from pathlib import Path

print("Memuat TensorFlow & Keras (tunggu sekitar 10 detik)...", flush=True)
import keras
import numpy as np
from flask import Flask, jsonify, redirect, request, send_from_directory
from PIL import Image, ImageOps

try:
    from flask_cors import CORS
except ImportError:
    CORS = None


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "hasil" / "model"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
DEPLOY_CONFIG_PATH = MODEL_DIR / "deploy_config.json"
LABEL_MAP_PATH = MODEL_DIR / "label_map_lokal.json"
LEGACY_LABEL_MAP_PATH = MODEL_DIR / "label_map_v2.json"
DEFAULT_MODEL_FILENAME = "model_daun_cabai_final.keras"

MODEL_DISPLAY_NAMES = {
    "efficientnetb0": "EfficientNetB0",
    "efficientnetb1": "EfficientNetB1",
    "efficientnetv2b0": "EfficientNetV2B0",
    "mobilenetv2": "MobileNetV2",
    "mobilenetv3large": "MobileNetV3Large",
    "mobilenetv3small": "MobileNetV3Small",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121",
}

DEFAULT_CLASSES = [
    "Bacterial_Spot",
    "Cercospora_Leaf_Spot",
    "Curl_Virus",
    "Healthy_Leaf",
    "Non_Leaf",
    "Nutrition_Deficiency",
    "Powdery_Mildew",
]

CLASS_LABELS_ID = {
    "Bacterial_Spot": "Bercak Bakteri",
    "Cercospora_Leaf_Spot": "Bercak Daun Cercospora",
    "Curl_Virus": "Virus Keriting",
    "Healthy_Leaf": "Daun Sehat",
    "Non_Leaf": "Bukan Daun Cabai",
    "Nutrition_Deficiency": "Defisiensi Nutrisi",
    "Powdery_Mildew": "Embun Tepung",
}

TREATMENT_GUIDES = {
    "Bacterial_Spot": {
        "is_diseased": True,
        "title": "Saran Pengobatan Bercak Bakteri",
        "cause": "Infeksi bakteri Xanthomonas spp. (X. euvesicatoria / X. campestris pv. vesicatoria)",
        "symptoms": "Bercak kecil basah kecokelatan hingga kehitaman dengan tepi klorosis kuning; memicu gugur daun dini saat curah hujan dan kelembapan tinggi.",
        "active_ingredients": "Tembaga hidroksida / Tembaga oksiklorida + Mankozeb (meningkatkan ion Cu²⁺ terlarut terhadap galur toleran)",
        "steps": [
            {
                "title": "Sanitasi & eksklusi sumber inokulum",
                "detail": "Pangkas dan musnahkan daun bergejala parah dari kebun, gunakan benih sehat bebas patogen, serta hindari pemangkasan saat tajuk masih basah.",
            },
            {
                "title": "Aplikasi bakterisida tembaga terpadu",
                "detail": "Semprotkan bakterisida berbahan aktif tembaga tetap yang dipadukan dengan mankozeb sesuai dosis label untuk menekan populasi bakteri peka maupun toleran tembaga.",
            },
            {
                "title": "Perbaikan teknik pengairan & rotasi",
                "detail": "Hindari penyiraman curah dari atas tajuk (overhead irrigation) yang menyebarkan bakteri lewat percikan air, perbaiki drainase bedengan, dan rotasi dengan tanaman non-Solanaceae.",
            },
        ],
        "prevention": "Sterilkan alat pertanian, gunakan mulsa untuk mencegah percikan tanah ke daun bawah, dan atur jarak tanam agar tajuk cepat kering.",
        "references": [
            {
                "type": "Jurnal",
                "citation": "Potnis, N., et al. (2015). Bacterial spot of tomato and pepper: diverse Xanthomonas species with a wide variety of virulence factors posing a worldwide challenge. Molecular Plant Pathology, 16(9), 907–920.",
                "url": "https://doi.org/10.1111/mpp.12244",
                "label": "DOI: 10.1111/mpp.12244",
            },
            {
                "type": "Jurnal",
                "citation": "Marco, G. M., & Stall, R. E. (1983). Control of bacterial spot of pepper initiated by strains of Xanthomonas campestris pv. vesicatoria that differ in sensitivity to copper. Plant Disease, 67(7), 779–781.",
                "url": "https://doi.org/10.1094/PD-67-779",
                "label": "DOI: 10.1094/PD-67-779",
            },
            {
                "type": "E-Book",
                "citation": "Balai Penelitian Tanaman Sayuran (Balitsa). (2020). Organisme Pengganggu Tumbuhan dan Pengendaliannya pada Budidaya Cabai (ISBN 978-979-8304-97-2). Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Repositori Kementan RI",
            },
        ],
    },
    "Cercospora_Leaf_Spot": {
        "is_diseased": True,
        "title": "Saran Pengobatan Bercak Daun Cercospora",
        "cause": "Infeksi jamur Cercospora capsici (penyakit bercak mata katak / frog-eye leaf spot)",
        "symptoms": "Bercak melingkar dengan pusat abu-abu keputihan dan tepi cokelat tua/kehitaman yang menyebabkan klorosis, daun berlubang, dan defoliasi hingga menurunkan hasil.",
        "active_ingredients": "Mankozeb, Propineb (fungisida kontak) • Propikonazol / Difenokonazol (triazol sistemik) • Agens hayati Pseudomonas fluorescens",
        "steps": [
            {
                "title": "Sanitasi daun sakit & perbaikan drainase",
                "detail": "Petik daun bergejala mata katak dan bersihkan guguran daun terinfeksi di atas mulsa, serta perbaiki drainase lahan agar kelembapan mikro menurun di musim hujan.",
            },
            {
                "title": "Aplikasi fungisida kontak & sistemik bergilir",
                "detail": "Semprotkan fungisida kontak (mankozeb/propineb) dengan interval sekitar 7 hari pada periode lembap, dirotasi dengan fungisida sistemik golongan triazol (propikonazol/difenokonazol) untuk mencegah resistensi.",
            },
            {
                "title": "Dukungan pengendalian hayati",
                "detail": "Padukan dengan aplikasi agens antagonis seperti Pseudomonas fluorescens atau Trichoderma spp. untuk menekan sumber inokulum tular daun dan tanah.",
            },
        ],
        "prevention": "Atur jarak tanam tidak terlalu rapat, lakukan perempelan tunas air (wiwilan), dan penuhi kecukupan Kalium (K) serta Kalsium (Ca).",
        "references": [
            {
                "type": "Jurnal",
                "citation": "Kajian Perkembangan dan Pengelolaan Penyakit Bercak Daun Cercospora capsici pada Tanaman Cabai Merah. (2023). Paspalum: Jurnal Ilmiah Pertanian, 11(2).",
                "url": "https://doi.org/10.35138/paspalum.v11i2.597",
                "label": "DOI: 10.35138/paspalum.v11i2.597",
            },
            {
                "type": "Jurnal",
                "citation": "Integrated Management of Leaf Spot of Chilli (Capsicum annuum L.) Using Fungicides and Bioagents. (2016). International Journal of Advanced Research (IJAR).",
                "url": "https://doi.org/10.21474/IJAR01/236",
                "label": "DOI: 10.21474/IJAR01/236",
            },
            {
                "type": "E-Book",
                "citation": "Balai Penelitian Tanaman Sayuran (Balitsa). (2020). Organisme Pengganggu Tumbuhan dan Pengendaliannya pada Budidaya Cabai (ISBN 978-979-8304-97-2). Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Repositori Kementan RI",
            },
        ],
    },
    "Curl_Virus": {
        "is_diseased": True,
        "title": "Saran Penanganan Virus Kuning Keriting",
        "cause": "Infeksi Begomovirus (Pepper yellow leaf curl Indonesia virus / PYLCIV) yang ditularkan secara persisten oleh kutu kebul (Bemisia tabaci)",
        "symptoms": "Helaian daun mengeriting/melengkung ke atas, tulang daun menebal, klorosis kuning mosaik, serta pertumbuhan tajuk kerdil.",
        "active_ingredients": "Perangkap Likat Kuning, Agens hayati Beauveria bassiana / Azadirachtin (mimba), & Insektisida selektif sasaran Bemisia tabaci",
        "steps": [
            {
                "title": "Eradikasi selektif (roguing) & sanitasi gulma",
                "detail": "Virus tidak dapat disembuhkan dengan fungisida/bakterisida; cabut tanaman yang terserang berat sejak awal tanam dan bersihkan gulma inang alternatif agar tidak menjadi sumber penularan.",
            },
            {
                "title": "Pengendalian terpadu vektor kutu kebul",
                "detail": "Pasang perangkap likat kuning (yellow sticky trap), manfaatkan cendawan entomopatogen Beauveria bassiana atau ekstrak mimba, dan gunakan insektisida selektif secara rotasi di bawah daun bila melampaui ambang kendali.",
            },
            {
                "title": "Penguatan ketahanan tanaman & barier fisik",
                "detail": "Gunakan mulsa perak-hitam, tanam tanaman pembatas (barrier jagung/refugia), serta berikan nutrisi organik (seperti filtrat guano) dan hara mikro untuk menekan keparahan gejala pada tunas baru.",
            },
        ],
        "prevention": "Gunakan benih/bibit sehat dari persemaian berjaring kasa kedap serangga serta terapkan tanam serempak dan rotasi non-Solanaceae.",
        "references": [
            {
                "type": "Jurnal",
                "citation": "Selangga, D. G. W., Wiyono, S., Susila, A. D., & Hidayat, S. H. (2021). Distribution and Identification of Pepper yellow leaf curl Indonesia virus Infecting Chili Pepper in Bali Island. Jurnal Fitopatologi Indonesia, 17(6), 217–224.",
                "url": "https://doi.org/10.14692/jfi.17.6.217-224",
                "label": "DOI: 10.14692/jfi.17.6.217-224",
            },
            {
                "type": "Jurnal",
                "citation": "Nada, A. K., & Hidayat, S. H. (2020). Aplikasi Filtrat Guano terhadap Infeksi Pepper yellow leaf curl virus pada Tanaman Cabai. Jurnal Fitopatologi Indonesia, 16(5), 191–199.",
                "url": "https://doi.org/10.14692/jfi.16.5.191-199",
                "label": "DOI: 10.14692/jfi.16.5.191-199",
            },
            {
                "type": "E-Book",
                "citation": "Balai Penelitian Tanaman Sayuran (Balitsa). (2020). Organisme Pengganggu Tumbuhan dan Pengendaliannya pada Budidaya Cabai (ISBN 978-979-8304-97-2). Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Repositori Kementan RI",
            },
        ],
    },
    "Nutrition_Deficiency": {
        "is_diseased": True,
        "title": "Saran Penanganan Defisiensi Unsur Hara",
        "cause": "Kekurangan hara makro (N, P, K, Ca, Mg) atau mikro (Fe, Zn, Mn, B) serta kemasaman tanah tinggi (pH < 5,5) yang mengunci serapan akar",
        "symptoms": "Klorosis menguning merata pada daun tua (kurang N), klorosis di antara tulang daun (kurang Mg/Fe), daun keunguan (kurang P), atau nekrosis mengering di tepi daun (kurang K).",
        "active_ingredients": "Kapur Pertanian / Dolomit CaMg(CO₃)₂, Pupuk Organik Matang, NPK Majemuk (Urea/ZA, SP-36, KCl), & Pupuk Daun Mikro (Fe, Zn, Mn, B)",
        "steps": [
            {
                "title": "Pengapuran & koreksi pH tanah",
                "detail": "Ukur pH tanah bedengan (ideal cabai 6,0–6,8). Pada tanah masam (< 5,5), aplikasikan kapur dolomit untuk menaikkan pH sekaligus menyuplai Kalsium (dinding sel) dan Magnesium (inti klorofil).",
            },
            {
                "title": "Pemupukan susulan berimbang di perakaran",
                "detail": "Berikan kocor larutan pupuk makro berimbang (N, P, K) secara bertahap sesuai umur tanaman yang dipadukan dengan bahan organik matang (15–20 ton/ha saat olah tanah).",
            },
            {
                "title": "Suplementasi pupuk daun unsur mikro",
                "detail": "Semprotkan pupuk pelengkap cair berunsur mikro lengkap (Fe, Zn, Mn, Boron) pada pagi hari agar cepat diserap stomata dan memulihkan kehijauan daun.",
            },
        ],
        "prevention": "Lakukan uji status hara/pH tanah sebelum tanam dan jaga kelembapan tanah tetap stabil agar transportasi hara ke pucuk tidak terhambat.",
        "references": [
            {
                "type": "E-Book",
                "citation": "Sumarni, N., & Muharam, A. (2005). Budidaya Tanaman Cabai Merah (Panduan Teknis PTT Cabai Merah No. 2, ISBN 979-8304-40-3). Balai Penelitian Tanaman Sayuran (Balitsa), Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Monografi Balitsa Kementan",
            },
            {
                "type": "E-Book",
                "citation": "Balai Penelitian Tanaman Sayuran (Balitsa). (2020). Organisme Pengganggu Tumbuhan dan Pengendaliannya pada Budidaya Cabai — Bab Budidaya Tanaman Sehat (ISBN 978-979-8304-97-2). Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Repositori Kementan RI",
            },
        ],
    },
    "Powdery_Mildew": {
        "is_diseased": True,
        "title": "Saran Pengobatan Embun Tepung",
        "cause": "Infeksi jamur endoparasit Leveillula taurica (sinonim: Phyllactinia taurica)",
        "symptoms": "Bercak klorosis kekuningan di permukaan atas daun diikuti massa konidia putih menyerupai tepung pada permukaan bawah daun yang memicu kerontokan daun parah.",
        "active_ingredients": "Belerang (Wettable Sulfur), Fungisida Triazol (Tebukonazol / Difenokonazol), atau Penginduksi Ketahanan Kitosan",
        "steps": [
            {
                "title": "Sanitasi daun bawah & pembukaan kanopi",
                "detail": "Pangkas daun tua di bagian bawah yang tertutup spora putih secara hati-hati dan kurangi kerimbunan tajuk agar penetrasi cahaya matahari meningkat.",
            },
            {
                "title": "Penyemprotan fungisida hingga permukaan bawah daun",
                "detail": "Aplikasikan fungisida berbahan aktif belerang (wettable sulfur), golongan triazol (tebukonazol/difenokonazol), atau biopolimer kitosan secara merata mengenai sisi bawah daun tempat sporulasi jamur.",
            },
            {
                "title": "Pengaturan pemupukan Nitrogen",
                "detail": "Hindari dosis pupuk Nitrogen (Urea) berlebihan yang menyebabkan jaringan daun sukulen dan lebih rentan ditembus haustoria jamur.",
            },
        ],
        "prevention": "Pantau daun tua secara berkala terutama saat peralihan musim dengan siang hangat-kering dan malam lembap.",
        "references": [
            {
                "type": "Jurnal",
                "citation": "Powdery Mildew Caused by Leveillula taurica (Synonym: Phyllactinia taurica): A Global Challenge for Pepper Production. (2025). Molecular Plant Pathology.",
                "url": "https://doi.org/10.1111/mpp.70128",
                "label": "DOI: 10.1111/mpp.70128",
            },
            {
                "type": "Jurnal",
                "citation": "Potential of Chitosan for the Control of Powdery Mildew (Leveillula taurica) in a Jalapeño Pepper (Capsicum annuum L.) Cultivar. (2024). Plants, 13(7), 915.",
                "url": "https://doi.org/10.3390/plants13070915",
                "label": "DOI: 10.3390/plants13070915",
            },
            {
                "type": "Jurnal",
                "citation": "Fungicide evaluation for control of powdery mildew, Leveillula taurica (Lev.) Arn., of peppers. (1991). The Journal of Agriculture of the University of Puerto Rico, 75(2).",
                "url": "https://doi.org/10.46429/jaupr.v75i2.3574",
                "label": "DOI: 10.46429/jaupr.v75i2.3574",
            },
        ],
    },
    "Healthy_Leaf": {
        "is_diseased": False,
        "title": "Saran Pemeliharaan Daun Sehat (PTT Cabai)",
        "cause": "Tidak ditemukan indikasi gejala penyakit atau defisiensi pada daun",
        "symptoms": "Permukaan daun hijau normal dan sehat.",
        "active_ingredients": None,
        "steps": [
            {
                "title": "Pertahankan budidaya tanaman sehat",
                "detail": "Lanjutkan penyiraman terukur di pangkal akar, pemupukan berimbang sesuai fase tumbuh, serta kebersihan gulma di sekitar mulsa/bedengan.",
            },
            {
                "title": "Pengamatan agroekosistem berkala",
                "detail": "Periksa permukaan bawah daun secara rutin 1–2 kali seminggu guna mendeteksi keberadaan vektor kutu kebul, thrips, atau gejala bercak awal.",
            },
        ],
        "prevention": "Pertahankan konservasi musuh alami dan sanitasi lingkungan kebun sesuai prinsip Pengelolaan Tanaman Terpadu (PTT).",
        "references": [
            {
                "type": "E-Book",
                "citation": "Sumarni, N., & Muharam, A. (2005). Budidaya Tanaman Cabai Merah (Panduan Teknis PTT Cabai Merah No. 2, ISBN 979-8304-40-3). Balitsa, Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Monografi Balitsa Kementan",
            },
            {
                "type": "E-Book",
                "citation": "Balai Penelitian Tanaman Sayuran (Balitsa). (2020). Organisme Pengganggu Tumbuhan dan Pengendaliannya pada Budidaya Cabai (ISBN 978-979-8304-97-2). Kementerian Pertanian RI.",
                "url": "https://repository.pertanian.go.id",
                "label": "Repositori Kementan RI",
            },
        ],
    },
}

LOCAL_ORIGIN_PATTERN = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")

model: keras.Model | None = None
model_error: str | None = None
model_architecture: str = "efficientnetb0"
model_name: str = "EfficientNetB0"
model_path_loaded: Path | None = None
class_names: list[str] = DEFAULT_CLASSES.copy()
input_size: tuple[int, int] = (224, 224)
confidence_threshold: float = 0.65
top2_margin_threshold: float = 10.0
reject_class: str = "Non_Leaf"
preprocessing_cfg: dict = {}
model_metrics: dict = {}
_artifact_signature: tuple | None = None
_model_lock = threading.Lock()

app = Flask("Deteksi Daun Cabai API")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

if CORS is not None:
    CORS(
        app,
        resources={r"/api/*": {"origins": LOCAL_ORIGIN_PATTERN}},
        methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )


@app.after_request
def attach_cors_headers(response):
    origin = request.headers.get("Origin", "")
    if LOCAL_ORIGIN_PATTERN.match(origin) and request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


FRONTEND_DIST = ROOT / "frontend" / "dist"


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    values = values - np.max(values)
    exponent = np.exp(values)
    return exponent / np.sum(exponent)


def format_display_label(raw_label: str) -> str:
    return CLASS_LABELS_ID.get(raw_label, raw_label.replace("_", " "))


def format_model_name(raw_arch: str) -> str:
    cleaned = str(raw_arch).strip()
    if not cleaned:
        return "EfficientNetB0"
    return MODEL_DISPLAY_NAMES.get(cleaned.lower(), cleaned)


def parse_input_size(raw_size: object) -> tuple[int, int]:
    if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2:
        return (int(raw_size[0]), int(raw_size[1]))
    if isinstance(raw_size, (int, float)):
        size = int(raw_size)
        return (size, size)
    return (224, 224)


def _extract_classes_from_mapping(data: dict) -> list[str] | None:
    label_map = data.get("label_map")
    if isinstance(label_map, dict) and label_map:
        ordered = sorted(label_map.items(), key=lambda item: int(item[1]))
        return [str(name) for name, _ in ordered]
    raw_classes = data.get("class_names")
    if isinstance(raw_classes, list) and raw_classes:
        return [str(name) for name in raw_classes]
    return None


def resolve_class_names(metadata: dict | None = None) -> list[str]:
    if isinstance(metadata, dict):
        extracted = _extract_classes_from_mapping(metadata)
        if extracted:
            return extracted

    for candidate_file in (LABEL_MAP_PATH, LEGACY_LABEL_MAP_PATH):
        if candidate_file.is_file():
            try:
                data = json.loads(candidate_file.read_text(encoding="utf-8"))
                extracted = _extract_classes_from_mapping(data)
                if extracted:
                    return extracted
            except Exception as label_err:
                logger.warning("Gagal membaca %s: %s", candidate_file.name, label_err)

    return DEFAULT_CLASSES.copy()


def _compute_artifact_signature() -> tuple:
    tracked = [
        MODEL_METADATA_PATH,
        DEPLOY_CONFIG_PATH,
        LABEL_MAP_PATH,
        LEGACY_LABEL_MAP_PATH,
    ]
    if MODEL_DIR.is_dir():
        tracked.extend(sorted(MODEL_DIR.glob("*.keras")))
    signature = []
    for path in tracked:
        try:
            stat = path.stat()
            signature.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            signature.append((str(path), None, None))
    return tuple(signature)


def ensure_model_up_to_date() -> None:
    current_sig = _compute_artifact_signature()
    if current_sig == _artifact_signature:
        return
    with _model_lock:
        if _compute_artifact_signature() != _artifact_signature:
            load_model()


def load_model() -> None:
    global model, model_error, model_architecture, model_name, model_path_loaded
    global class_names, input_size, confidence_threshold, top2_margin_threshold
    global reject_class, preprocessing_cfg, model_metrics
    global _artifact_signature

    model_filename = DEFAULT_MODEL_FILENAME
    metadata_cfg: dict | None = None

    config_path = (
        MODEL_METADATA_PATH
        if MODEL_METADATA_PATH.is_file()
        else (DEPLOY_CONFIG_PATH if DEPLOY_CONFIG_PATH.is_file() else None)
    )
    if config_path is not None:
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            metadata_cfg = cfg
            raw_arch = cfg.get("model_architecture") or cfg.get("selected_model") or model_architecture
            model_architecture = str(raw_arch)
            model_name = format_model_name(model_architecture)
            model_filename = str(cfg.get("model_filename", model_filename))
            raw_size = cfg.get("input_size", cfg.get("img_size", [224, 224, 3]))
            input_size = parse_input_size(raw_size)
            confidence_threshold = float(cfg.get("confidence_threshold", 0.65))
            top2_margin_threshold = float(cfg.get("top2_margin_threshold", 10.0))
            if not np.isfinite(top2_margin_threshold) or not 0 <= top2_margin_threshold <= 100:
                raise ValueError("top2_margin_threshold harus berada di antara 0 dan 100.")
            reject_class = str(cfg.get("reject_class", "Non_Leaf"))
            preprocessing_cfg = (
                cfg.get("preprocessing", {})
                if isinstance(cfg.get("preprocessing"), dict)
                else {}
            )
            raw_metrics = cfg.get("metrics") or cfg.get("evaluasi_test_set") or {}
            model_metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        except Exception as cfg_err:
            logger.warning("Gagal membaca %s: %s", config_path.name, cfg_err)

    class_names = resolve_class_names(metadata_cfg)

    candidate_path = MODEL_DIR / model_filename
    if not candidate_path.is_file():
        keras_files = sorted(MODEL_DIR.glob("*.keras"))
        if keras_files:
            candidate_path = keras_files[0]

    if not candidate_path.is_file():
        model = None
        model_path_loaded = None
        model_error = f"Model tidak ditemukan di {candidate_path}"
        _artifact_signature = _compute_artifact_signature()
        logger.warning(model_error)
        return

    try:
        loaded = keras.models.load_model(str(candidate_path), compile=False)
        if (
            isinstance(loaded.input_shape, tuple)
            and len(loaded.input_shape) >= 3
            and loaded.input_shape[1] is not None
            and loaded.input_shape[2] is not None
        ):
            input_size = (int(loaded.input_shape[1]), int(loaded.input_shape[2]))

        if (
            isinstance(loaded.output_shape, tuple)
            and len(loaded.output_shape) >= 2
            and loaded.output_shape[-1] is not None
            and int(loaded.output_shape[-1]) != len(class_names)
        ):
            logger.warning(
                "Jumlah output model (%s) berbeda dengan jumlah kelas (%s)",
                loaded.output_shape[-1],
                len(class_names),
            )

        # Warm-up satu kali agar prediksi pertama tidak lambat
        dummy = np.zeros((1, input_size[0], input_size[1], 3), dtype=np.float32)
        _ = loaded(dummy, training=False)

        model = loaded
        model_path_loaded = candidate_path
        model_error = None
        _artifact_signature = _compute_artifact_signature()
        logger.info(
            "Model %s berhasil dimuat dari %s (input=%sx%s, threshold=%.2f, reject=%s)",
            model_name,
            candidate_path,
            input_size[0],
            input_size[1],
            confidence_threshold,
            reject_class,
        )
    except Exception as error:
        model = None
        model_path_loaded = None
        model_error = f"{type(error).__name__}: {error}"
        _artifact_signature = _compute_artifact_signature()
        logger.exception("Model daun cabai gagal dimuat")


@app.get("/")
def index():
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return send_from_directory(FRONTEND_DIST, "index.html")
    return redirect("http://127.0.0.1:5173")


@app.get("/assets/<path:filename>")
def frontend_assets(filename: str):
    return send_from_directory(FRONTEND_DIST / "assets", filename)


@app.route("/api/health", methods=["GET", "OPTIONS"])
def health():
    if request.method == "OPTIONS":
        return ("", 204)
    ensure_model_up_to_date()
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": model_name,
        "model_architecture": model_architecture,
        "model_file": model_path_loaded.name if model_path_loaded else None,
        "model_error": model_error,
        "classes": class_names,
        "num_classes": len(class_names),
        "input_size": [input_size[0], input_size[1], 3],
        "confidence_threshold": confidence_threshold,
        "top2_margin_threshold": top2_margin_threshold,
        "reject_class": reject_class,
        "preprocessing": preprocessing_cfg,
        "metrics": model_metrics,
    })


def preprocess_image(stream, mode: str | None = None) -> tuple[np.ndarray, str]:
    """Prapemrosesan gambar sesuai mode:
    - 'crop'     : sama dengan Sel 6.1b (crop persegi 1:1 fokus ke daun) + PIL BILINEAR tanpa letterbox putih
    - 'letterbox': sama dengan Sel 6.1 & predict_example.py (letterbox putih + PIL BILINEAR)
    """
    active_mode = (mode or "").strip().lower()
    if active_mode not in ("crop", "letterbox"):
        active_mode = "letterbox" if bool(preprocessing_cfg.get("letterbox", True)) else "crop"

    do_exif = bool(preprocessing_cfg.get("exif_transpose", True))
    do_white_bg = bool(preprocessing_cfg.get("transparent_png_to_white", True))
    raw_pad = preprocessing_cfg.get("letterbox_pad_color", [255, 255, 255])
    pad_color = (
        (int(raw_pad[0]), int(raw_pad[1]), int(raw_pad[2]))
        if isinstance(raw_pad, (list, tuple)) and len(raw_pad) >= 3
        else (255, 255, 255)
    )

    with Image.open(stream) as im:
        if do_exif:
            im = ImageOps.exif_transpose(im)
        if do_white_bg and im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (*pad_color, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")

    if active_mode == "letterbox":
        w, h = im.size
        m = max(w, h)
        canvas = Image.new("RGB", (m, m), pad_color)
        canvas.paste(im, ((m - w) // 2, (m - h) // 2))
        image = canvas
    else:
        image = im

    prepared = image.resize((input_size[1], input_size[0]), Image.Resampling.BILINEAR)
    # Pertahankan piksel [0, 255] float32 (NHWC) tanpa dibagi 255 karena normalisasi sudah di dalam model.
    return np.expand_dims(np.asarray(prepared, dtype=np.float32), axis=0), active_mode


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)

    ensure_model_up_to_date()

    if model is None:
        return jsonify({
            "detail": (
                f"Model belum tersedia. Letakkan {DEFAULT_MODEL_FILENAME} "
                "dan model_metadata.json di hasil/model/."
            ),
        }), 503

    file = request.files.get("file")
    if file is None:
        return jsonify({"detail": "File gambar wajib diunggah."}), 422
    if not file.mimetype or not file.mimetype.startswith("image/"):
        return jsonify({"detail": "File harus berupa gambar."}), 422

    requested_mode = request.form.get("mode")

    try:
        array, used_mode = preprocess_image(file.stream, requested_mode)

        output = model(array, training=False)
        scores = np.asarray(output, dtype=np.float32).reshape(-1)
        if scores.size > 1 and (
            not (0.98 <= float(np.sum(scores)) <= 1.02) or float(np.min(scores)) < 0.0
        ):
            scores = softmax(scores)

        index = int(np.argmax(scores))
        raw_label = class_names[index] if index < len(class_names) else f"Class_{index + 1}"
        display_label = format_display_label(raw_label)
        probability = float(scores[index]) if scores.size > 1 else float(scores[0])
    except Exception as error:
        logger.exception("Prediksi gambar gagal")
        return jsonify({
            "detail": f"Gambar tidak dapat diproses: {type(error).__name__}",
        }), 500

    ranked = [
        {
            "raw_label": class_names[i] if i < len(class_names) else f"Class_{i + 1}",
            "label": format_display_label(
                class_names[i] if i < len(class_names) else f"Class_{i + 1}"
            ),
            "probability": round(float(value) * 100, 2),
        }
        for i, value in enumerate(scores)
    ]
    ranked.sort(key=lambda item: item["probability"], reverse=True)

    top_two_margin = (
        round(ranked[0]["probability"] - ranked[1]["probability"], 2)
        if len(ranked) > 1
        else None
    )
    is_ambiguous = (
        top_two_margin is not None and top_two_margin <= top2_margin_threshold
    )
    is_non_leaf = raw_label == reject_class
    below_threshold = (not is_non_leaf) and (probability < confidence_threshold)
    prediction_status = (
        "rejected_non_leaf"
        if is_non_leaf
        else ("low_confidence" if below_threshold else "accepted")
    )
    treatment = None if is_non_leaf else TREATMENT_GUIDES.get(raw_label)

    return jsonify({
        "filename": file.filename or "gambar-daun.jpg",
        "raw_label": raw_label,
        "label": display_label,
        "probability": round(probability * 100, 2),
        "is_ambiguous": is_ambiguous,
        "top_two_margin": top_two_margin,
        "top2_margin_threshold": top2_margin_threshold,
        "confidence_threshold": round(confidence_threshold * 100, 2),
        "below_threshold": below_threshold,
        "is_non_leaf": is_non_leaf,
        "reject_class": reject_class,
        "prediction_status": prediction_status,
        "preprocessing_mode": used_mode,
        "model_name": model_name,
        "treatment": treatment,
        "ranked": ranked,
    })


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"detail": "Ukuran gambar maksimal 10 MB."}), 413


load_model()


if __name__ == "__main__":
    import socket

    port = int(os.environ.get("PORT", "5000"))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(
                f"[ERROR] Port {port} masih dipakai server backend lama! "
                "Tutup jendela terminal backend lama terlebih dahulu lalu jalankan ulang python app.py."
            )
    print(f"Server Flask berjalan di http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=True, use_reloader=False)
