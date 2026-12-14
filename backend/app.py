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
import tensorflow as tf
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

DEFAULT_TTA_VARIANTS = ("original", "flip_h", "flip_v", "zoom_90")
TTA_VARIANT_LABELS = {
    "original": "Asli",
    "flip_h": "Flip Horizontal",
    "flip_v": "Flip Vertikal",
    "zoom_90": "Zoom 90%",
}

model: keras.Model | None = None
model_error: str | None = None
model_architecture: str = "resnet50"
model_name: str = "ResNet50"
model_path_loaded: Path | None = None
class_names: list[str] = DEFAULT_CLASSES.copy()
input_size: tuple[int, int] = (224, 224)
confidence_threshold: float = 0.65
reject_class: str = "Non_Leaf"
decision_rule: str = (
    "DITOLAK jika kelas top-1 == reject_class ATAU "
    "confidence < confidence_threshold ATAU kesepakatan TTA < tta_min_agreement"
)
preprocessing_cfg: dict = {}
center_crop_square: bool = True
use_tta: bool = True
tta_variants: list[str] = list(DEFAULT_TTA_VARIANTS)
tta_min_agreement: int = 3
model_metrics: dict = {}
_inference_lock = threading.Lock()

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
        return "ResNet50"
    return MODEL_DISPLAY_NAMES.get(cleaned.lower(), cleaned)


def parse_input_size(raw_size: object) -> tuple[int, int]:
    if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2:
        return (int(raw_size[0]), int(raw_size[1]))
    if isinstance(raw_size, (int, float)):
        size = int(raw_size)
        return (size, size)
    return (224, 224)


def _extract_classes_from_mapping(data: dict) -> list[str] | None:
    raw_classes = data.get("class_names")
    from_list = (
        [str(name) for name in raw_classes]
        if isinstance(raw_classes, list) and raw_classes
        else None
    )
    label_map = data.get("label_map")
    from_map = None
    if isinstance(label_map, dict) and label_map:
        ordered = sorted(label_map.items(), key=lambda item: int(item[1]))
        from_map = [str(name) for name, _ in ordered]

    if from_list and from_map and from_list != from_map:
        logger.warning(
            "Urutan class_names (%s) berbeda dari label_map (%s); menggunakan label_map.",
            from_list,
            from_map,
        )
        return from_map
    return from_list or from_map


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


def load_model() -> None:
    """Muat model dan aturan metadata satu kali saat server dijalankan."""
    global model, model_error, model_architecture, model_name, model_path_loaded
    global class_names, input_size, confidence_threshold, reject_class, decision_rule
    global preprocessing_cfg, center_crop_square, use_tta, tta_variants, tta_min_agreement
    global model_metrics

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
            reject_class = str(cfg.get("reject_class", "Non_Leaf"))
            if cfg.get("decision_rule"):
                decision_rule = str(cfg["decision_rule"])

            preprocessing_cfg = (
                cfg.get("preprocessing", {})
                if isinstance(cfg.get("preprocessing"), dict)
                else {}
            )
            center_crop_square = bool(preprocessing_cfg.get("center_crop_square", True))
            use_tta = bool(preprocessing_cfg.get("tta", True))
            raw_variants = preprocessing_cfg.get("tta_variants", list(DEFAULT_TTA_VARIANTS))
            if isinstance(raw_variants, list) and raw_variants:
                filtered_variants = [
                    str(v) for v in raw_variants if str(v) in DEFAULT_TTA_VARIANTS
                ]
                tta_variants = filtered_variants or list(DEFAULT_TTA_VARIANTS)
            else:
                tta_variants = list(DEFAULT_TTA_VARIANTS)
            tta_min_agreement = int(preprocessing_cfg.get("tta_min_agreement", 3))

            merged_metrics: dict = {}
            if isinstance(cfg.get("metrics"), dict):
                merged_metrics.update(cfg["metrics"])
            if isinstance(cfg.get("evaluasi_test_set"), dict):
                merged_metrics["evaluasi_test_set"] = cfg["evaluasi_test_set"]
                for k, v in cfg["evaluasi_test_set"].items():
                    merged_metrics.setdefault(k, v)
            if isinstance(cfg.get("evaluasi_foto_lapangan"), dict):
                merged_metrics["evaluasi_foto_lapangan"] = cfg["evaluasi_foto_lapangan"]
            if isinstance(cfg.get("data_split"), dict):
                merged_metrics["data_split"] = cfg["data_split"]
            if cfg.get("dibuat_pada"):
                merged_metrics["dibuat_pada"] = cfg["dibuat_pada"]
            model_metrics = merged_metrics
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
        logger.warning(model_error)
        return

    try:
        loaded = tf.keras.models.load_model(str(candidate_path), compile=False)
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

        # Warm-up satu kali saat server start sesuai ukuran batch TTA agar prediksi pertama cepat
        warmup_batch = len(tta_variants) if use_tta else 1
        dummy = np.zeros((warmup_batch, input_size[0], input_size[1], 3), dtype=np.float32)
        _ = loaded.predict(dummy, verbose=0)

        model = loaded
        model_path_loaded = candidate_path
        model_error = None
        logger.info(
            "Model %s berhasil dimuat sekali dari %s (input=%sx%s, threshold=%.2f, reject=%s, TTA=%s min=%s/%s)",
            model_name,
            candidate_path,
            input_size[0],
            input_size[1],
            confidence_threshold,
            reject_class,
            use_tta,
            tta_min_agreement,
            len(tta_variants) if use_tta else 1,
        )
    except Exception as error:
        model = None
        model_path_loaded = None
        model_error = f"{type(error).__name__}: {error}"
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
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": model_name,
        "model_architecture": model_architecture,
        "model_file": model_path_loaded.name if model_path_loaded else None,
        "model_error": model_error,
        "tf_version": tf.__version__,
        "keras_version": keras.__version__,
        "classes": class_names,
        "num_classes": len(class_names),
        "input_size": [input_size[0], input_size[1], 3],
        "confidence_threshold": confidence_threshold,
        "reject_class": reject_class,
        "decision_rule": decision_rule,
        "tta_enabled": use_tta,
        "tta_variants": tta_variants,
        "tta_min_agreement": tta_min_agreement,
        "center_crop_square": center_crop_square,
        "preprocessing": preprocessing_cfg,
        "metrics": model_metrics,
    })


def preprocess_image(stream) -> tuple[np.ndarray, list[str]]:
    """Prapemrosesan gambar identik dengan notebook & predict_example.py:
    1. Perbaiki rotasi EXIF (ImageOps.exif_transpose)
    2. PNG transparan ditempel di latar putih (255, 255, 255), konversi ke RGB
    3. Crop persegi 1:1 dari tengah bila gambar belum persegi (w != h)
    4. TTA 4 variasi (original, flip_h, flip_v, zoom_90) bila aktif di metadata
    5. Resize 224x224 menggunakan PIL BILINEAR
    6. Skala piksel 0-255 float32 TANPA dibagi 255
    """
    do_exif = bool(preprocessing_cfg.get("exif_transpose", True))
    do_white_bg = bool(preprocessing_cfg.get("transparent_png_to_white", True))
    interp_name = str(preprocessing_cfg.get("interpolation", "bilinear")).strip().lower()
    resample_map = {
        "bilinear": Image.Resampling.BILINEAR,
        "nearest": Image.Resampling.NEAREST,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
    }
    resample_filter = resample_map.get(interp_name, Image.Resampling.BILINEAR)

    with Image.open(stream) as opened:
        im = ImageOps.exif_transpose(opened) if do_exif else opened.copy()
        if do_white_bg and im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")

    if center_crop_square:
        w, h = im.size
        if w != h:
            side = min(w, h)
            im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))

    target_wh = (input_size[1], input_size[0])
    if use_tta and tta_variants:
        w, h = im.size
        z = max(1, int(round(min(w, h) * 0.90)))
        zoom90 = im.crop(((w - z) // 2, (h - z) // 2, (w + z) // 2, (h + z) // 2))
        views: list[Image.Image] = []
        used_variants: list[str] = []
        for variant in tta_variants:
            if variant == "original":
                views.append(im)
                used_variants.append("original")
            elif variant == "flip_h":
                views.append(ImageOps.mirror(im))
                used_variants.append("flip_h")
            elif variant == "flip_v":
                views.append(ImageOps.flip(im))
                used_variants.append("flip_v")
            elif variant == "zoom_90":
                views.append(zoom90)
                used_variants.append("zoom_90")
        if views:
            batch = np.stack(
                [
                    np.asarray(v.resize(target_wh, resample_filter), dtype=np.float32)
                    for v in views
                ],
                axis=0,
            )
            return batch, used_variants

    resized = im.resize(target_wh, resample_filter)
    # Pertahankan piksel [0, 255] float32 (NHWC) tanpa dibagi 255 karena normalisasi sudah di dalam model.
    return np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0), ["original"]


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)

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

    try:
        batch, used_variants = preprocess_image(file.stream)

        with _inference_lock:
            raw_output = model.predict(batch, verbose=0)

        batch_probs = np.asarray(raw_output, dtype=np.float32)
        if batch_probs.ndim == 1:
            batch_probs = batch_probs.reshape(1, -1)

        if batch_probs.shape[-1] > 1:
            row_sums = np.sum(batch_probs, axis=1)
            if np.any((row_sums < 0.98) | (row_sums > 1.02)) or float(np.min(batch_probs)) < 0.0:
                batch_probs = np.stack([softmax(row) for row in batch_probs], axis=0)

        scores = np.mean(batch_probs, axis=0)
        index = int(np.argmax(scores))
        raw_label = class_names[index] if index < len(class_names) else f"Class_{index + 1}"
        display_label = format_display_label(raw_label)
        probability = float(scores[index]) if scores.size > 1 else float(scores[0])
    except Exception as error:
        logger.exception("Prediksi gambar gagal")
        return jsonify({
            "detail": f"Gambar tidak dapat diproses: {type(error).__name__}",
        }), 500

    n_views = int(batch_probs.shape[0])
    per_view_top_idx = np.argmax(batch_probs, axis=1)
    tta_agreement = int(np.sum(per_view_top_idx == index))
    tta_consistent = (n_views <= 1) or (tta_agreement >= tta_min_agreement)

    order = np.argsort(-scores)
    ranked = []
    for i in order:
        idx_i = int(i)
        cls_raw = class_names[idx_i] if idx_i < len(class_names) else f"Class_{idx_i + 1}"
        val = float(scores[idx_i])
        ranked.append({
            "raw_label": cls_raw,
            "label": format_display_label(cls_raw),
            "probability": round(val * 100, 2),
        })

    second_candidate = ranked[1] if len(ranked) > 1 else None
    top_two_margin = (
        round((float(scores[int(order[0])]) - float(scores[int(order[1])])) * 100, 2)
        if len(order) > 1
        else None
    )

    tta_details = []
    for view_idx, variant_key in enumerate(used_variants):
        v_top = int(per_view_top_idx[view_idx])
        v_raw = class_names[v_top] if v_top < len(class_names) else f"Class_{v_top + 1}"
        tta_details.append({
            "variant": variant_key,
            "variant_label": TTA_VARIANT_LABELS.get(variant_key, variant_key),
            "raw_label": v_raw,
            "label": format_display_label(v_raw),
            "probability": round(float(batch_probs[view_idx, v_top]) * 100, 2),
            "agrees_with_top1": bool(v_top == index),
        })

    is_non_leaf = raw_label == reject_class
    below_threshold = probability < confidence_threshold
    low_tta_agreement = not tta_consistent
    is_rejected = is_non_leaf or below_threshold or low_tta_agreement

    rejection_reasons: list[str] = []
    if is_non_leaf:
        rejection_reasons.append(
            f"Kelas teratas adalah {format_display_label(reject_class)} ({reject_class})."
        )
    if below_threshold:
        rejection_reasons.append(
            f"Confidence model ({probability * 100:.2f}%) di bawah ambang minimum {confidence_threshold * 100:g}%."
        )
    if low_tta_agreement:
        rejection_reasons.append(
            f"Kesepakatan TTA hanya {tta_agreement}/{n_views} variasi (minimal {tta_min_agreement}/{n_views})."
        )

    prediction_status = "rejected" if is_rejected else "accepted"
    rejection_message = (
        "Foto bukan daun cabai atau kurang jelas, coba foto lagi."
        if is_rejected
        else None
    )
    treatment = None if is_rejected else TREATMENT_GUIDES.get(raw_label)

    return jsonify({
        "filename": file.filename or "gambar-daun.jpg",
        # Field kompatibel persis dengan predict_example.py untuk verifikasi langsung
        "kelas_top1": raw_label,
        "confidence": round(probability, 4),
        "tta_sepakat": f"{tta_agreement}/{n_views}",
        "ditolak": is_rejected,
        # Field lengkap untuk antarmuka web
        "raw_label": raw_label,
        "label": display_label,
        "probability": round(probability * 100, 2),
        "second_candidate": second_candidate,
        "top_two_margin": top_two_margin,
        "confidence_threshold": round(confidence_threshold * 100, 2),
        "is_rejected": is_rejected,
        "rejection_message": rejection_message,
        "rejection_reasons": rejection_reasons,
        "below_threshold": below_threshold,
        "is_non_leaf": is_non_leaf,
        "low_tta_agreement": low_tta_agreement,
        "tta_agreement": tta_agreement,
        "tta_total": n_views,
        "tta_min_agreement": tta_min_agreement,
        "tta_consistent": tta_consistent,
        "tta_details": tta_details,
        "reject_class": reject_class,
        "prediction_status": prediction_status,
        "preprocessing_mode": "crop_1to1_tta" if (use_tta and n_views > 1) else "crop_1to1",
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
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Server Flask berjalan di http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=debug_mode, use_reloader=False)
