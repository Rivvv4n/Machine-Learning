# Deteksi Daun Cabai (CabaiSehat)

Frontend React/Vite dan backend Flask untuk mengunggah foto atau mengambil gambar langsung dari **kamera** guna mendeteksi kondisi/penyakit daun cabai menggunakan model **EfficientNetB0** (`.keras`), lengkap dengan **saran pengobatan & penanganan berbasis literatur ilmiah (Jurnal & E-Book Kementerian Pertanian/Balitsa)**.

## Struktur Folder

```text
Machine-Learning/
├── backend/
│   ├── app.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── hasil/
    └── model/
        ├── model_daun_cabai_final.keras
        ├── model_metadata.json
        └── label_map_lokal.json
```

## Jalankan di Windows

Terminal 1 — Backend Flask (`http://127.0.0.1:5000`):
```powershell
cd Machine-Learning\backend
python app.py
```

Terminal 2 — Frontend Vite (`http://127.0.0.1:5173`):
```powershell
cd Machine-Learning\frontend
npm install
npm run dev
```

Buka **http://127.0.0.1:5173** di browser.

## Konfigurasi Model

Backend secara otomatis membaca artefak di `hasil/model/`:
- `model_daun_cabai_final.keras` — Model Keras v3 EfficientNetB0 (`keras 3.15+`, input `224x224x3` RGB `float32` skala `0-255`, layer `Rescaling` & `Normalization` bawaan di dalam model, output `Softmax` 7 kelas).
- `model_metadata.json` — Metadata arsitektur (`model_architecture: "efficientnetb0"`), ukuran input (`input_size: [224, 224, 3]`), ambang keyakinan (`confidence_threshold: 0.65`), dan kelas penolakan (`reject_class: "Non_Leaf"`).
- `label_map_lokal.json` — Daftar 7 kelas deteksi:
  1. `Bacterial_Spot` (Bercak Bakteri)
  2. `Cercospora_Leaf_Spot` (Bercak Daun Cercospora)
  3. `Curl_Virus` (Virus Keriting)
  4. `Healthy_Leaf` (Daun Sehat)
  5. `Non_Leaf` (Bukan Daun Cabai)
  6. `Nutrition_Deficiency` (Defisiensi Nutrisi)
  7. `Powdery_Mildew` (Embun Tepung)

Prediksi adalah indikasi model untuk mendukung pengamatan lapangan, bukan diagnosis final.
