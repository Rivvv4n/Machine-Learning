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

Pertama kali, buat virtual environment Python 3.12 dan instal dependensi:
```powershell
cd Machine-Learning\backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Instal dependensi frontend:
```powershell
cd Machine-Learning\frontend
npm install
```

Setelah itu, jalankan `jalankan.bat` dari folder `Machine-Learning`. Backend berjalan di `http://127.0.0.1:5000` dan frontend di `http://127.0.0.1:5173`. Buka **http://127.0.0.1:5173** di browser.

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

## Evaluasi Model

Menu **Evaluasi model** di sidebar membaca metrik dari `metrics` di `hasil/model/model_metadata.json`. Isi dengan hasil nyata dari data uji dan log training; halaman tidak membuat angka evaluasi sendiri. Bentuk datanya:

```json
{
  "top2_margin_threshold": 10,
  "metrics": {
    "confusion_matrix": [],
    "per_class": {},
    "training_history": {
      "accuracy": [],
      "val_accuracy": [],
      "loss": [],
      "val_loss": []
    }
  }
}
```

`confusion_matrix` harus berupa matriks persegi dengan urutan kelas sesuai `class_names`. Nilai precision/recall/F1 diisi angka hasil evaluasi (rasio 0–1 atau persentase), `support` jumlah sampel uji, dan array `training_history` berisi nilai per epoch. `top2_margin_threshold` adalah batas selisih dalam poin persentase; jika selisih prediksi teratas dan kedua tidak melebihi batas ini, aplikasi menampilkan kemungkinan dua kelas dan menahan saran penanganan.
