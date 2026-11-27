# Deteksi Daun Cabai

Frontend React/Vite dan backend Flask untuk mengunggah foto daun dan mendapatkan prediksi kelas kondisi daun.

Struktur mengikuti pola folder praktikum:

```text
backend/
  app.py
  requirements.txt
  venv/
frontend/
  src/
  index.html
  package.json
  vite.config.js
```

## Jalankan di Windows

Terminal 1 - backend:
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Terminal 2 - frontend:
```powershell
cd frontend
npm install
npm run dev
```

Buka **http://127.0.0.1:5173**. Backend Flask tersedia di **http://127.0.0.1:5000**.

## Pasang model

Letakkan model ONNX pada path berikut:

```text
hasil/
└── model/
    └── daun_cabai.onnx
```

Model menerima gambar berukuran 224 x 224, format tensor `NCHW`, tipe `float32`, dan piksel bernilai `0-1`. Urutan keluaran harus sama dengan daftar kelas berikut secara default:

```text
Sehat, Layu, Bercak, Kering
```

Urutan kelas dapat disesuaikan melalui `hasil/model/classes.json`:

```json
{
  "classes": ["Sehat", "Layu", "Bercak", "Kering"],
  "input_size": [224, 224]
}
```

Tanpa artefak model, website tetap dapat dijalankan tetapi endpoint prediksi mengembalikan status belum siap (503), bukan hasil simulasi.

## Struktur

```text
backend/       Flask dan integrasi model ONNX
frontend/      React, Vite, dan UI
backend/app.py  Entry point Flask
```

Prediksi adalah indikasi model untuk mendukung pengamatan lapangan, bukan diagnosis final.
