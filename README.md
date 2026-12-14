# Deteksi Daun Cabai (CabaiSehat)

Frontend React/Vite dan backend Flask untuk mengunggah foto atau mengambil gambar langsung dari **kamera** guna mendeteksi kondisi/penyakit daun cabai menggunakan model **ResNet50** (`.keras`, TensorFlow 2.21 / Keras 3), lengkap dengan **Crop 1:1 + Test-Time Augmentation (TTA 4 variasi)**, aturan penolakan otomatis, serta **saran pengobatan & penanganan berbasis literatur ilmiah (Jurnal & E-Book Kementerian Pertanian/Balitsa)**.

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
        └── predict_example.py
```

## Clone Repositori (Git LFS)

File model `hasil/model/model_daun_cabai_final.keras` (~207 MB) disimpan menggunakan **Git LFS** (`.gitattributes`). Pastikan Git LFS aktif agar file model terunduh penuh (bukan sekadar file *pointer*):

- **Clone pertama kali:**
  ```powershell
  git lfs install
  git clone https://github.com/Rivvv4n/Machine-Learning.git
  ```
- **Jika sudah pernah `git clone` sebelumnya:**
  ```powershell
  cd Machine-Learning
  git lfs install
  git pull
  git lfs pull
  ```
- **Alternatif tanpa Git LFS:** Jika `git-lfs` tidak tersedia, buka file `hasil/model/model_daun_cabai_final.keras` di halaman repositori GitHub, klik **Download raw file**, lalu letakkan ke folder `hasil/model/`.

## Jalankan di Windows

Pastikan Python menggunakan **TensorFlow 2.21 / Keras 3.15+**:
```powershell
cd Machine-Learning\backend
python -m pip install -r requirements.txt
```

Instal dependensi frontend:
```powershell
cd Machine-Learning\frontend
npm install
```

Setelah itu, jalankan `jalankan.bat` dari folder `Machine-Learning`. Backend berjalan di `http://127.0.0.1:5000` (model ResNet50 dimuat satu kali saat server start) dan frontend di `http://127.0.0.1:5173`. Buka **http://127.0.0.1:5173** di browser.

## Konfigurasi Model & Pipeline Inferensi

Backend membaca seluruh kelas, ambang, dan aturan secara dinamis dari `hasil/model/model_metadata.json` (identik dengan `predict_example.py`):
- **Model**: `model_daun_cabai_final.keras` (`ResNet50`, dimuat sekali dengan `compile=False`).
- **Prapemrosesan**:
  1. Koreksi orientasi EXIF (`ImageOps.exif_transpose`)
  2. PNG transparan ditempel di latar putih `(255, 255, 255)`, konversi ke `RGB`
  3. Crop persegi `1:1` dari tengah (atau crop interaktif `1:1` dari frontend)
  4. Resize `224×224` dengan interpolasi `BILINEAR`
  5. Skala piksel `0–255 float32` **tanpa dibagi 255**
- **TTA 4 Variasi**: `original`, `flip_h`, `flip_v`, dan `zoom_90` dirata-rata probabilitasnya.
- **Aturan Penolakan**: Foto **ditolak** (tanpa menampilkan tebakan penyakit sebagai diagnosis) apabila:
  - Kelas teratas adalah `Non_Leaf`, **ATAU**
  - Confidence `< 0.65` (`65%`), **ATAU**
  - Kesepakatan TTA `< 3` dari `4` variasi.
- **Urutan 7 Kelas**:
  1. `Bacterial_Spot` (Bercak Bakteri)
  2. `Cercospora_Leaf_Spot` (Bercak Daun Cercospora)
  3. `Curl_Virus` (Virus Keriting)
  4. `Healthy_Leaf` (Daun Sehat)
  5. `Non_Leaf` (Bukan Daun Cabai)
  6. `Nutrition_Deficiency` (Defisiensi Nutrisi)
  7. `Powdery_Mildew` (Embun Tepung)

## Verifikasi Kesamaan Web vs `predict_example.py`

Untuk membandingkan hasil 13 foto lapangan antara skrip `predict_example.py` dan endpoint web `/api/predict`:
```powershell
python Machine-Learning\hasil\model\predict_example.py foto1.jpg foto2.jpg
```
Pada posisi crop default (tengah `1:1`), frontend mengirimkan file asli ke backend sehingga hasil `kelas_top1`, `confidence`, `tta_sepakat`, dan `ditolak` di web sama persis dengan `predict_example.py`.

> **Catatan:** Hasil deteksi ini adalah alat bantu pengamatan awal budidaya dan **bukan diagnosis ahli**. Untuk hosting dengan memori terbatas, pertimbangkan varian model ringan seperti `MobileNetV2` (~25 MB).
