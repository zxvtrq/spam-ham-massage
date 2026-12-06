# Sistem Deteksi Pesan Bahasa Indonesia: Ham, Spam & Phishing (Python ML + JS Web)

Proyek ini adalah aplikasi web berbasis **Machine Learning** untuk mengklasifikasikan pesan chat, SMS, maupun email berbahasa Indonesia ke dalam tiga kategori:
- **Ham (`0`)**: Pesan normal dan aman.
- **Phishing / Penipuan (`1`)**: Pesan berbahaya yang mencoba mencuri kredensial (PIN/OTP/kata sandi), mengirim file `.apk` palsu, atau mengarahkan ke tautan penipuan.
- **Spam / Promo (`2`)**: Pesan promosi massal atau iklan yang tidak diinginkan.

---

## Rekomendasi Dataset Bahasa Indonesia

Dataset awal (`250000+` berbahasa Inggris) telah diganti dengan dukungan penuh untuk **dataset berbahasa Indonesia** serta fitur **penggabungan banyak CSV sekaligus (`--data-dir data/`)** agar Anda bisa memperbesar jumlah data latih secara bertahap:

1. **Dataset Utama 3 Kelas Bahasa Indonesia (`Ham`, `Penipuan/Phishing`, `Promo/Spam`)**:
   - [Indonesian SMS Spam Dataset (Yudi Wibisono)](https://yudiwbs.wordpress.com/category/text-processing/) atau cerminannya di GitHub Gist (`dataset_sms_spam_v2.csv`) / Kaggle ([gevabriel/indonesian-sms-spam](https://www.kaggle.com/datasets/gevabriel/indonesian-sms-spam)).
   - Berisi 1.143 pesan SMS berbahasa Indonesia dengan 3 kelas (`0` Normal/Ham, `1` Penipuan/Fraud, `2` Promo/Spam).
2. **Dataset Tambahan untuk Memperbanyak Data (`--data-dir data/`)**:
   - [Indonesian + English SMS Spam/Ham Dataset (Kaggle)](https://www.kaggle.com/datasets/crystalbaby/indonesian-english-sms-spamham-dataset) — berisi **6.311 pesan** gabungan Bahasa Indonesia dan Inggris (`Ham` dan `Spam`) untuk memperkaya kosakata dan jumlah sampel.
   - Anda juga dapat menambahkan file `.csv` lain (kolom teks + label `0/1/2` atau `normal/penipuan/promo`) ke dalam folder `data/`, lalu `ml/train.py` akan otomatis menggabungkan seluruh file dan menghapus duplikat.

---

## Struktur Proyek

```text
spam-ham-phishing-detector/
├── README.md                  # Dokumentasi lengkap proyek & panduan menjalankan aplikasi
├── requirements.txt           # Daftar library Python yang dibutuhkan
├── .gitignore                 # Mengecualikan venv, dataset besar, dan file model dari Git
├── data/                      # Folder penyimpanan 1 atau beberapa file CSV dataset Bahasa Indonesia
├── models/                    # Folder output model terlatih (classifier.joblib & model_metrics.json)
├── ml/
│   ├── __init__.py
│   ├── preprocessing.py       # Pembersihan teks Bahasa Indonesia (URL/email/HP/USSD) & indikator risiko
│   └── train.py               # Pipeline TF-IDF (Word + Char N-gram) + LogisticRegression & multi-CSV loader
├── backend/
│   ├── __init__.py
│   ├── predictor.py           # Service untuk memuat model .joblib dan melakukan inferensi tunggal/batch
│   └── main.py                # Server FastAPI (/api/predict, /api/predict-batch, /api/model-info) + static web
└── frontend/
    ├── index.html             # Antarmuka web (Analisis Tunggal, Uji Batch, Performa Model)
    ├── styles.css             # Tata letak dan styling modern responsif
    └── app.js                 # Logika JavaScript (Fetch API ke backend Python, riwayat localStorage)
```

---

## Arsitektur & Cara Kerja

1. **Prapemrosesan Khusus Bahasa Indonesia (`ml/preprocessing.py`)**:
   - Menormalkan URL (`__url__`), email (`__email__`), kode USSD seperti `*123#` (`__ussd__`), nomor HP Indonesia `+62`/`08...` (`__phone__`), dan angka (`__num__`).
   - Ekstraktor risiko (`extract_risk_indicators()`) mendeteksi kata kunci penipuan khas Indonesia (*rekening diblokir, pin, otp, brimo, livin, .apk, kurir, undangan*) maupun promosi (*diskon, kuota, pinjol, slot, cashback*).
2. **Pelatihan Model (`ml/train.py`)**:
   - Menggabungkan **Word N-gram `(1, 2)`** dan **Character N-gram `(3, 5)`** melalui `FeatureUnion` agar model tetap akurat meskipun pesan memakai singkatan chat/SMS seperti `dgn`, `yg`, `trf`, `rek`, atau `hub`.
   - Menggunakan `LogisticRegression(class_weight="balanced")` sehingga kelas minoritas seperti Phishing/Penipuan tetap terdeteksi dengan baik.
   - Mendukung pemetaan label otomatis (`0/ham/normal`, `1/phishing/penipuan/fraud/smishing`, `2/spam/promo`).
3. **Backend Python (`backend/main.py`) & Frontend JS (`frontend/`)**:
   - FastAPI menyajikan REST API sekaligus file web statis di `http://127.0.0.1:8000`.

---

## Panduan Instalasi & Menjalankan Proyek

### 1. Siapkan Virtual Environment & Pasang Dependensi
```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Siapkan Dataset Bahasa Indonesia
Letakkan file `.csv` dataset ke dalam folder `data/` (misalnya `data/dataset_sms_spam_v1.csv`, dan opsional tambahkan CSV lain ke `data/` untuk memperbanyak sampel).

### 3. Latih Model Machine Learning
- **Melatih dari 1 file CSV**:
  ```bash
  python -m ml.train --data-path data/dataset_sms_spam_v1.csv
  ```
- **Melatih dengan menggabungkan SEMUA file CSV di folder `data/` (disarankan jika ingin banyak data)**:
  ```bash
  python -m ml.train --data-dir data/
  ```
- **Atau unduh langsung dari Kaggle via `kagglehub`**:
  ```bash
  python -m ml.train --kagglehub
  ```

### 4. Jalankan Web Server
```bash
uvicorn backend.main:app --reload --port 8000
```
Buka `http://127.0.0.1:8000` di browser (atau `http://127.0.0.1:8000/docs` untuk Swagger UI).

---

## Daftar Endpoint API

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Memeriksa status server dan apakah model sudah dimuat |
| `GET` | `/api/model-info` | Mengambil info model, kelas target, dan metrik evaluasi |
| `POST` | `/api/predict` | Memprediksi 1 teks (`{"text": "..."}`) |
| `POST` | `/api/predict-batch` | Memprediksi hingga 100 teks sekaligus (`{"texts": ["...", "..."]}`) |
| `POST` | `/api/reload-model` | Memuat ulang model dari disk tanpa restart server |
