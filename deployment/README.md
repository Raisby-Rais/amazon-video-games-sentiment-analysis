# Sentiment Analysis API (Amazon Video Games)

Backend service berbasis **FastAPI** untuk melakukan klasifikasi sentimen ulasan Amazon Video Games menggunakan model **TF-IDF + Logistic Regression**.

Model mengklasifikasikan ulasan menjadi dua kelas:
- `positive` — ulasan positif (label 1).
- `negative` — ulasan negatif (label 0).

## Struktur Project

```text
sentiment-api/
├── app/
│   └── main.py
├── model/
│   ├── sentiment_model.pkl
│   └── sentiment_model.joblib
├── scripts/
│   ├── convert_to_joblib.py
│   └── verify_inference.py
├── postman/
│   └── sentiment_api.postman_collection.json
├── requirements.txt
├── .env.example
└── README.md
```

## Setup Environment

Buat dan aktifkan virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install seluruh dependencies:

```bash
pip install -r requirements.txt
```

## Step 1 — Export dan Verifikasi Model

Konversi model asli `.pkl` ke format `.joblib`:

```bash
python scripts/convert_to_joblib.py
```

Lakukan verifikasi hasil konversi dan inference:

```bash
python scripts/verify_inference.py
```

Proses verifikasi memastikan model berhasil dimuat dan menghasilkan prediksi yang konsisten dengan model asli.

## Step 2 — Menjalankan API

Atur API Key melalui environment variable.

Windows PowerShell:

```powershell
$env:API_KEY="rahasia123"
```

Jalankan FastAPI:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

API berjalan di:

`http://127.0.0.1:8000`

Dokumentasi interaktif Swagger UI:

`http://127.0.0.1:8000/docs`

Gunakan tombol **Authorize** pada Swagger UI dan masukkan API Key untuk melakukan autentikasi.

## Step 3 — API Endpoints

### 1. Health Check

**GET** `/health`

Digunakan untuk memeriksa status API dan memastikan model berhasil dimuat.

### 2. Sentiment Prediction

**POST** `/predict`

Header autentikasi:

```text
x-api-key: rahasia123
```

Contoh request:

```json
{
  "title": "Amazing game",
  "text": "Great graphics and super fun gameplay!"
}
```

Keterangan:
- `title`: judul ulasan (opsional).
- `text`: isi ulasan (wajib).

Contoh response:

```json
{
  "model_name": "sentiment-logreg",
  "model_version": "bc12133fb053",
  "label": "positive",
  "score": 0.9957575825039622,
  "threshold": 0.5,
  "status": "ok"
}
```

Keterangan response:
- `model_name`: nama model yang digunakan.
- `model_version`: identitas versi model berdasarkan hash.
- `label`: hasil klasifikasi sentimen.
- `score`: probabilitas kelas positive (P(y=1)).
- `threshold`: batas penentuan kelas, yaitu 0.5.
- `status`: status proses prediksi.

Label ditentukan menggunakan aturan:
- `positive` jika score >= threshold.
- `negative` jika score < threshold.

## Step 4 — Pengujian API

Pengujian dilakukan menggunakan Swagger UI dengan hasil sebagai berikut:

| Pengujian | Expected HTTP Status | Hasil |
|---|---:|---|
| Health Check | 200 | PASS |
| Prediksi sentimen positif | 200 | PASS |
| Prediksi sentimen negatif | 200 | PASS |
| Request tanpa API Key | 401 | PASS |
| Request dengan API Key salah | 401 | PASS |
| Input text kosong | 422 | PASS |
| Field text tidak dikirim | 422 | PASS |

### HTTP Status Codes

| Kode | Keterangan |
|---|---|
| 200 | Request berhasil diproses |
| 401 | API Key hilang atau tidak valid |
| 422 | Input tidak memenuhi validasi |
| 500 | Terjadi kesalahan pada proses server atau inference |

## Step 5 — Postman (Opsional)

Project menyediakan Postman Collection pada:

`postman/sentiment_api.postman_collection.json`

Collection dapat diimpor ke Postman untuk menjalankan pengujian API secara terpisah. Sesuaikan API Key dengan environment variable yang digunakan.

Pengujian yang telah dilakukan dan dicatat dalam dokumentasi ini menggunakan Swagger UI.

## Model Performance

Model menggunakan kombinasi TF-IDF Vectorizer dan Logistic Regression.

Konfigurasi TF-IDF:
- `max_features`: 50000
- `ngram_range`: (1, 2)
- `stop_words`: english

Konfigurasi Logistic Regression:
- `class_weight`: balanced
- `max_iter`: 1000
- `random_state`: 42

Hasil evaluasi pada data validasi:
- **Macro-F1:** 0.9178
- **Accuracy:** 0.91785
- **Jumlah data validasi:** 20.000 ulasan

## Catatan

- Teks yang digunakan untuk prediksi merupakan gabungan `title` dan `text`.
- Format penggabungan teks mengikuti proses preprocessing saat training model.
- Model yang digunakan oleh API adalah `sentiment_model.joblib`.
- API Key disimpan melalui environment variable `API_KEY`, bukan ditulis langsung pada source code.
