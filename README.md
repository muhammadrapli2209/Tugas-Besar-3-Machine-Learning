# Tugas Besar 3 Machine Learning: Prediksi Customer Churn

Aplikasi web berbasis Streamlit untuk memprediksi apakah seorang pelanggan berpotensi berhenti berlangganan (churn), lengkap dengan persentase probabilitasnya.

## Fitur
- Form input yang dibuat otomatis sesuai fitur pada model
- Hasil prediksi Churn / Tidak Churn
- Probabilitas untuk kedua kelas

## Struktur File
```
.
├── app.py                       # Aplikasi Streamlit
├── churn_model_artifact.joblib  # Model hasil training
├── requirements.txt             # Daftar library
└── README.md                    # Dokumentasi
```

## Cara Menjalankan
Gunakan Python 3.10 sampai 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.