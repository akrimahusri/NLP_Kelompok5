
# 🕌 Chatbot Wisata Aceh

Sistem Tanya Jawab (Question Answering) Otomatis berbahasa Indonesia yang dapat menjawab pertanyaan seputar wisata di provinsi Aceh. Proyek ini membandingkan 3 buah pendekatan: **IndoBERT**, **XLM-R**, dan **TF-IDF + BM25**. Selain itu, sistem menggunakan LLM Llama3 (melalui Groq API) untuk merapikan hasil jawaban dari IndoBERT agar lebih interaktif dan ramah bagi pengguna.

---

## 📂 Struktur Direktori

Pastikan Anda memiliki struktur direktori seperti di bawah ini agar aplikasi Streamlit berjalan dengan baik:

```text
chatbot_wisata_aceh/
├── app.py                      # Aplikasi utama Streamlit
├── retriever.py                # Modul Hybrid Retriever (TF-IDF + BM25)
├── qa_models.py                # Modul Load Model & Inference
├── groq_polish.py              # Modul integrasi Groq LLM
├── utils.py                    # Berbagai fungsi pembantu (helper)
├── requirements.txt            # Daftar library yang dibutuhkan
├── .env                        # Konfigurasi variabel environment (GROQ_API_KEY)
├── README.md                   # Dokumentasi proyek
├── data/
│   └── konteks_wisata_aceh.json  # File corpus informasi wisata Aceh
├── models/
│   ├── model_indobert/         # Folder model IndoBERT (HuggingFace format)
│   └── model_xlmr/             # Folder model XLM-R (HuggingFace format)
└── results/
    ├── evaluasi_final.json     # Metrik evaluasi keseluruhan (EM, F1)
    ├── predictions_indobert.json # Sample prediksi IndoBERT
    ├── predictions_xlmr.json     # Sample prediksi XLM-R
    └── predictions_tfidf.json    # Sample prediksi baseline TF-IDF
```

## 🛠️ Persiapan Lingkungan (Setup)

1. **Install Python dan dependensi**:
   Buka terminal di dalam folder `chatbot_wisata_aceh` dan jalankan:
   ```bash
   pip install -r requirements.txt
   ```
   > **Catatan**: Jika Anda mendapati error `google.protobuf.runtime_version.VersionError`, silakan perbarui library protobuf dengan perintah: `pip install --upgrade protobuf`.

2. **Atur API Key Groq**:
   Sistem Llama3 bergantung pada Groq API untuk memproses ulang kalimat.
   - Buka file `.env` dan masukkan API Key Anda:
     ```env
     GROQ_API_KEY=gsk_xxx_api_key_anda
     ```

3. **Isi Data dan Model**:
   Pastikan Anda telah mengisi folder `data/`, `models/`, dan `results/` dengan file terkait yang diamanatkan dalam struktur direktori di atas. Jika model sedang belum siap, aplikasi tetap akan berjalan dengan menggunakan fallback ke TF-IDF baseline saja.

## 🚀 Cara Menjalankan

Jalankan perintah berikut untuk membuka web aplikasi antarmuka:
```bash
streamlit run app.py
```
Aplikasi secara default akan terbuka pada browser di `http://localhost:8501`.

## 🧑‍💻 Tim Pengembang (Kelompok 5)

Proyek ini dikembangkan sebagai Studi Komparasi Sistem Tanya Jawab untuk **Universitas Syiah Kuala (SINF6054 PBA)**.
