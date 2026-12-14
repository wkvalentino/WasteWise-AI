# ♻️ WasteWise AI: End-to-End Waste Classification Pipeline

Implementasi sistem klasifikasi citra sampah otomatis (**Organik** vs. **Anorganik / Recyclable**) berbasis metodologi **CRISP-DM**, **Automated End-to-End Pipeline**, dan arsitektur **Hybrid Deep Learning (EfficientNetV2-S + ConvNeXt-Small + Squeeze-and-Excitation Channel Attention)** yang di-deploy menggunakan **Streamlit**.

---

## 🎯 Latar Belakang & Kontribusi Utama

1. **Automated End-to-End Pipeline:** Mengintegrasikan tahap pembersihan data kotor (*dHash duplicate removal* & filter rasio aspek ekstrem), pembobotan kelas otomatis (*dynamic class weighting*), *resizing* (`224 × 224` px), normalisasi `[0, 1]`, augmentasi *on-the-fly* di memori GPU, hingga inferensi dalam satu aliran kerja terpadu.
2. **Arsitektur Hybrid + SE Channel Attention:** Menggabungkan **EfficientNetV2-S** (ekstraksi detail tekstur mikro permukaan sampah) dan **ConvNeXt-Small** (representasi konteks bentuk spasial global) yang disaring melalui mekanisme **Squeeze-and-Excitation (SE) Channel Attention**.
3. **Kalibrasi Threshold & Multi-View TTA:** Menerapkan **Label Smoothing (`0.05`)**, kalibrasi *decision threshold* optimal (`0.25`), serta **3-View Test-Time Augmentation (TTA)** (rata-rata probabilitas citra *Asli*, *Horizontal Flip*, dan *Vertical Flip*) untuk menekan kesalahan klasifikasi pada kelas sampah anorganik.

---

## 📊 Performa Model & Perbandingan Eksperimen

Evaluasi dilakukan secara terkontrol (*apple-to-apple*) pada **2.513 citra uji utuh (*Test Set*)** dari dataset publik Kaggle **Waste Classification Data** (`techsash/waste-classification-data`) yang terdiri dari **1.401 citra Organik (`O`)** dan **1.112 citra Anorganik (`R`)**:

| Model / Sumber | Akurasi Uji | Peningkatan | Keterangan |
| :--- | :---: | :---: | :--- |
| **1. Artikel Rujukan** (Pambayun & Azhar, JISKA 2024) | 94,00% | — | Arsitektur tunggal Inception-V3 + Augmentasi konvensional |
| **2. Model 1: Baseline Inception-V3** (Pipeline Eksperimen, Th=`0.25`) | 93,59% | -0,41% vs. JISKA | Arsitektur tunggal Inception-V3 pada pipeline terkontrol |
| **3. Model 2: Proposed Hybrid + SE + 3-View TTA** (Th=`0.25`) | **97,02%** | **+3,02%** vs. JISKA<br>**+3,43%** vs. Baseline | EfficientNetV2-S + ConvNeXt-Small + SE Channel Attention |

### Ringkasan Metrik Evaluasi (*Test Set* — 2.513 Citra, Threshold `0.25`)
* **Organik (`O` — 1.401 citra):** Precision `0.9736` (`97,36%`) | Recall `0.9729` (`97,29%`) | F1-Score `0.9732` *(1.363 benar, 38 salah)*
* **Anorganik (`R` — 1.112 citra):** Precision `0.9659` (`96,59%`) | Recall `0.9667` (`96,67%`) | F1-Score `0.9663` *(1.075 benar, 37 salah — berkurang 82 kesalahan dibanding Baseline)*
* **Macro Average:** Precision `0.9697` | Recall `0.9698` | F1-Score `0.9698`
* **Weighted Average:** Precision `0.9702` | Recall `0.9702` | F1-Score `0.9702`
* **Overall Test Accuracy:** **97,02%** *(2.438 prediksi benar dari 2.513 citra uji)*

---

## 🏗️ Struktur Direktori Proyek

```text
wastewise-hybrid-attention-classifier/
├── app.py                                    # Aplikasi web & inferensi Streamlit (3-View TTA + Analisis Perbandingan)
├── requirements.txt                          # Daftar dependensi pustaka Python
├── model_config.json                         # Konfigurasi input (224x224) & optimal threshold (0.25)
├── proposed_hybrid_attention_final.keras     # Bobot model terlatih Hybrid Attention
└── README.md                                 # Dokumentasi proyek

