# ♻️ WasteWise AI: End-to-End Waste Classification Pipeline

Implementasi sistem klasifikasi citra sampah otomatis (**Organik** vs. **Anorganik / Recyclable**) berbasis metodologi **CRISP-DM**, **Automated End-to-End Pipeline**, dan arsitektur **Hybrid Deep Learning (EfficientNetV2-S + ConvNeXt-Small + Squeeze-and-Excitation Channel Attention)** yang di-deploy menggunakan **Streamlit**.

## 📊 Performa Model & Perbandingan Baseline

Model dievaluasi pada 2.513 citra uji (*Test Set*) dari dataset publik Kaggle **Waste Classification Data** (`techsash/waste-classification-data`):

| Model / Pendekatan | Akurasi Uji | Peningkatan | Keterangan |
| :--- | :---: | :---: | :--- |
| **Baseline Artikel Rujukan** (Inception-V3 + Augmentasi, JISKA 2024) | 94,00% | — | Model konvolusi tunggal[cite: 2] |
| **Proposed Hybrid + SE Attention + 3-View TTA** (Threshold `0.25`) | **97,02%** | **+3,02%** | EfficientNetV2-S + ConvNeXt-Small + SE Block |

### Ringkasan Metrik Evaluasi (*Test Set* — 2.513 Citra)
* **Organik (`O`):** Precision `0.9702` | Recall `0.9764` | F1-Score `0.9733`
* **Anorganik (`R`):** Precision `0.9701` | Recall `0.9622` | F1-Score `0.9661`
* **Overall Accuracy:** **97,02%**

## 🏗️ Struktur Direktori Proyek

```text
wastewise-hybrid-attention-classifier/
├── app.py                                    # Antarmuka web & inferensi Streamlit (3-View TTA)
├── requirements.txt                          # Daftar dependensi pustaka Python
├── model_config.json                         # Konfigurasi input (224x224) & optimal threshold (0.25)
└── proposed_hybrid_attention_final.keras     # Bobot model terlatih Hybrid Attention