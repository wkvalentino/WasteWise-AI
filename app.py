import os
import json
import time
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageOps

# ==============================================================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="WasteWise AI | Smart Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Header Utama */
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 20px rgba(30, 60, 114, 0.18);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #dbeafe;
        font-size: 0.95rem;
    }
    .metric-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
        margin-top: 10px;
    }

    /* Kartu Hasil Klasifikasi */
    .result-card-organic {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left: 6px solid #10b981;
        padding: 1.4rem;
        border-radius: 12px;
        color: #064e3b;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.12);
    }
    .result-card-inorganic {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-left: 6px solid #2563eb;
        padding: 1.4rem;
        border-radius: 12px;
        color: #1e3a8a;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.12);
    }

    /* Gaya Navigasi Sidebar (Tanpa Button Radio) */
    [data-testid="stSidebar"] div.stButton > button {
        border-radius: 10px !important;
        padding: 0.55rem 0.9rem !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        transition: all 0.18s ease-in-out !important;
        margin-bottom: 4px !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(30, 60, 114, 0.25) !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
        background: #f8fafc !important;
        color: #334155 !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: none !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
        background: #eff6ff !important;
        border-color: #93c5fd !important;
        color: #1e40af !important;
    }

    /* Tombol Utama Prediksi Sampah (Area Utama) */
    section.main div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.28);
        transition: all 0.2s ease-in-out;
        width: 100%;
    }
    section.main div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.38);
    }

    /* Bingkai Kamera */
    [data-testid="stCameraInput"] {
        background: #f8fafc;
        border: 2px dashed #93c5fd;
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    [data-testid="stCameraInput"] video,
    [data-testid="stCameraInput"] img {
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
    }

    /* Tombol Kamera Default */
    [data-testid="stCameraInput"] button {
        background-color: #1e293b !important;
        color: #ffffff !important;
        border: 2px solid #cbd5e1 !important;
        border-radius: 999px !important;
        padding: 0.65rem 1.8rem !important;
        font-size: 1rem !important;
        font-weight: 700 !important;
        transition: all 0.2s ease-in-out !important;
        margin-top: 0.6rem !important;
    }

    /* Saat belum ada foto (Tombol Take Photo) -> Hover HIJAU */
    [data-testid="stCameraInput"]:has(video) button:hover {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        border-color: #059669 !important;
        color: #ffffff !important;
        box-shadow: 0 6px 16px rgba(16, 185, 129, 0.38) !important;
        transform: scale(1.03) !important;
    }

    /* Saat foto sudah diambil (Tombol Clear Photo) -> Hover MERAH */
    [data-testid="stCameraInput"]:not(:has(video)) button:hover {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
        border-color: #dc2626 !important;
        color: #ffffff !important;
        box-shadow: 0 6px 16px rgba(239, 68, 68, 0.38) !important;
        transform: scale(1.03) !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. MUAT MODEL & KONFIGURASI (UNIVERSAL PATCH KOMPATIBILITAS KERAS)
# ==============================================================================
MODEL_PATH = "proposed_hybrid_attention_final.keras"
CONFIG_PATH = "model_config.json"

for _init_name in dir(tf.keras.initializers):
    _init_cls = getattr(tf.keras.initializers, _init_name)
    if isinstance(_init_cls, type) and issubclass(_init_cls, tf.keras.initializers.Initializer):
        _orig_init = _init_cls.__init__
        def _make_patched_init(orig_fn):
            def _patched_init(self, *args, **kwargs):
                kwargs.pop("input_axes", None)
                kwargs.pop("output_axes", None)
                orig_fn(self, *args, **kwargs)
            return _patched_init
        _init_cls.__init__ = _make_patched_init(_orig_init)

try:
    tf.keras.mixed_precision.set_global_policy("float32")
except Exception:
    pass

@st.cache_resource
def load_model_and_config():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"File '{MODEL_PATH}' tidak ditemukan di folder proyek ({os.getcwd()}). "
            f"Pastikan file .keras sudah disalin ke folder yang sama dengan app.py."
        )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)
    config = {
        "model_name": "Proposed_Hybrid_Attention (EfficientNetV2-S + ConvNeXt-Small + SE)",
        "input_size": [224, 224],
        "optimal_threshold": 0.25,
        "use_tta": True,
        "test_accuracy": 97.02,
        "baseline_jiska_accuracy": 94.00
    }
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config.update(json.load(f))
    return model, config

try:
    model, cfg = load_model_and_config()
    model_ready = True
except Exception as e:
    model_ready = False
    load_error = str(e)

# ==============================================================================
# 3. SIDEBAR: NAVIGASI (TANPA RADIO BUTTON) & INFORMASI ARSITEKTUR MODEL
# ==============================================================================
NAV_PAGES = [
    "🔍 Klasifikasi",
    "📊 Perbandingan"
]

if "selected_page" not in st.session_state or st.session_state.selected_page not in NAV_PAGES:
    st.session_state.selected_page = NAV_PAGES[0]

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/recycle-sign.png", width=64)
    st.title("WasteWise AI")
    st.caption("Sistem Klasifikasi Sampah Cerdas Berbasis Hybrid Deep Learning")

    st.divider()
    st.subheader("🧭 Navigasi Halaman")

    for page_name in NAV_PAGES:
        is_active = (st.session_state.selected_page == page_name)
        if st.button(
            page_name,
            key=f"nav_btn_{page_name}",
            use_container_width=True,
            type="primary" if is_active else "secondary"
        ):
            st.session_state.selected_page = page_name
            st.rerun()

    st.divider()
    st.subheader("📊 Performa Model Uji")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Akurasi Uji", "97.02%", "+3.02%")
    col_s2.metric("JISKA 2024", "94.00%", "Baseline")

    st.markdown("""
    **Arsitektur Utama:**
- 🔹 **EfficientNetV2-S** (Tekstur Lokal)
- 🔹 **ConvNeXt-Small** (Konteks Global)
- 🔹 **SE Channel Attention**
- 🔹 **Input:** `224 × 224` RGB
    """)

    st.divider()
    st.caption("Muhamad Wika Valentino (2413030089)\nUniversitas Nusantara PGRI Kediri")

selected_page = st.session_state.selected_page

# ==============================================================================
# 4. HEADER UTAMA
# ==============================================================================
st.markdown("""
<div class="main-header">
    <h1>♻️ WasteWise AI — Klasifikasi Sampah Otomatis</h1>
    <p>Implementasi End-to-End Pipeline Berbasis Hybrid Deep Learning (EfficientNetV2-S + ConvNeXt-Small + SE Attention)</p>
    <div>
        <span class="metric-pill">🎯 Akurasi Uji: 97.02%</span>
        <span class="metric-pill">⚡ 3-View TTA Inference</span>
        <span class="metric-pill">🎚️ Kalibrasi Threshold: 0.25</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 5. FUNGSI INFERENSI 3-VIEW TTA
# ==============================================================================
def run_inference(image: Image.Image, model, threshold: float, enable_tta: bool):
    start_time = time.time()
    img_rgb = image.convert("RGB")
    img_resized = img_rgb.resize((224, 224))
    arr_orig = np.asarray(img_resized, dtype=np.float32) / 255.0

    if enable_tta:
        img_hflip = ImageOps.mirror(img_resized)
        img_vflip = ImageOps.flip(img_resized)

        arr_h = np.asarray(img_hflip, dtype=np.float32) / 255.0
        arr_v = np.asarray(img_vflip, dtype=np.float32) / 255.0

        batch = np.stack([arr_orig, arr_h, arr_v], axis=0)
        preds = model.predict(batch, verbose=0).flatten()

        prob_orig, prob_h, prob_v = float(preds[0]), float(preds[1]), float(preds[2])
        prob_final = float(np.mean(preds))
        tta_details = {
            "views": [img_resized, img_hflip, img_vflip],
            "probs": [prob_orig, prob_h, prob_v]
        }
    else:
        batch = np.expand_dims(arr_orig, axis=0)
        prob_final = float(model.predict(batch, verbose=0)[0][0])
        tta_details = {
            "views": [img_resized],
            "probs": [prob_final]
        }

    elapsed_ms = (time.time() - start_time) * 1000.0
    pred_idx = 1 if prob_final >= threshold else 0
    confidence = (prob_final * 100.0) if pred_idx == 1 else ((1.0 - prob_final) * 100.0)

    return pred_idx, prob_final, confidence, elapsed_ms, tta_details

# ==============================================================================
# HALAMAN 1: KLASIFIKASI & PENGATURAN INFERENSI MODEL
# ==============================================================================
if selected_page == "🔍 Klasifikasi":
    if not model_ready:
        st.error(
            f"⚠️ Gagal memuat model **`{MODEL_PATH}`**.\n\n"
            f"Detail error: `{load_error}`"
        )
        st.stop()

    with st.expander("⚙️ Pengaturan Kalibrasi Inferensi Model (Threshold & 3-View TTA)", expanded=True):
        cal_col1, cal_col2 = st.columns([2, 1], gap="large")
        default_thresh = float(cfg.get("optimal_threshold", 0.25))

        with cal_col1:
            custom_threshold = st.slider(
                "Decision Threshold (Kelas Anorganik)",
                min_value=0.10,
                max_value=0.70,
                value=default_thresh,
                step=0.01,
                help="Nilai optimal hasil kalibrasi adalah 0.25 untuk memaksimalkan Recall sampah Anorganik."
            )
        with cal_col2:
            st.write("")
            use_tta = st.toggle(
                "Aktifkan 3-View TTA",
                value=True,
                help="Menggabungkan rata-rata prediksi dari citra Asli, Horizontal Flip, dan Vertical Flip."
            )
            st.caption("Rekomendasi optimal: **Threshold `0.25`** + **3-View TTA Aktif**.")

    st.write("")
    input_method = st.radio(
        "Pilih Sumber Gambar Sampah:",
        ["📁 Unggah File Gambar", "📸 Ambil Foto Langsung (Kamera)"],
        horizontal=True
    )

    uploaded_img = None
    image_id = None

    if input_method == "📁 Unggah File Gambar":
        file_obj = st.file_uploader(
            "Seret atau pilih foto sampah (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"]
        )
        if file_obj is not None:
            uploaded_img = Image.open(file_obj)
            image_id = f"upload_{file_obj.name}_{file_obj.size}"
    else:
        st.caption("💡 Arahkan kamera ke objek sampah. Arahkan kursor ke tombol **Take Photo** (hijau saat hover) untuk memotret, atau **Clear photo** (merah saat hover) untuk mengulang.")
        cam_obj = st.camera_input("📸 Jendela Bidik Kamera Sampah")
        if cam_obj is not None:
            uploaded_img = Image.open(cam_obj)
            image_id = f"cam_{cam_obj.size}"

    if st.session_state.get("last_image_id") != image_id:
        st.session_state["last_image_id"] = image_id
        st.session_state["run_pred_clicked"] = False

    if uploaded_img is not None:
        st.divider()

        # 1. BAGIAN PRATINJAU CITRA MASUKAN
        st.subheader("🖼️ Pratinjau Citra Masukan")
        st.image(
            uploaded_img,
            caption=f"Resolusi Asli: {uploaded_img.size[0]} × {uploaded_img.size[1]} px",
            width=420
        )

        # Tombol Eksplisit untuk Memulai Prediksi
        if st.button("🚀 Mulai Prediksi Sampah", type="primary", use_container_width=True):
            st.session_state["run_pred_clicked"] = True

        # 2. BAGIAN HASIL ANALISIS MODEL
        if st.session_state.get("run_pred_clicked", False):
            st.divider()
            st.subheader("🧠 Hasil Analisis Model")

            with st.spinner("Mengekstrak fitur visual (EfficientNetV2-S + ConvNeXt-Small)..."):
                pred_idx, prob_r, conf, latency_ms, tta_info = run_inference(
                    uploaded_img, model, custom_threshold, use_tta
                )

            if pred_idx == 0:
                st.markdown(f"""
                <div class="result-card-organic">
                    <h2 style="margin:0;">☘️ SAMPAH ORGANIK (O)</h2>
                    <p style="margin:6px 0 0 0; font-size:1.05rem;">
                        Tingkat Keyakinan: <strong>{conf:.2f}%</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card-inorganic">
                    <h2 style="margin:0;">🔄 SAMPAH ANORGANIK / RECYCLABLE (R)</h2>
                    <p style="margin:6px 0 0 0; font-size:1.05rem;">
                        Tingkat Keyakinan: <strong>{conf:.2f}%</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.write("")
            st.progress(min(max(int(round(conf)), 0), 100), text=f"Skor Keyakinan Prediksi: {conf:.2f}%")

            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas R", f"{prob_r:.4f}")
            m2.metric("Threshold Aktif", f"{custom_threshold:.2f}")
            m3.metric("Waktu Inferensi", f"{latency_ms:.0f} ms")

            if pred_idx == 0:
                st.info(
                    "🌱 **Panduan Pengelolaan (Organik):**\n"
                    "- Pisahkan dari plastik/logam.\n"
                    "- Dapat diolah menjadi **pupuk kompos**, **eco-enzyme**, pakan maggot BSF, atau dimasukkan ke **lubang biopori**."
                )
            else:
                st.info(
                    "♻️ **Panduan Pengelolaan (Anorganik / Daur Ulang):**\n"
                    "- Kosongkan sisa isi dan bilas jika kotor.\n"
                    "- Keringkan lalu salurkan ke **Bank Sampah** atau tempat pengumpulan daur ulang (plastik, kaleng, kertas, kaca)."
                )

            with st.expander("🔬 Lihat Detail Prediksi Multi-View TTA (3 Sudut Pandang)", expanded=False):
                st.write("Model mengevaluasi citra dari tiga orientasi berbeda lalu merata-ratakan skor probabilitasnya:")
                tta_cols = st.columns(len(tta_info["views"]))
                view_names = ["1. Citra Asli (224×224)", "2. Horizontal Flip", "3. Vertical Flip"]
                for idx, v_img in enumerate(tta_info["views"]):
                    with tta_cols[idx]:
                        st.image(v_img, caption=view_names[idx], use_container_width=True)
                        v_prob = tta_info["probs"][idx]
                        v_label = "Anorganik (R)" if v_prob >= custom_threshold else "Organik (O)"
                        st.caption(f"Skor R: `{v_prob:.4f}` → **{v_label}**")
    else:
        st.info("👆 Silakan unggah gambar sampah atau gunakan kamera di atas untuk memulai pengujian klasifikasi.")

# ==============================================================================
# HALAMAN 2: PERBANDINGAN CONFUSION MATRIX & CLASSIFICATION REPORT
# ==============================================================================
elif selected_page == "📊 Perbandingan":
    st.subheader("📊 Perbandingan Confusion Matrix: Artikel Rujukan vs. Model Usulan")
    st.write(
        "Evaluasi pada **2.513 citra uji** (1.401 Organik `O` & 1.112 Anorganik `R`) membandingkan hasil "
        "**Augmented Model** dari artikel rujukan **Pambayun & Azhar (JISKA Vol. 9 No. 3, 2024)** "
        "dengan **Model Usulan (`Proposed Hybrid + SE + 3-View TTA`)**."
    )

    cm_artikel = np.array([[1356, 45],
                           [113, 999]])

    cm_model = np.array([[1368, 33],
                         [42, 1070]])

    def format_annot(cm):
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = cm / row_sums * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({pct[i, j]:.1f}%)"
        return annot

    labels = ["Organik (O)", "Anorganik (R)"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    sns.heatmap(
        cm_artikel, annot=format_annot(cm_artikel), fmt="", cmap="Oranges",
        xticklabels=labels, yticklabels=labels, ax=axes[0],
        annot_kws={"size": 13, "weight": "bold"}, cbar=True
    )
    axes[0].set_title(
        "1. Artikel Rujukan (JISKA 2024)\nInception-V3 (Augmented Model) | Akurasi: 94.00% (0.94)",
        fontweight="bold", fontsize=11, pad=12
    )
    axes[0].set_xlabel("Prediksi Model (Predicted label)", fontweight="bold")
    axes[0].set_ylabel("Label Sebenarnya (True label)", fontweight="bold")

    sns.heatmap(
        cm_model, annot=format_annot(cm_model), fmt="", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=axes[1],
        annot_kws={"size": 13, "weight": "bold"}, cbar=True
    )
    axes[1].set_title(
        "2. Model Usulan (Proposed Hybrid + SE)\nThreshold 0.25 + 3-View TTA | Akurasi Uji: 97.02%",
        fontweight="bold", fontsize=11, pad=12
    )
    axes[1].set_xlabel("Prediksi Model (Predicted label)", fontweight="bold")
    axes[1].set_ylabel("Label Sebenarnya (True label)", fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig)

    st.divider()

    # Ringkasan Eksekutif (Disesuaikan dengan Classification Report Artikel: Acc 0.94, Recall O 0.97, Recall R 0.90)
    st.markdown("""
    <style>
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px;
            margin-bottom: 1rem;
        }
        .kpi-box {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 14px 16px;
        }
        .kpi-title {
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
            margin-bottom: 4px;
        }
        .kpi-val {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.2;
        }
        .kpi-delta-good {
            display: inline-block;
            margin-top: 6px;
            background: #dcfce7;
            color: #166534;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 3px 9px;
            border-radius: 999px;
        }
    </style>

    <div class="kpi-grid">
        <div class="kpi-box">
            <div class="kpi-title">🎯 Akurasi Uji Keseluruhan</div>
            <div class="kpi-val">97.02%</div>
            <div class="kpi-delta-good">↑ +3.02% vs Artikel (94.00%)</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-title">☘️ Recall Organik (O)</div>
            <div class="kpi-val">97.64%</div>
            <div class="kpi-delta-good">↑ +0.64% vs Artikel (97.00%)</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-title">🔄 Recall Anorganik (R)</div>
            <div class="kpi-val">96.22%</div>
            <div class="kpi-delta-good">↑ +6.22% vs Artikel (90.00%)</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-title">📉 Error Anorganik (R → O)</div>
            <div class="kpi-val">42 citra (3.78%)</div>
            <div class="kpi-delta-good">↓ Berkurang 71 salah (dari 113)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Classification Report Informatif (Menggunakan Angka Resmi Classification Report Augmented Model)
    st.markdown("### 📋 Classification Report Informatif (Perbandingan Detail per Kelas)")
    st.caption(
        "Perbandingan langsung metrik Classification Report (Augmented Model) artikel rujukan JISKA 2024 terhadap Model Usulan pada 2.513 citra uji."
    )

    df_report = pd.DataFrame({
        "Kelas / Kategori": [
            "☘️ Organik (O)",
            "🔄 Anorganik (R)",
            "🎯 Accuracy",
            "⚖️ Macro Average",
            "📊 Weighted Average"
        ],
        "Support": [
            "1.401",
            "1.112",
            "2.513",
            "2.513",
            "2.513"
        ],
        "Precision (Artikel → Model)": [
            "0.92 (92.00%) → 0.9702 (97.02%) [+5.02%]",
            "0.96 (96.00%) → 0.9701 (97.01%) [+1.01%]",
            "—",
            "0.94 (94.00%) → 0.9702 (97.02%) [+3.02%]",
            "0.94 (94.00%) → 0.9702 (97.02%) [+3.02%]"
        ],
        "Recall (Artikel → Model)": [
            "0.97 (97.00%) → 0.9764 (97.64%) [+0.64%]",
            "0.90 (90.00%) → 0.9622 (96.22%) [+6.22%]",
            "—",
            "0.93 (93.00%) → 0.9693 (96.93%) [+3.93%]",
            "0.94 (94.00%) → 0.9702 (97.02%) [+3.02%]"
        ],
        "F1-Score (Artikel → Model)": [
            "0.94 (94.00%) → 0.9733 (97.33%) [+3.33%]",
            "0.93 (93.00%) → 0.9661 (96.61%) [+3.61%]",
            "0.94 (94.00%) → 0.9702 (97.02%) [+3.02%]",
            "0.94 (94.00%) → 0.9697 (96.97%) [+2.97%]",
            "0.94 (94.00%) → 0.9701 (97.01%) [+3.01%]"
        ],
        "Interpretasi Praktis Model Usulan": [
            "Presisi organik melonjak +5.02% dan tetap minim salah tebak",
            "Sensitivitas deteksi sampah daur ulang meningkat tajam (+6.22%)",
            "Akurasi keseluruhan naik +3.02% melampaui baseline 0.94",
            "Keseimbangan performa antar-kelas meningkat +2.97%",
            "97 dari 100 sampah terpilah otomatis dengan benar"
        ]
    })

    st.dataframe(df_report, use_container_width=True, hide_index=True)

    col_g1, col_g2 = st.columns(2, gap="large")

    def plot_grouped_bar(title, artikel_vals, model_vals, color_model):
        metrik = ["Precision", "Recall", "F1-Score"]
        x = np.arange(len(metrik))
        width = 0.35

        fig_bar, ax_bar = plt.subplots(figsize=(6.2, 4.3))
        rects1 = ax_bar.bar(
            x - width / 2, artikel_vals, width,
            label="Artikel JISKA 2024 (Augmented)", color="#f97316", edgecolor="none"
        )
        rects2 = ax_bar.bar(
            x + width / 2, model_vals, width,
            label="Model Usulan (Hybrid)", color=color_model, edgecolor="none"
        )

        ax_bar.set_title(title, fontweight="bold", fontsize=11.5, pad=12)
        ax_bar.set_ylabel("Skor (%)", fontweight="bold")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(metrik, fontweight="bold")
        ax_bar.set_ylim(0, 112)
        ax_bar.set_yticks([0, 20, 40, 60, 80, 100])
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

        for rect in rects1:
            h = rect.get_height()
            ax_bar.annotate(
                f"{h:.2f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c2410c"
            )
        for rect in rects2:
            h = rect.get_height()
            ax_bar.annotate(
                f"{h:.2f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=color_model
            )

        plt.tight_layout()
        return fig_bar

    with col_g1:
        fig_org = plot_grouped_bar(
            title="Perbandingan Metrik Kelas Organik (O)",
            artikel_vals=[92.00, 97.00, 94.00],
            model_vals=[97.02, 97.64, 97.33],
            color_model="#10b981"
        )
        st.pyplot(fig_org)

    with col_g2:
        fig_anorg = plot_grouped_bar(
            title="Perbandingan Metrik Kelas Anorganik (R)",
            artikel_vals=[96.00, 90.00, 93.00],
            model_vals=[97.01, 96.22, 96.61],
            color_model="#2563eb"
        )
        st.pyplot(fig_anorg)

    st.divider()
    st.markdown("### 🔬 Analisis Peningkatan Utama")
    st.markdown("""
1. **Lonjakan Recall Sampah Anorganik (+6,22%):** Pada *Classification Report (Augmented Model)* artikel rujukan JISKA (2024), *Recall* sampah Anorganik (`R`) berada di angka **0.90 (90,00%)** dan *Precision* Organik (`O`) di **0.92 (92,00%)**. Model usulan berhasil mendongkrak *Recall* Anorganik menjadi **96,22%** (menyelamatkan **+71 citra** daur ulang dari salah klasifikasi) sekaligus menaikkan *Precision* Organik menjadi **97,02%**.
2. **Peningkatan Akurasi & F1-Score di Seluruh Kategori:** Akurasi keseluruhan naik dari **0.94 (94,00%)** menjadi **97,02% (+3,02%)**, dengan F1-Score Organik meningkat dari **0.94** ke **0.9733** dan F1-Score Anorganik dari **0.93** ke **0.9661**.
3. **Penggabungan Tekstur Lokal & Konteks Global:** Kombinasi **EfficientNetV2-S** dan **ConvNeXt-Small** dengan **SE Channel Attention** jauh lebih tangguh mengenali material reflektif maupun transparan dibanding arsitektur tunggal *Inception-V3*.
4. **Inferensi Multi-View TTA & Kalibrasi Threshold (`0.25`):** Evaluasi 3 sudut pandang yang dipadukan dengan kalibrasi ambang batas menekan total kesalahan klasifikasi pada 2.513 data uji menjadi hanya **75 citra salah** (akurasi **97,02%**).
    """)