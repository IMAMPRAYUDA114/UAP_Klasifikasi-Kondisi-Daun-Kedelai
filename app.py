import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import keras
import matplotlib

from PIL import Image, ImageOps


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CONTOH = ROOT / "contoh"

st.set_page_config(
    page_title="Soybean AI | Klasifikasi Daun Kedelai",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

FILES = {
    "CNN": "cnn.keras",
    "MobileNetV2": "mobilenetv2.keras"
}

LAST_CONV = {
    "CNN": "last_conv",
    "MobileNetV2": "out_relu"
}

DATASET_URL = (
    "https://www.kaggle.com/datasets/"
    "maeloisamignoni/soybeanleafdataset"
)

JENIS = ["jpg", "jpeg", "png", "bmp", "webp"]

if not (MODELS / "classes.json").exists():
    st.error("File models/classes.json tidak ditemukan.")
    st.stop()

CLASSES = json.loads(
    (MODELS / "classes.json").read_text(encoding="utf-8")
)

if isinstance(CLASSES, dict):
    CLASSES = list(CLASSES.values())


# ============================================================
# 2. DESAIN WEBSITE - CSS DALAM APP.PY
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --forest: #203e2b;
    --green: #365c3c;
    --light-green: #e8eddf;
    --cream: #f5f2e8;
    --gold: #c5a45b;
    --text: #263d2e;
    --muted: #777b6d;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f2e8;
    color: var(--text);
}

/* Menghilangkan elemen bawaan Streamlit */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: rgba(245,242,232,0.94);
}

/* Area utama */

[data-testid="stMainBlockContainer"] {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Navbar */

.nav-brand {
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    letter-spacing: 2px;
    font-weight: 600;
    color: var(--forest);
    padding: 5px 0;
}

.nav-caption {
    font-size: 9px;
    letter-spacing: 3px;
    color: #9a8350;
    font-weight: 700;
}

/* Radio navigasi */

div[role="radiogroup"] {
    gap: 5px;
}

div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 30px;
    padding: 7px 13px;
    transition: all .2s ease;
}

div[role="radiogroup"] label:hover {
    background: #e8eddf;
    border-color: #c9d3bc;
}

div[role="radiogroup"] label p {
    font-size: 13px;
    font-weight: 600;
    color: #334a36;
}

div[role="radiogroup"] label[data-checked="true"] {
    background: #294a32;
}

div[role="radiogroup"] label[data-checked="true"] p {
    color: white !important;
}

/* Hero */

.hero {
    width: 100%;
    min-height: 620px;
    border-radius: 5px;
    position: relative;
    display: flex;
    align-items: center;
    padding: 65px;
    background-size: cover;
    background-position: center;
    overflow: hidden;
    box-shadow: 0 18px 50px rgba(35,50,30,.12);
}

.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(
        90deg,
        rgba(18,39,24,.88) 0%,
        rgba(18,39,24,.65) 48%,
        rgba(18,39,24,.12) 100%
    );
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 760px;
}

.hero-tag {
    color: #e5ca82;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 4px;
    margin-bottom: 28px;
}

.hero h1 {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: clamp(43px, 6vw, 76px) !important;
    line-height: 1.13 !important;
    font-weight: 500 !important;
    color: #fff !important;
    margin: 0 0 25px 0;
}

.hero p {
    font-size: 17px;
    line-height: 1.9;
    color: #f5f2e8;
    max-width: 620px;
}

/* Judul section */

.eyebrow {
    color: #a58b4d;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 12px;
}

.section-title {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 38px;
    line-height: 1.25;
    color: var(--forest);
    font-weight: 600;
    margin: 0 0 13px;
}

.section-desc {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.8;
    max-width: 780px;
}

.gold-line {
    width: 65px;
    height: 3px;
    background: var(--gold);
    margin-top: 22px;
    margin-bottom: 30px;
}

/* Kartu informasi */

.info-card {
    background: #fffdf7;
    border: 1px solid #e5e0d1;
    border-radius: 5px;
    padding: 25px;
    height: 100%;
    transition: .25s;
}

.info-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(36,55,32,.09);
}

.info-card h3 {
    font-family: 'Playfair Display', serif;
    color: var(--forest);
    font-size: 23px;
}

.info-card p {
    color: #777b6d;
    line-height: 1.8;
    font-size: 14px;
}

/* Tombol */

.stButton > button,
.stDownloadButton > button,
.stLinkButton > a {
    background: var(--forest);
    color: white !important;
    border: 1px solid var(--forest);
    border-radius: 30px;
    padding: 12px 25px;
    font-weight: 600;
    transition: .2s;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #3d6544;
    border-color: #3d6544;
    transform: translateY(-2px);
}

/* Upload foto */

[data-testid="stFileUploader"] {
    background: #fffdf7;
    border: 1px dashed #a6ad91;
    border-radius: 8px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Input */

.stSelectbox > div > div,
.stSlider {
    border-radius: 8px;
}

[data-testid="stExpander"] {
    border: 1px solid #dedbcf;
    border-radius: 8px;
    background: #fffdf7;
}

/* Metrics */

[data-testid="stMetric"] {
    background: #fffdf7;
    border: 1px solid #e7e2d5;
    padding: 20px;
    border-radius: 8px;
}

/* Tabs */

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    color: var(--forest);
}

.stTabs [aria-selected="true"] {
    border-bottom-color: var(--gold) !important;
}

/* Footer */

.footer {
    margin-top: 90px;
    border-top: 1px solid #ddd7c6;
    padding: 30px 0;
    text-align: center;
    color: #777b6d;
    font-size: 12px;
    line-height: 2;
}

.footer strong {
    color: var(--forest);
}

/* Responsif */

@media(max-width: 768px) {
    .hero {
        min-height: 520px;
        padding: 30px;
    }

    .hero h1 {
        font-size: 43px !important;
    }

    .hero p {
        font-size: 14px;
    }

    .section-title {
        font-size: 30px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. FUNGSI MODEL MACHINE LEARNING
# ============================================================

@st.cache_resource
def load_model(nama):
    path = MODELS / FILES[nama]

    if not path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {path}")

    return keras.models.load_model(
        path,
        compile=False
    )


def buka_gambar(sumber):
    return ImageOps.exif_transpose(
        Image.open(sumber)
    ).convert("RGB").resize((224, 224))


def prediksi(img):
    x = np.asarray(img, dtype="float32")[None]

    hasil = {}

    for nama in FILES:
        model = load_model(nama)
        hasil[nama] = model.predict(
            x,
            verbose=0
        )[0]

    return x, hasil


def simpulkan(probs):
    pilihan = {
        nama: CLASSES[int(p.argmax())]
        for nama, p in probs.items()
    }

    rata = np.mean(
        list(probs.values()),
        axis=0
    )

    sepakat = (
        pilihan["CNN"] == pilihan["MobileNetV2"]
    )

    return pilihan, rata, sepakat


def grad_cam(model, layer, x, idx):
    grad_model = keras.Model(
        model.inputs[0],
        [
            model.get_layer(layer).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        conv, pred = grad_model(
            x,
            training=False
        )

        if isinstance(pred, list):
            pred = pred[0]

        score = pred[:, idx]

    grads = tape.gradient(score, conv)

    if grads is None:
        raise ValueError("Grad-CAM tidak dapat menghitung gradien.")

    weights = tf.reduce_mean(
        grads,
        axis=(1, 2)
    )

    cam = tf.nn.relu(
        tf.reduce_sum(
            conv[0] * weights[0],
            axis=-1
        )
    ).numpy()

    return cam / (cam.max() + 1e-8)


def overlay(img, cam, alpha):
    heat = Image.fromarray(
        np.uint8(cam * 255)
    ).resize(img.size, Image.Resampling.BILINEAR)

    color = matplotlib.colormaps["jet"](
        np.array(heat) / 255.0
    )[..., :3]

    heatmap = Image.fromarray(
        np.uint8(color * 255)
    )

    return Image.blend(
        img,
        heatmap,
        alpha
    )


# ============================================================
# 4. KOMPONEN TAMPILAN
# ============================================================

def section_title(kicker, title, description):
    st.markdown(
        f"""
        <div class="eyebrow">{kicker}</div>
        <div class="section-title">{title}</div>
        <div class="section-desc">{description}</div>
        <div class="gold-line"></div>
        """,
        unsafe_allow_html=True
    )


def hero():
    gambar = ASSETS / "sawah.jpg"

    if gambar.exists():
        encoded = base64.b64encode(
            gambar.read_bytes()
        ).decode()

        background = (
            "background-image:"
            f"url('data:image/jpeg;base64,{encoded}')"
        )
    else:
        background = "background-color:#203e2b"

    html = f"""
    <div class="hero" style="{background}">
        <div class="hero-content">
            <div class="hero-tag">
                SOYBEAN AI — SMART AGRICULTURE
            </div>
            <h1>
                Kenali Kondisi Daun Kedelai
                dengan Teknologi AI
            </h1>
            <p>
                Sistem klasifikasi citra daun kedelai
                menggunakan Convolutional Neural Network
                dan MobileNetV2 untuk mengenali kondisi
                daun secara lebih mudah dan informatif.
            </p>
        </div>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)


def footer():
    st.markdown("""
    <div class="footer">
        <strong>SOYBEAN AI</strong><br>
        Klasifikasi Kondisi Daun Kedelai Menggunakan CNN
        dan MobileNetV2 Berbasis Pengolahan Citra.<br>
        Ujian Akhir Praktikum Machine Learning<br>
        Hasil prediksi merupakan estimasi model,
        bukan diagnosis pertanian yang pasti.
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 5. HALAMAN BERANDA
# ============================================================

def buka_klasifikasi():
    """Callback tombol beranda untuk membuka halaman klasifikasi."""
    st.session_state["menu_navigasi"] = "Klasifikasi"


def halaman_beranda():
    hero()

    section_title(
        "SOYBEAN AI — IMAGE ANALYSIS",
        "Teknologi untuk pertanian yang lebih cerdas",
        "Mengenali kondisi daun kedelai melalui teknologi "
        "deep learning dan pengolahan citra digital."
    )

    col1, col2, col3 = st.columns(3)

    kartu = [
        (
            "01",
            "Convolutional Neural Network",
            "Model CNN digunakan untuk mempelajari "
            "karakteristik visual dan pola kerusakan daun."
        ),
        (
            "02",
            "MobileNetV2",
            "Arsitektur deep learning yang efisien "
            "untuk proses klasifikasi citra."
        ),
        (
            "03",
            "Grad-CAM",
            "Visualisasi area gambar yang berpengaruh "
            "terhadap keputusan model."
        )
    ]

    for col, (nomor, nama, deskripsi) in zip(
        [col1, col2, col3],
        kartu
    ):
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="eyebrow">{nomor} — TECHNOLOGY</div>
                    <h3>{nama}</h3>
                    <p>{deskripsi}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    section_title(
        "CLASSIFICATION SYSTEM",
        "Kenali kondisi daun kedelai",
        "Sistem ini dirancang untuk mengenali tiga kategori "
        "kondisi daun berdasarkan dataset penelitian."
    )

    kondisi = [
        (
            "Healthy",
            "Daun kedelai dalam kondisi sehat "
            "tanpa kerusakan yang terlihat."
        ),
        (
            "Caterpillar",
            "Daun mengalami kerusakan akibat "
            "aktivitas makan ulat."
        ),
        (
            "Diabrotica speciosa",
            "Daun menunjukkan kerusakan akibat "
            "serangan kumbang pemakan daun."
        )
    ]

    cols = st.columns(3)

    for col, (nama, deskripsi) in zip(cols, kondisi):
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{nama}</h3>
                    <p>{deskripsi}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.button(
        "Mulai Klasifikasi Daun  →",
        type="primary",
        on_click=buka_klasifikasi
    )


# ============================================================
# 6. HALAMAN KLASIFIKASI
# ============================================================

def halaman_klasifikasi():
    section_title(
        "AI IMAGE CLASSIFICATION",
        "Analisis kondisi daun kedelai",
        "Unggah foto atau gunakan kamera untuk mengetahui "
        "kategori kondisi daun berdasarkan dua model deep learning."
    )

    sumber = st.radio(
        "Pilih sumber gambar",
        ["Unggah Foto", "Kamera", "Foto Contoh"],
        horizontal=True,
        label_visibility="collapsed"
    )

    file = None

    if sumber == "Unggah Foto":
        file = st.file_uploader(
            "Pilih foto daun kedelai",
            type=JENIS
        )

    elif sumber == "Kamera":
        file = st.camera_input(
            "Ambil foto daun kedelai"
        )

    else:
        contoh = sorted(
            [
                p for p in CONTOH.iterdir()
                if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ]
        ) if CONTOH.exists() else []

        if contoh:
            pilihan = st.selectbox(
                "Pilih foto contoh",
                contoh,
                format_func=lambda p: p.name
            )
            file = pilihan
        else:
            st.warning("Folder contoh belum memiliki gambar.")

    with st.expander("Pengaturan analisis"):
        alpha = st.slider(
            "Transparansi Grad-CAM",
            0.0, 1.0, 0.4
        )

        batas = st.slider(
            "Batas keyakinan (%)",
            0, 100, 60
        )

    if file is None:
        st.info(
            "Silakan pilih foto daun kedelai untuk memulai analisis."
        )
        return

    try:
        img = buka_gambar(file)
    except Exception as e:
        st.error(f"Gambar tidak dapat dibaca: {e}")
        return

    st.markdown("### Pratinjau gambar")
    st.image(img, width=350)

    if st.button(
        "Analisis Kondisi Daun",
        type="primary",
        use_container_width=True
    ):
        with st.spinner("Model sedang menganalisis gambar..."):
            try:
                x, probs = prediksi(img)

                st.session_state["hasil_analisis"] = {
                    "x": x,
                    "probs": probs,
                    "img": img,
                    "nama": (
                        file.stem
                        if isinstance(file, Path)
                        else getattr(file, "name", "kamera.jpg")
                    )
                }

                st.session_state["riwayat"].append(
                    {
                        "Foto": st.session_state["hasil_analisis"]["nama"],
                        "CNN": simpulkan(probs)[0]["CNN"],
                        "MobileNetV2": simpulkan(probs)[0]["MobileNetV2"],
                        "Kesimpulan": CLASSES[
                            int(np.mean(list(probs.values()), axis=0).argmax())
                        ]
                    }
                )

            except Exception as e:
                st.error(f"Terjadi kesalahan saat prediksi: {e}")
                return

    hasil = st.session_state.get("hasil_analisis")

    if not hasil:
        return

    x = hasil["x"]
    probs = hasil["probs"]
    img = hasil["img"]

    pilihan, rata, sepakat = simpulkan(probs)

    akhir = CLASSES[int(rata.argmax())]
    keyakinan = float(rata.max())

    st.markdown("---")

    section_title(
        "PREDICTION RESULT",
        "Hasil klasifikasi",
        "Berikut hasil prediksi dari CNN dan MobileNetV2."
    )

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Prediksi CNN",
            pilihan["CNN"]
        )

    with c2:
        st.metric(
            "Prediksi MobileNetV2",
            pilihan["MobileNetV2"]
        )

    st.markdown("### Kesimpulan sistem")

    if sepakat and keyakinan * 100 >= batas:
        st.success(
            f"Kedua model sepakat mengklasifikasikan daun sebagai "
            f"**{akhir}** dengan rata-rata keyakinan {keyakinan:.1%}."
        )
    elif sepakat:
        st.warning(
            f"Kedua model sepakat pada **{akhir}**, "
            f"tetapi keyakinan masih rendah ({keyakinan:.1%})."
        )
    else:
        st.warning(
            f"Kedua model memberikan hasil berbeda. "
            f"Prediksi gabungan sementara: **{akhir}** "
            f"({keyakinan:.1%})."
        )

    st.markdown("### Tingkat keyakinan setiap kelas")

    cols = st.columns(2)

    for col, (nama, p) in zip(cols, probs.items()):
        with col:
            st.markdown(f"**{nama}**")

            for kelas, nilai in zip(CLASSES, p):
                st.progress(
                    float(nilai),
                    text=f"{kelas}: {nilai:.1%}"
                )

    st.markdown("---")

    section_title(
        "MODEL INTERPRETATION",
        "Visualisasi Grad-CAM",
        "Area berwarna menunjukkan bagian gambar yang "
        "mempengaruhi keputusan klasifikasi model."
    )

    cols = st.columns(2)

    for col, (nama, p) in zip(cols, probs.items()):
        with col:
            try:
                model = load_model(nama)

                cam = grad_cam(
                    model,
                    LAST_CONV[nama],
                    x,
                    int(p.argmax())
                )

                col.image(
                    overlay(img, cam, alpha),
                    caption=f"Grad-CAM — {nama}",
                    use_container_width=True
                )

            except Exception as e:
                st.warning(
                    f"Grad-CAM {nama} tidak berhasil: {e}"
                )

    laporan = pd.DataFrame({
        "Kelas": CLASSES,
        "CNN": probs["CNN"],
        "MobileNetV2": probs["MobileNetV2"],
        "Rata-rata": rata
    })

    st.download_button(
        "Unduh hasil klasifikasi CSV",
        laporan.to_csv(index=False).encode("utf-8"),
        "hasil_klasifikasi.csv",
        "text/csv"
    )


# ============================================================
# 7. HALAMAN BANYAK FOTO
# ============================================================

def halaman_banyak():
    section_title(
        "BATCH IMAGE ANALYSIS",
        "Klasifikasi banyak foto",
        "Periksa beberapa foto daun kedelai sekaligus "
        "dan dapatkan rekap hasil klasifikasi."
    )

    files = st.file_uploader(
        "Unggah beberapa foto daun kedelai",
        type=JENIS,
        accept_multiple_files=True
    )

    if len(files) > 20:
        st.warning("Maksimal 20 foto. Hanya 20 foto pertama diproses.")

    if files and st.button(
        "Mulai Analisis Semua Foto",
        type="primary"
    ):
        baris = []
        daftar = files[:20]

        progress = st.progress(0.0)

        for i, f in enumerate(daftar):
            try:
                img = buka_gambar(f)

                _, probs = prediksi(img)

                pilihan, rata, sepakat = simpulkan(probs)

                baris.append({
                    "Foto": f.name,
                    "CNN": pilihan["CNN"],
                    "MobileNetV2": pilihan["MobileNetV2"],
                    "Sepakat": "Ya" if sepakat else "Tidak",
                    "Kesimpulan": CLASSES[int(rata.argmax())],
                    "Keyakinan": f"{rata.max():.1%}"
                })

            except Exception as e:
                st.warning(f"Gagal memproses {f.name}: {e}")

            progress.progress((i + 1) / len(daftar))

        if baris:
            tabel = pd.DataFrame(baris)

            st.success("Analisis selesai.")

            st.dataframe(
                tabel,
                hide_index=True,
                use_container_width=True
            )

            st.markdown("### Distribusi hasil klasifikasi")

            st.bar_chart(
                tabel["Kesimpulan"].value_counts()
            )

            st.download_button(
                "Unduh rekap CSV",
                tabel.to_csv(index=False).encode("utf-8"),
                "rekap_klasifikasi.csv",
                "text/csv"
            )


# ============================================================
# 8. HALAMAN KONDISI DAUN
# ============================================================

def halaman_kondisi():
    section_title(
        "LEAF CONDITION INFORMATION",
        "Mengenal kondisi daun kedelai",
        "Informasi mengenai tiga kategori yang digunakan "
        "dalam proses klasifikasi."
    )

    kartu = [
        (
            "Healthy",
            "Daun sehat",
            "Daun terlihat utuh dan tidak menunjukkan "
            "kerusakan akibat serangan hama."
        ),
        (
            "Caterpillar",
            "Kerusakan akibat ulat",
            "Aktivitas makan ulat dapat menyebabkan "
            "lubang dan hilangnya sebagian jaringan daun."
        ),
        (
            "Diabrotica speciosa",
            "Kerusakan akibat kumbang",
            "Kumbang pemakan daun dapat menyebabkan "
            "lubang pada permukaan daun kedelai."
        )
    ]

    cols = st.columns(3)

    for col, (nama, judul, deskripsi) in zip(cols, kartu):
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="eyebrow">LEAF CONDITION</div>
                    <h3>{judul}</h3>
                    <p><b>{nama}</b></p>
                    <p>{deskripsi}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    st.info(
        "Hasil klasifikasi merupakan prediksi berdasarkan "
        "pola citra pada dataset, bukan diagnosis pasti "
        "terhadap kondisi tanaman di lapangan."
    )


# ============================================================
# 9. HALAMAN EVALUASI MODEL
# ============================================================

def halaman_evaluasi():
    section_title(
        "MODEL PERFORMANCE",
        "Evaluasi dan perbandingan model",
        "Lihat hasil evaluasi performa CNN, MobileNetV2, "
        "dan model gabungan berdasarkan hasil eksperimen."
    )

    file_perbandingan = RESULTS / "perbandingan.csv"

    if not file_perbandingan.exists():
        st.error("File perbandingan.csv tidak ditemukan.")
        return

    hasil = pd.read_csv(file_perbandingan)

    st.markdown("### Tabel perbandingan performa")

    st.dataframe(
        hasil,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### Grafik perbandingan")

    st.bar_chart(
        hasil.set_index("Model")
    )

    st.markdown("---")

    tabs = st.tabs([
        "CNN",
        "MobileNetV2",
        "Ensemble"
    ])

    for tab, nama in zip(
        tabs,
        ["CNN", "MobileNetV2", "Ensemble"]
    ):
        with tab:
            if nama != "Ensemble":
                kurva = RESULTS / f"kurva_{nama}.png"

                if kurva.exists():
                    st.markdown("#### Kurva pelatihan")
                    st.image(
                        str(kurva),
                        use_container_width=True
                    )

            col1, col2 = st.columns(2)

            cm = RESULTS / f"cm_{nama}.png"

            if cm.exists():
                col1.markdown("#### Confusion Matrix")
                col1.image(
                    str(cm),
                    use_container_width=True
                )

            report = RESULTS / f"report_{nama}.csv"

            if report.exists():
                col2.markdown("#### Classification Report")
                col2.dataframe(
                    pd.read_csv(report),
                    hide_index=True,
                    use_container_width=True
                )


# ============================================================
# 10. HALAMAN DATASET
# ============================================================

def halaman_dataset():
    section_title(
        "DATASET INFORMATION",
        "Dataset daun kedelai",
        "Informasi distribusi data yang digunakan "
        "dalam proses pelatihan dan pengujian model."
    )

    distribusi = RESULTS / "distribusi.csv"
    gambar = RESULTS / "distribusi.png"

    if distribusi.exists():
        data = pd.read_csv(distribusi)

        st.markdown("### Distribusi dataset")

        st.dataframe(
            data,
            hide_index=True,
            use_container_width=True
        )

    if gambar.exists():
        st.image(
            str(gambar),
            caption="Distribusi dataset daun kedelai",
            use_container_width=True
        )

    st.markdown("### Sumber dataset")

    st.link_button(
        "Buka Dataset di Kaggle ↗",
        DATASET_URL
    )


# ============================================================
# 11. HALAMAN RIWAYAT
# ============================================================

def halaman_riwayat():
    section_title(
        "CLASSIFICATION HISTORY",
        "Riwayat klasifikasi",
        "Daftar hasil prediksi yang telah dilakukan "
        "selama sesi aplikasi berjalan."
    )

    data = st.session_state.get("riwayat", [])

    if not data:
        st.info("Belum ada foto yang dianalisis.")
        return

    tabel = pd.DataFrame(data)

    st.dataframe(
        tabel,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Unduh riwayat CSV",
        tabel.to_csv(index=False).encode("utf-8"),
        "riwayat_klasifikasi.csv",
        "text/csv"
    )

    if st.button("Hapus seluruh riwayat"):
        st.session_state["riwayat"] = []
        st.rerun()


# ============================================================
# 12. NAVIGASI UTAMA WEBSITE
# ============================================================

if "menu_navigasi" not in st.session_state:
    st.session_state["menu_navigasi"] = "Beranda"

if "riwayat" not in st.session_state:
    st.session_state["riwayat"] = []

# Header website

col_brand, col_nav = st.columns(
    [1.1, 4.9],
    vertical_alignment="center"
)

with col_brand:
    st.markdown("""
    <div class="nav-brand">SOYBEAN AI</div>
    <div class="nav-caption">SMART AGRICULTURE</div>
    """, unsafe_allow_html=True)

with col_nav:
    menu = [
        "Beranda",
        "Klasifikasi",
        "Banyak Foto",
        "Kondisi Daun",
        "Evaluasi Model",
        "Dataset",
        "Riwayat"
    ]

    halaman = st.radio(
        "Navigasi",
        menu,
        horizontal=True,
        label_visibility="collapsed",
        key="menu_navigasi"
    )

st.markdown(
    "<hr style='border:0;border-top:1px solid #ded9ca;margin:15px 0 30px;'>",
    unsafe_allow_html=True
)


# ============================================================
# 13. ROUTING HALAMAN
# ============================================================

if halaman == "Beranda":
    halaman_beranda()

elif halaman == "Klasifikasi":
    halaman_klasifikasi()

elif halaman == "Banyak Foto":
    halaman_banyak()

elif halaman == "Kondisi Daun":
    halaman_kondisi()

elif halaman == "Evaluasi Model":
    halaman_evaluasi()

elif halaman == "Dataset":
    halaman_dataset()

elif halaman == "Riwayat":
    halaman_riwayat()


# ============================================================
# 14. FOOTER
# ============================================================

footer()