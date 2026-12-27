<<<<<<< HEAD
# Klasifikasi Kondisi Daun Kedelai Menggunakan CNN dan MobileNetV2 Berbasis Pengolahan Citra
Imam Prayuda - 202310370311114

## 1. Deskripsi Proyek
Penyakit dan kerusakan daun dapat menurunkan hasil panen kedelai, sedangkan pengamatan manual butuh waktu dan keahlian.
Tujuan proyek: mengklasifikasikan kondisi daun dari citra, membandingkan CNN dengan MobileNetV2, dan menyajikannya sebagai aplikasi web.

**Dataset:** https://www.kaggle.com/datasets/maeloisamignoni/soybeanleafdataset
Kelas (3): Caterpillar, Diabrotica speciosa, Healthy
Data asli: 6340, augmentasi offline: 0, total: 6340. Split 70/15/15 dilakukan sebelum augmentasi.

| kelas | train | val | test |
|---|---|---|---|
| Caterpillar | 2316 | 496 | 496 |
| Diabrotica speciosa | 1543 | 331 | 331 |
| Healthy | 579 | 124 | 124 |

## 2. Instalasi dan Menjalankan
Gunakan Python 3.13.

    pip install -r requirements.txt
    streamlit run app.py

Alternatif PDM: `pdm install` lalu `pdm run streamlit run app.py`

## 3. Deskripsi Model
- **Preprocessing:** perbaikan orientasi EXIF, RGB, resize 224x224, normalisasi di dalam model, augmentasi data latih, class weight.
- **CNN:** 4 blok Conv2D + BatchNorm + ReLU + MaxPooling, Global Average Pooling, Dense 128, Dropout.
- **MobileNetV2:** bobot ImageNet, latih classifier, lalu fine-tuning 30 lapisan terakhir.
- **Ensemble:** rata-rata probabilitas kedua model.

## 4. Hasil dan Analisis (data uji)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| CNN | 0.8686 | 0.8505 | 0.8478 | 0.8483 |
| MobileNetV2 | 0.8612 | 0.8355 | 0.8273 | 0.8302 |
| Ensemble | 0.8812 | 0.8663 | 0.8566 | 0.8593 |

Metrik Precision, Recall, dan F1-score adalah rata-rata makro (tiap kelas berbobot sama).

### F1-score per kelas

| Kelas | Jumlah data uji | CNN | MobileNetV2 | Ensemble |
|---|---|---|---|---|
| Caterpillar | 496 | 0.884 | 0.887 | 0.899 |
| Diabrotica speciosa | 331 | 0.878 | 0.871 | 0.888 |
| Healthy | 124 | 0.783 | 0.733 | 0.791 |

### Analisis
- **CNN dan MobileNetV2 hampir setara pada akurasi.** CNN benar 826 dari 951 gambar, MobileNetV2 819. Selisih 7 gambar ini kecil, sehingga belum cukup untuk menyimpulkan CNN pasti lebih baik. Selisih F1 makro (0.848 vs 0.830) terutama berasal dari kelas Healthy.
- **Ukuran model.** CNN memiliki sekitar 0,42 juta parameter, MobileNetV2 sekitar 2,26 juta. Pada data ini model yang lebih besar tidak memberi hasil lebih baik. Kemungkinan penyebabnya fine-tuning hanya pada 30 lapisan terakhir dan jumlah epoch lebih sedikit (20 vs 30), tetapi hal ini belum diuji.
- **Kesalahan terbanyak:** Diabrotica speciosa diprediksi sebagai Caterpillar (CNN 47, MobileNetV2 47, Ensemble 50 gambar). Keduanya merupakan kerusakan akibat hama pemakan daun sehingga pola lubangnya dapat terlihat mirip.
- **Kelas Healthy paling sulit.** Jumlah datanya paling sedikit (579 data latih, sekitar 13%), dan banyak kesalahan berupa Healthy yang tertukar dengan Caterpillar.
- **Kurva latih.** Akurasi validasi lebih tinggi daripada akurasi latih, yang wajar karena augmentasi dan Dropout hanya aktif saat latih. Tidak terlihat tanda overfitting. Validasi CNN sangat naik turun pada epoch awal lalu stabil setelah sekitar epoch 18.
- **Ensemble** memberi hasil tertinggi (akurasi 0.8812) karena rata-rata probabilitas mengurangi sebagian kesalahan masing-masing model.
- **Pembanding dasar:** menebak semua gambar sebagai Caterpillar hanya menghasilkan akurasi 0.522.

### Keterbatasan
- Model hanya mengenal tiga kelas, sehingga gambar lain tetap diberi salah satu label.
- Foto hamparan tanaman dari jarak jauh dapat salah diklasifikasikan karena detail lubang daun hilang saat diperkecil ke 224x224.

### Grafik

![Distribusi data](results/distribusi.png)
![Kurva CNN](results/kurva_CNN.png)
![Kurva MobileNetV2](results/kurva_MobileNetV2.png)
![CM CNN](results/cm_CNN.png)
![CM MobileNetV2](results/cm_MobileNetV2.png)
![CM Ensemble](results/cm_Ensemble.png)

## Fitur Web
- Menu halaman: Prediksi, Banyak Foto, Kerusakan Daun, Evaluasi, Dataset, Riwayat
- Input dari unggah foto, kamera, atau contoh
- Hasil CNN dan MobileNetV2 berdampingan beserta kesimpulan kesepakatan
- Visualisasi Grad-CAM
- Pemeriksaan banyak foto dan unduh rekap CSV

## Struktur Proyek

    app.py              aplikasi Streamlit
    assets/             gambar banner
    .streamlit/         pengaturan tema
    models/             model terlatih dan daftar kelas
    results/            metrik dan grafik evaluasi
    contoh/             gambar contoh
    requirements.txt    dependensi

## 5. Live Demo
ISI_LINK_STREAMLIT_DI_SINI
=======
# UAP_Klasifikasi-Kondisi-Daun-Kedelai
>>>>>>> 777c230175d13156a68858e31923cff20fa94c72
