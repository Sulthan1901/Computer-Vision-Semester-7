# Klasifikasi Sampah Rumah Tangga Berbasis Computer Vision

**Perbandingan MobileNetV3 dan EfficientNet-B0**

Proyek akhir mata kuliah **Computer Vision**, Program Studi S-1 Ilmu Komputer, Fakultas Ilmu Komputer dan Teknologi Informasi, Universitas Sumatera Utara (2026). **Kelompok 2.**

Proyek ini membandingkan dua arsitektur CNN ringan, **MobileNetV3** dan **EfficientNet-B0** (transfer learning), untuk mengklasifikasikan citra sampah rumah tangga ke tiga kategori: **plastik**, **kertas/karton**, dan **logam**. Perbandingan dilakukan pada dataset dan protokol pengujian yang sama, dengan metrik accuracy, precision/recall/F1 per kelas (macro F1 sebagai pembanding utama), confusion matrix, dan waktu inferensi.

---

## Status Proyek

> Terakhir diperbarui: 30 November 2026

| Tahap | Rencana (dari proposal) | Status |
|---|---|---|
| 1. Proposal dan pemilihan dataset | Minggu 1 (2-8 Nov) | Bagian Dataset selesai disusun, penggabungan ke proposal kelompok menunggu konfirmasi |
| 2. Persiapan data | Minggu 2 (9-15 Nov) | **Selesai.** Dataset dibangun dari split resmi |
| 3. Pelatihan dan tuning model | Minggu 3 (16-22 Nov) | **Selesai.** EfficientNet-B0 dan MobileNetV3-Large telah dilatih |
| 4. Evaluasi dan analisis perbandingan | Minggu 4 (23-29 Nov) | **Selesai.** Kedua model diuji pada test set yang sama |
| 5. Laporan akhir dan bahan presentasi | Minggu 5 (30 Nov-4 Des) | **Berlangsung.** Hasil evaluasi tersedia untuk dimasukkan ke laporan |
| 6. Presentasi akhir | Minggu 6 (7-18 Des) | Belum dimulai |

### Rincian pekerjaan

**Tahap 1: Proposal dan dataset**
- [x] Memilih dataset: TrashNet, dipetakan ke 3 kelas
- [x] Mengunduh dan memverifikasi dataset (1.889 citra terpilih)
- [x] Draf Bagian 5 proposal (Dataset): sumber, jumlah data, contoh gambar, split, pra-pemrosesan, augmentasi
- [ ] Bagian 5 digabung ke proposal kelompok dan dikumpulkan (Checkpoint 2)

**Tahap 2: Persiapan data**
- [x] Menggunakan split resmi berbasis kelompok (`dataset_final/splits.csv`)
- [x] Menyusun folder train/val/test dan bobot kelas dengan `build_from_splits.py`
- [x] Menyepakati TensorFlow/Keras dan menerapkan augmentasi di dalam kedua model

**Tahap 3-4: Pelatihan dan evaluasi**
- [x] Melatih MobileNetV3-Large dan EfficientNet-B0 dengan protokol yang sama
- [x] Mengukur accuracy, precision, recall, macro/weighted F1, dan waktu inferensi
- [x] Membandingkan confusion matrix dan pasangan kelas yang sering tertukar

**Tahap 5-6: Laporan dan presentasi**
- [ ] Menulis laporan akhir dan menyiapkan bahan presentasi dengan hasil evaluasi
- [ ] Presentasi akhir

---

## Dataset

**TrashNet** (Thung & Yang, 2016), foto sampah di atas papan putih, dipotret dengan iPhone. Versi yang dipakai adalah `dataset-resized` (512x384 piksel, JPEG, RGB).

- Repositori: https://github.com/garythung/trashnet (lisensi MIT)
- Berkas: https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip

Dataset gambar **tidak diunggah ke repositori ini**. Jalankan `build_from_splits.py` untuk
mengunduh TrashNet dan menyusun folder data mengikuti split resmi pada
`dataset_final/splits.csv`.

### Seleksi kelas

| Kelas TrashNet | Kelas proyek | Jumlah | Persentase |
|---|---|---|---|
| plastic | Plastik | 482 | 25,5% |
| paper + cardboard | Kertas/Karton | 997 (594 + 403) | 52,8% |
| metal | Logam | 410 | 21,7% |
| **Total dipakai** | | **1.889** | 100% |
| glass, trash | tidak dipakai | 638 (501 + 137) | |

Rasio kelas terbesar terhadap terkecil adalah 2,43 : 1.

### Pembagian data (seed 42)

| Kelas | Latih | Validasi | Uji | Total |
|---|---|---|---|---|
| Plastik | 337 | 72 | 73 | 482 |
| Kertas/Karton | 698 | 150 | 149 | 997 |
| Logam | 286 | 62 | 62 | 410 |
| **Total** | **1.321** | **284** | **284** | **1.889** |

### Temuan pemeriksaan data

- Semua berkas terbaca dan berformat RGB. Tidak ada duplikat byte-identik pada tiga kelas terpilih.
- Sebagian citra adalah **foto objek yang sama dari sudut sedikit berbeda** (near-duplicate). Deteksi otomatis (dHash 256-bit, jarak Hamming <= 12, dalam kelas yang sama) menemukan 10 kelompok yang berisi 25 citra (sekitar 1,3%). Jumlah sebenarnya bisa lebih banyak karena dataset tidak menyertakan identitas objek.
- Split acak akan memisahkan sebagian pasangan kembar ke data latih dan data uji (kebocoran data, akurasi terlalu optimis). Karena itu split dibuat **stratified dan berbasis kelompok** sehingga kembaran selalu berada di subset yang sama.

---

## Pra-pemrosesan dan augmentasi

**Pra-pemrosesan** (sama untuk kedua model): citra RGB di-resize ke 224x224 tanpa crop.
Normalisasi piksel dilakukan oleh preprocessing bawaan backbone Keras. Ketidakseimbangan
kelas ditangani dengan bobot kelas dari `dataset_final/class_weights.json`, bukan
oversampling.

**Augmentasi** (hanya data latih, on-the-fly, identik untuk kedua model):

| Teknik | Parameter |
|---|---|
| Flip horizontal dan vertikal | `RandomFlip("horizontal_and_vertical")` |
| Rotasi | `RandomRotation(0.2)` |
| Zoom | `RandomZoom(0.15)` |
| Contrast | `RandomContrast(0.15)` |

Augmentasi tidak mengubah latar menjadi ramai, sehingga ketahanan model pada foto berlatar kompleks tetap perlu diuji dan dicatat sebagai keterbatasan.

---

## Cara menjalankan

Persyaratan: Python 3.10 atau versi yang didukung oleh TensorFlow.

```bash
# 1. Buat dan aktifkan virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell

# 2. Instal pustaka
pip install -r requirements.txt

# 3. Unduh TrashNet dan susun dataset sesuai split resmi
python build_from_splits.py
```

### Evaluasi dan perbandingan kedua model

Untuk melatih ulang model, jalankan:

```bash
python train_efficientnet.py
python train_mobilenetv3.py
```

Setelah checkpoint kedua model tersedia, evaluasi keduanya pada `dataset_final/test/`
yang sama tanpa melatih ulang:

```bash
python evaluate_models.py
```

Skrip memuat checkpoint `results_efficientnet_b0/best_efficientnet_b0.keras` dan
`results_mobilenetv3/best_mobilenetv3_large.keras`. Hasil tersimpan di `results_comparison/`:
accuracy, precision/recall/F1 per kelas dan macro/weighted, confusion matrix dan pasangan
kelas yang paling sering tertukar, serta rata-rata/median/P95 waktu inferensi per gambar.
Latency mencakup pemanggilan model dan sinkronisasi hasil, tetapi tidak mencakup pembacaan
atau preprocessing gambar.

Grafik yang dihasilkan: `metric_comparison.png`, `inference_latency.png`,
`confusion_matrices.png`, dan `test_class_distribution.png`. Jika checkpoint tersimpan di
lokasi berbeda, gunakan opsi `--efficientnet-path` atau `--mobilenetv3-path`.

### Demo lokal untuk presentasi

Pastikan kedua checkpoint model tersedia di folder `results_efficientnet_b0/` dan
`results_mobilenetv3/`, lalu jalankan dari root repositori:

```bash
python app.py
```

Buka `http://127.0.0.1:7860` di browser, unggah gambar, lalu klik **Klasifikasikan**
untuk melihat prediksi kedua model. Server hanya menerima koneksi lokal (`127.0.0.1`)
dan tidak membuat tautan publik. Hentikan dengan `Ctrl+C` di terminal.

### Hasil evaluasi

Evaluasi dilakukan pada **284 gambar test**: 149 kertas/karton, 62 logam, dan 73 plastik.
Macro F1-score menjadi metrik utama karena distribusi kelas tidak seimbang.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score | Rata-rata inferensi |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 | **95,42%** | **94,12%** | **95,61%** | **94,70%** | 489,96 ms/gambar |
| MobileNetV3-Large | 92,96% | 91,30% | 92,65% | 91,51% | **291,05 ms/gambar** |

EfficientNet-B0 memperoleh skor klasifikasi lebih tinggi, sedangkan MobileNetV3-Large
memiliki rata-rata latency lebih rendah pada perangkat yang diuji. Pasangan kelas yang
paling sering tertukar adalah kertas/karton dengan logam pada EfficientNet-B0 (6 gambar),
serta plastik yang diprediksi sebagai logam pada MobileNetV3-Large (11 gambar).

Latency diukur pada CPU yang sama untuk kedua model, dengan input yang sudah dimuat dan
di-resize; waktu membaca dan preprocessing gambar tidak termasuk. Hasil lengkap:
[laporan klasifikasi](results_comparison/test_classification_report.txt),
[metrik JSON](results_comparison/test_metrics.json),
[grafik metrik](results_comparison/metric_comparison.png),
[grafik latency](results_comparison/inference_latency.png),
[confusion matrix](results_comparison/confusion_matrices.png), dan
[distribusi kelas test](results_comparison/test_class_distribution.png).

Hasil di folder `dataset_final/`:

```
dataset_final/
  train/  plastik/  kertas_karton/  logam/
  val/    plastik/  kertas_karton/  logam/
  test/   plastik/  kertas_karton/  logam/
  splits.csv
  class_weights.json
```

Skrip akan menampilkan PERINGATAN jika jumlah citra per kelas berbeda dari TrashNet resmi. Jika itu muncul, angka pada tabel di atas perlu dihitung ulang.

> Agar semua anggota memakai split yang sama, gunakan `dataset_final/splits.csv` dari repositori ini sebagai acuan bersama.

---

## Struktur repositori

```
.
├── README.md
├── requirements.txt
├── build_from_splits.py      # susun dataset dari split resmi
├── train_efficientnet.py     # latih EfficientNet-B0
├── train_mobilenetv3.py      # latih MobileNetV3-Large
├── evaluate_models.py        # evaluasi dan bandingkan kedua model
├── app.py                    # demo prediksi lokal untuk presentasi
├── dataset_final/
│   ├── splits.csv
│   └── class_weights.json
└── results_comparison/       # metrik, laporan, dan visualisasi test set
```

Folder gambar dataset dan virtual environment tidak diunggah (lihat `.gitignore`).

---

## Anggota Kelompok 2

Fikri Tamimi, Charissa Haya Qanita, Desi Maria Elita Silalahi, Diva Syakirahana, Muhammaad Sulthan Zaki Nasution

| Peran | Tanggung jawab |
|---|---|
| Anggota 1: Data Specialist | Dataset, pra-pemrosesan, split, augmentasi |
| Anggota 2: ML Engineer, Model A | MobileNetV3 dengan transfer learning |
| Anggota 3: ML Engineer, Model B | EfficientNet-B0 dengan transfer learning, protokol yang sama dengan Model A |
| Anggota 4 | Task, metrik evaluasi, dan timeline |
| Anggota 5 | Judul, latar belakang, tujuan, dan pembagian tugas |

## Referensi

- Thung, G., & Yang, M. (2016). *Classification of Trash for Recyclability Status* (CS229 Project Report). Stanford University. https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf
- Thung, G. (2017). *TrashNet* [Dataset]. GitHub. https://github.com/garythung/trashnet