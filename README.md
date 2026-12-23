# Tugas CPMK 4 - EA234503 Visi Komputer
## Computational Photography: Perbandingan Metode Image Inpainting (Track I)

- **Nama:** Ahmad Naufal Farras
- **NRP:** 5054241038
- **Departemen:** Teknik Informatika, Institut Teknologi Sepuluh Nopember (ITS)

---

## 1. Penugasan Berbasis NRP (`5054241038`)

Menggunakan 3 digit terakhir NRP (**`038`** -> `D3 = 0`, `D2 = 3`, `D1 = 8`):

- **D1 = 8 (genap) -> Track I: Image Inpainting**
  - Baseline klasik: `cv2.inpaint` Telea (`cv2.INPAINT_TELEA`)
  - Baseline deep learning: **LaMa** (*Large Mask Inpainting*, pretrained `big-lama.pt`)
- **D2 = 3 (`3 mod 3 = 0`) -> Metode pembanding ketiga:**
  - **Navier-Stokes** (`cv2.INPAINT_NS`)
- **D3 = 0 (`0 mod 3 = 0`) -> Variasi eksperimen:**
  - **Mask persegi** dengan rasio luas **10%**, **25%**, dan **40%** dari luas citra.

---

## Hasil dan demo

- [Notebook ringkas](Demo_Asdos_CPMK4_5054241038.ipynb) membandingkan hasil pada panel, keset, dan delapan foto lain. Pilih **Run All** di Jupyter setelah menyiapkan dependensi dan bobot. Bagian 3 memuat pemilih foto dan ukuran mask.
- [Notebook lengkap](inferensi_inpainting.ipynb) memuat pembahasan eksperimen dan panel untuk foto baru di bagian 9. Alternatifnya, gunakan `demo_live.py`.
- [Video demo, 4 menit 3 detik](https://github.com/eycoo/cpmk4-inpainting/releases/tag/video-demo) · [Unduh MP4](https://github.com/eycoo/cpmk4-inpainting/releases/download/video-demo/video1276192448.mp4)
- Presentasi yang dikumpulkan di myITS Classroom tersedia dalam format [PPTX](outputs/CPMK4_5054241038_TC_Final.pptx) dan [PDF](outputs/CPMK4_5054241038_TC_Final.pdf).
- [Hipotesis awal](HIPOTESIS.md) · [Logbook dan hasil pengujian](LOGBOOK.md) · [Deklarasi penggunaan AI](AI_DECLARATION.md) · [Panduan demo](GUIDE_LIVE_DEMO.md)
- [Tabel ringkasan](outputs/tables/summary_metrics.csv) · [Perbandingan tiap foto](outputs/grids/) · [Hasil tiap metode](outputs/images/) · [Grafik](outputs/figures/) · [Konfigurasi pengukuran](outputs/run_metadata.json)

Tiga metode pada sepuluh foto dengan tiga ukuran mask menghasilkan [90 rekonstruksi](outputs/tables/per_image_metrics.csv). LaMa memperoleh LPIPS mask terendah pada semua 30 kasus. Telea paling cepat pada 25 kasus. Pada [100 pengukuran radius](outputs/tables/ablation_radius.csv), rata-rata LPIPS mask terendah diperoleh Telea pada 7 px dan Navier-Stokes pada 1 px.

### Data dan bukti NRP

Sepuluh foto uji memakai nomor 01–07 dan 09–11. Di antara enam foto bukti NRP pada slide 3, lima berpasangan dengan foto 01–05. Hanya lima pasangan itu yang disertakan di `data/raw/` bersama foto uji. Bukti nomor 08 tidak punya foto uji pendamping. Semua foto bukti dikeluarkan dari perhitungan. Salinan WhatsApp tidak memuat EXIF kamera.

Foto 01–07 diukur pada 15 Desember dan 09–11 pada 23 Desember 2026 dengan konfigurasi dan perangkat yang sama. Rata-rata dihitung per foto. Waktu proses dapat berubah saat eksperimen diulang.

### Survei visual dan bias posisi

AI membuat [lima pola jawaban](outputs/survey/simulasi_5_responden.csv) untuk [enam soal](outputs/survey/soal.zip). Setelah dicocokkan dengan [kunci A/B/C](outputs/survey/survey_key.json), [30 pilihan](outputs/tables/survey_simulasi.csv) terbagi menjadi 17 untuk LaMa, 8 untuk Navier-Stokes, dan 5 untuk Telea. Jika semua jawaban diganti A, Navier-Stokes mendapat 20 pilihan karena menempati posisi A pada empat soal. Contoh ini menunjukkan pengaruh posisi jawaban dan tidak mengukur preferensi manusia.

## 2. Struktur Repositori

```text
.
├── data/
│   ├── raw/                     # 10 foto uji dan 5 bukti NRP
│   └── mask_config.json         # Posisi dan kategori area yang ditutup per foto
├── scripts/
│   ├── download_models.py       # Unduh bobot pretrained big-lama.pt (tidak di-commit)
│   ├── check_data.py            # Verifikasi jumlah foto, pasangan frame NRP, dan EXIF utuh
│   └── tally_survey.py          # Rekap pilihan A/B/C menurut kunci
├── src/
│   ├── utils.py                 # Seed deterministik, info perangkat, I/O citra & EXIF
│   ├── masks.py                 # Generator mask persegi 10%/25%/40% & loader mask eksternal
│   ├── inpainting.py            # Telea, Navier-Stokes, dan inferensi TorchScript LaMa
│   ├── metrics.py               # PSNR, SSIM, LPIPS (wilayah mask & seluruh citra)
│   └── visualization.py         # Grid perbandingan + zoom, grafik metrik, ablation, survei
├── outputs/                     # Dihasilkan otomatis oleh python run_all.py
├── run_all.py                   # Reproduksi seluruh tabel & gambar dari data/raw/
├── demo_live.py                 # CLI Live Demo untuk input citra & mask baru (unseen input)
├── HIPOTESIS.md                 # Hipotesis pre-eksperimen
├── LOGBOOK.md                   # Log progres pengerjaan
├── AI_DECLARATION.md            # Deklarasi penggunaan AI
├── GUIDE_LIVE_DEMO.md           # Panduan teknis & persiapan live demo
├── tests/make_smoke_data.py     # Data uji (citra scikit-image) untuk cek pipeline, bukan data laporan
└── requirements.txt
```

---

## 3. Cara Instalasi dan Menjalankan

### A. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### B. Unduh Bobot Model Pretrained (LaMa)
Bobot model tidak di-commit ke repositori sesuai ketentuan. Unduh ke `weights/big-lama.pt` menggunakan:
```bash
python scripts/download_models.py
```

### C. Verifikasi Data Personal (`data/raw/`)
Foto uji memakai nama `img_XX.jpg` dan bukti memakai `img_XX_nrp.jpg`. Audit berikut menerapkan kriteria umum satu bukti per foto dan EXIF lengkap. Hasilnya berbeda dari cakupan lima bukti yang dipakai untuk tugas ini. Audit tidak diperlukan untuk menjalankan eksperimen.
```bash
python scripts/check_data.py
```

Edit `data/mask_config.json` sesuai objek asli. Gunakan nama dasar seperti `img_01` tanpa ekstensi atau nama lengkap file. Nama lengkap lebih diutamakan.
- `category`: `textured` (rumput/bata/kain bermotif, minimal 2 foto), `structural` (mask besar memotong garis/tepi bangunan, minimal 1 foto), atau `general`.
- `center_xy`: pusat mask persegi dalam koordinat relatif `[x, y]` (0-1), agar mask jatuh di area yang diinginkan.

### D. Reproduksi Seluruh Eksperimen (`run_all.py`)
Satu perintah untuk mereproduksi seluruh tabel metrik, grafik kuantitatif, ablation study, grid kualitatif + zoom, daftar kandidat kasus gagal, kolase data personal, dan paket survei buta:
```bash
python run_all.py
```
Opsi tambahan:
```bash
python run_all.py --max-size 768 --radius 3 --seed 42 --device auto
```

### E. Live Demo Unseen Input (`demo_live.py`)
Untuk asesmen langsung dengan citra dan mask baru dari dosen:
```bash
python demo_live.py --image path/to/image.jpg --mask path/to/mask.png --radius 3 --output outputs/live_demo
```
Argumen opsional yang siap diubah saat demo:
- `--radius <int>` : mengubah `inpaintRadius` untuk Telea dan Navier-Stokes (default: `3`).
- `--gt <path>` : jika citra asli (ground truth) tersedia, menghitung PSNR, SSIM, dan LPIPS langsung.
- `--method {all,telea,ns,lama}` : menjalankan semua metode atau satu metode tertentu.
- `--max-size <int>` : batas sisi maksimum citra (default: `1024`, gunakan `0` untuk resolusi asli).
- `--device {auto,cuda,cpu}` : memilih perangkat inferensi LaMa & LPIPS.

### F. Menghitung ulang pilihan pada slide 15

```bash
python scripts/tally_survey.py --responses outputs/survey/simulasi_5_responden.csv --out-csv outputs/tables/survey_simulasi.csv --out-fig outputs/figures/survey_simulasi.png
```

Gunakan kunci dari paket soal yang sama. Jika urutan A/B/C berubah, pilihan lama tidak lagi sesuai. [Grafik](outputs/figures/survey_simulasi.png) menampilkan jumlah pilihan dan persentase per metode.

### G. Uji Cepat Pipeline Tanpa Data Personal
```bash
python tests/make_smoke_data.py
python demo_live.py --image tests/smoke_data/ext_astronaut.jpg --mask tests/smoke_data/mask_astronaut.png --image-is-gt
```

---

## 4. Pernyataan Data Personal & Izin Foto

Ahmad Naufal Farras mengonfirmasi bahwa foto dan bukti NRP di `data/raw/` merupakan foto miliknya. Izin pihak lain yang mungkin terlihat belum dikonfirmasi. Repositori ini terbuka untuk umum. Mohon gunakan foto dan bukti NRP hanya untuk penilaian tugas. Hasil inpainting merupakan rekonstruksi, bukan bukti keadaan sebenarnya.
