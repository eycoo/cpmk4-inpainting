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

## 2. Struktur Repositori

```text
.
├── data/
│   ├── raw/                     # >= 10 foto asli (EXIF utuh) + frame pendamping NRP
│   └── mask_config.json         # (Opsional) posisi & kategori (textured/structural) per foto
├── scripts/
│   ├── download_models.py       # Unduh bobot pretrained big-lama.pt (tidak di-commit)
│   ├── check_data.py            # Verifikasi jumlah foto, pasangan frame NRP, dan EXIF utuh
│   └── tally_survey.py          # Rekap hasil penilaian subyektif (>= 5 responden)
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
Letakkan minimal 10 foto asli dengan EXIF utuh beserta frame pendamping NRP di `data/raw/`.
Konvensi penamaan yang disarankan:
- Foto utama: `img_01.jpg`, `img_02.jpg`, ..., `img_10.jpg`
- Foto pendamping kertas NRP + tanggal: `img_01_nrp.jpg`, `img_02_nrp.jpg`, ..., `img_10_nrp.jpg`
- Foto eksternal (opsional, hanya pembanding): awali dengan `ext_`, misal `ext_01.jpg`

Cek kelengkapan dan keutuhan EXIF:
```bash
python scripts/check_data.py
```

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

---

## 4. Pernyataan Data Personal & Izin Foto

- Seluruh foto utama di `data/raw/` dipotret langsung oleh **Ahmad Naufal Farras (NRP 5054241038)** di lingkungan kampus ITS dan/atau lingkungan pribadi, dengan file asli ber-EXIF utuh serta masing-masing dilengkapi frame pendamping kertas NRP + tanggal di lokasi yang sama.
- **Pernyataan Izin:** *[Lengkapi setelah pemotretan: nyatakan "Tidak ada orang lain yang muncul secara dapat diidentifikasi pada seluruh foto" ATAU "Setiap individu yang muncul pada foto img_XX telah memberikan izin lisan/tertulis untuk penggunaan foto dalam tugas akademik EA234503 Visi Komputer."]*
