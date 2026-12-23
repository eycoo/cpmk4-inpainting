# Logbook Progres Tugas CPMK 4 (Visi Komputer)

- **Nama:** Ahmad Naufal Farras
- **NRP:** 5054241038
- **Track:** Track I (Inpainting: Telea vs. Navier-Stokes vs. LaMa; Mask Persegi 10%, 25%, 40%)

---

## Entri 1 - 15 Desember 2026 (Minggu 16)
- **Apa yang dicoba:**
  - Membaca spesifikasi lengkap `Tugas_CPMK4_Visi_Komputer_16.pdf` dan menghitung penugasan berbasis 3 digit terakhir NRP (`038`): Track I (Inpainting), metode wajib Telea (`INPAINT_TELEA`), Navier-Stokes (`INPAINT_NS`), dan LaMa pretrained, dengan variasi mask persegi 10%, 25%, dan 40%.
  - Mengecek kesiapan perangkat lokal (Python 3.10.0, PyTorch 2.13.0+cu126, NVIDIA GeForce RTX 4060 Laptop GPU 8 GB VRAM, OpenCV, scikit-image, Matplotlib).
  - Menginisialisasi repositori Git (`main`), menyusun struktur proyek, dan menulis `HIPOTESIS.md` sebelum eksperimen dilakukan agar urutan proses tercatat di riwayat commit.
- **Hasil singkat:**
  - Repositori Git siap, lingkungan CUDA aktif, dan hipotesis `H1`-`H6` terdokumentasi sebelum data dieksperimenkan.
  - Paket `lpips` dan bobot TorchScript `big-lama.pt` belum terpasang dan akan disiapkan melalui `scripts/download_models.py` (tanpa meng-commit bobot model ke Git).
- **Keputusan berikutnya:**
  - Menginstal `lpips`, membuat skrip unduh `big-lama.pt`, membangun modul inti (`src/masks.py`, `src/inpainting.py`, `src/metrics.py`, `src/visualization.py`), `run_all.py`, dan `demo_live.py` untuk live demo unseen input.
  - Memotret minimal 10 foto personal (beserta frame kertas NRP + tanggal, EXIF utuh) yang mencakup minimal 2 kasus area bertekstur dan 1 kasus area besar memotong struktur, lalu menjalankan eksperimen penuh.

## Entri 2 - 15 Desember 2026 (Minggu 16)
- **Apa yang dicoba:**
  - Menginstal `lpips 0.1.4`, mengunduh `big-lama.pt` (205,8 MB) lewat `scripts/download_models.py` ke `weights/` (di-*ignore* Git).
  - Membangun modul `src/` (mask persegi, Telea, Navier-Stokes, wrapper TorchScript LaMa, PSNR/SSIM/LPIPS wilayah mask dan seluruh citra, visualisasi), `run_all.py`, `demo_live.py`, `scripts/check_data.py`, `scripts/tally_survey.py`.
  - Smoke test memakai citra bawaan scikit-image (bukan data personal, tidak dipakai di laporan): `demo_live.py` dengan mask tak beraturan, `run_all.py` penuh (3 metode x 3 rasio mask + ablation `inpaintRadius` 1/3/7/15/31), audit data, dan rekap survei dengan jawaban dummy.
- **Hasil singkat:**
  - Seluruh pipeline berjalan di RTX 4060 tanpa error; grid + zoom, grafik metrik, ablation, kolase, dan lembar survei buta terbentuk.
  - Ditemukan 3 bug dan sudah diperbaiki: (1) waktu LaMa terukur ~4 detik karena JIT TorchScript kompilasi ulang tiap ukuran input berubah, setelah diperbaiki ~0,1-0,3 detik (dicatat di `AI_DECLARATION.md`); (2) file `mask_*.png` ikut terbaca sebagai foto; (3) judul dan legenda grafik waktu terpotong/menimpa label.
  - Pengamatan awal pada citra uji (belum data personal): Telea dan NS menghasilkan pola "silang" kabur dari batas ke tengah pada mask persegi 25%, LaMa melanjutkan pola bata. Ini konsisten dengan `H1` dan `H3`, tetapi harus diverifikasi ulang di data sendiri.
- **Keputusan berikutnya:**
  - Memotret >= 10 foto + frame NRP (EXIF utuh), menyalin ke `data/raw/`, membuat `data/mask_config.json` (minimal 2 `textured`, 1 `structural`), menjalankan `python scripts/check_data.py` lalu `python run_all.py`.
  - Menyebarkan lembar survei ke >= 5 responden, menulis analisis hipotesis vs. hasil dan 3 kasus gagal dari foto sendiri.

## Entri 3 - 15 Desember 2026 (percobaan awal)

**Data.** Dari 13 JPEG WhatsApp di `data/datagw/`, tujuh foto tidak memuat kertas dan enam lainnya memuat penanda. Kelima calon pasangan, dua foto tanpa frame, dan satu frame kursi tanpa foto utama dicatat di README. Tidak satu pun memiliki tag EXIF. Salinan dipisahkan di `data/pilot/`, bukan `data/raw/`. Dua foto keset dan dua foto panel menunjukkan objek serupa, sehingga tujuh pengamatan ini tidak mewakili tujuh jenis objek independen.

**Percobaan.** `python run_all.py --data-dir data/pilot --output-dir outputs_pilot` menghasilkan 63 pengukuran utama, 21 grid beserta zoom, 70 pengukuran ablation, dan enam soal buta. Ukuran citra 576 × 768, seed 42, radius dasar 3 piksel. Luas aktual mask 9,97%, 25,07%, dan 40,07%. Telea dan NS memakai Ryzen 9 8945HS. LaMa dan LPIPS memakai RTX 4060 Laptop. Waktu metode tidak termasuk pemuatan model, transfer tensor, penilaian, atau penulisan gambar.

### Perbandingan dengan hipotesis awal

Sumber angka ada di `outputs_pilot/tables/`. Semua perbandingan bersifat deskriptif. Belum ada uji signifikansi atau suara responden.

| Prediksi | Hasil percobaan awal |
|---|---|
| H1, sebagian | LaMa unggul pada rata-rata PSNR, SSIM dan LPIPS mask di tiap rasio. Namun, selisih LPIPS terhadap metode klasik terbaik justru turun dari 0,4758 ke 0,4306 lalu 0,3699. Mask yang lebih luas juga menyulitkan LaMa. |
| H2, sebagian | Pada tiga foto struktur dengan mask 40%, SSIM mask NS 0,7364 dan Telea 0,7212. Namun LPIPS Telea lebih rendah (0,4853 dibanding 0,4943). SSIM area tidak membuktikan kelurusan garis. |
| H3, sebagian | Pada tiga foto tekstur dengan mask 25%, LPIPS LaMa 0,2879 dan NS 0,8308. PSNR LaMa justru lebih rendah, 19,62 dibanding 20,27 dB. Sintesis serat tidak menempatkan tiap piksel di posisi aslinya. Dari 10% ke 40%, PSNR LaMa pada struktur turun 4,79 dB, pada tekstur hanya 0,16 dB. |
| H4, sebagian | Pada mask 10%, selisih LPIPS Telea dan LaMa turun dari 0,4758 di mask ke 0,0610 di seluruh foto. Selisih PSNR tetap 3,23 dB karena semua metode mendapat tambahan yang sama saat galat di luar mask nol. |
| H5, sebagian | Pada mask 25%, radius 1 memberi LPIPS terendah untuk kedua metode klasik. SSIM Telea naik dari 0,4109 ke 0,5022 saat radius 1 menjadi 3. Dari 7 ke 31, PSNR Telea naik hanya 0,20 dB sementara waktu naik dari 0,441 ke 8,426 detik. Radius besar memperluas pencarian tetangga. Tidak ada satu radius terbaik untuk semua metrik. |
| H6, sebagian | Rata-rata waktu LaMa di GPU 0,351–0,398 detik per foto. Rata-rata Telea lebih singkat dari NS pada tiga rasio. LaMa di CPU belum diukur pada kumpulan ini. |

### Tiga kasus gagal

| Grid beserta zoom di `outputs_pilot/grids/` | Pengamatan, penyebab dan perbaikan yang bisa diuji |
|---|---|
| `img_02_mask25.png` | Telea menarik warna daun dan bunga ke tengah hingga muncul pola silang (LPIPS mask 0,7792). Pengisian lokal mencampur warna dan tidak membentuk daun baru. Uji pencarian patch dedaunan di sekitar lubang. |
| `img_03_mask40.png` | NS membuat warna biru melewati batas horizontal dan garis vertikal membelok (SSIM mask 0,8293). Arah lokal dari empat sisi tidak menentukan titik perpotongan yang jauh. Uji ekstrapolasi garis dari luar mask sebelum mengisi tiap bidang. |
| `img_06_mask25.png` | LaMa memperpanjang papan hijau dan merusak huruf meski LPIPS mask hanya 0,1561. Kemiripan fitur tidak menjamin isi teks. Pertahankan area tulisan atau ambil dari foto pembanding yang terverifikasi, jangan menebak isi rambu. |

**Demo dan keputusan berikutnya.** Uji mask tak beraturan pada astronaut dengan radius 3 dan 15 mengubah hasil Telea dan NS, tetapi keluaran LaMa identik. Data uji tidak masuk ke tabel di atas. Audit menolak data percobaan dan folder final yang kosong. Siapkan 10 pasangan asli, konfirmasi izin, ulangi eksperimen dan jalankan survei baru sebelum menyimpulkan hasil final.

## Entri 4 - 16 Desember 2026 (penetapan data eksperimen)

Pemilik mengonfirmasi bahwa foto dan frame NRP di `data/datagw/` miliknya dan meminta memakai berkas yang tersedia. Ketiga belas JPEG disalin ke `data/raw/` sesuai pemetaan README. Kecocokan SHA-256 dengan masukan entri 3 menjadi dasar penggunaan kembali hasil di `outputs/`. Tidak ada pengukuran waktu baru atau penambahan metadata.

Tujuh foto utama tetap menjadi acuan. Lima pasangan dapat dicocokkan secara visual. Dua foto belum punya frame dan satu frame kursi tidak punya foto utama. Salinan WhatsApp tidak memuat EXIF. Kekurangan ini dicatat terpisah dari hasil eksperimen. Langkah berikutnya adalah mengumpulkan jawaban survei dari minimal lima orang dan merekam demo.

## Entri 5 - 23 Desember 2026 (sepuluh foto)

Foto 09–11 menambah contoh pantulan, bercak, dan goresan. Ketiganya diuji pada perangkat dan konfigurasi yang sama dengan foto 01–07. Enam foto bukti NRP dicatat terpisah. Tidak ada data EXIF pada salinan WhatsApp. Gambar dan kunci enam soal survei tetap sama.

Hasil dua sesi digabung per foto. Dari 90 rekonstruksi, LaMa mendapat LPIPS terendah pada seluruh 30 kombinasi foto dan ukuran mask. Di mask 10%, selisih PSNR LaMa dan Telea sekitar 4,43 dB baik pada mask maupun foto penuh.

Pada 100 pengukuran radius, hasil H5 berubah. Rata-rata LPIPS Telea terendah sekarang pada radius 7 (0,5174), sedangkan Navier-Stokes tetap pada radius 1 (0,4782). Dari radius 7 ke 31, waktu Telea naik dari 0,4443 ke 8,4149 detik dan PSNR naik 0,65 dB. Hasil ini hanya berlaku pada sepuluh foto yang diuji.

## Entri 6 - 24 Desember 2026 (pengumpulan)

- [Presentasi](outputs/CPMK4_5054241038_TC_Final.pdf) membandingkan lima pola jawaban buatan AI dengan kondisi semua jawaban A. LaMa mendapat 17 dari 30 pilihan pada kondisi pertama. Pada kondisi kedua, Navier-Stokes mendapat 20 karena berada di posisi A pada empat soal.
- [Video demo](https://github.com/eycoo/cpmk4-inpainting/releases/tag/video-demo) berdurasi 4 menit 3 detik. PPTX, PDF dan berkas berisi tautan repositori serta video dikumpulkan melalui myITS Classroom.
- [Hipotesis awal](https://github.com/eycoo/cpmk4-inpainting/blob/1d55d7f1cee1deee27ecc6779c18772c82f9090d/HIPOTESIS.md) berasal dari commit lokal 15 Desember sebelum percobaan. Commit itu dipublikasikan terpisah pada 24 Desember. Kondisi data akhir, termasuk keterbatasan EXIF, mengikuti README pada cabang `data-foto`.
