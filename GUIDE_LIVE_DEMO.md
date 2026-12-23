# Panduan Live Demo dan Tanya Jawab (K1, bobot 50%)

Format asesmen: dosen memberi **citra dan mask baru** (±4 menit), Anda menjalankan pipeline, mengubah **1 parameter** atas permintaan dosen, dan menjelaskan dampaknya. Lalu tanya jawab kode dan teori (±6 menit).

## 1. Checklist Sebelum Masuk Ruangan

- [ ] `python scripts/download_models.py` sudah dijalankan (`weights/big-lama.pt` ada, cache LPIPS ada). Laptop bisa offline setelah ini.
- [ ] Jalankan `python tests/make_smoke_data.py`, lalu coba `python demo_live.py --image tests/smoke_data/ext_astronaut.jpg --mask tests/smoke_data/mask_astronaut.png --image-is-gt`.
- [ ] Laptop tersambung charger (GPU laptop melambat saat mode baterai, waktu LaMa bisa berubah).

## 2. Perintah yang Dipakai Saat Demo

```bash
# Dasar: citra + mask dari dosen
python demo_live.py --image <citra> --mask <mask>

# Jika citra dari dosen masih utuh (mask belum diterapkan), hitung metrik terhadap citra itu sendiri
python demo_live.py --image <citra> --mask <mask> --image-is-gt

# Jika dosen memberi citra asli terpisah
python demo_live.py --image <citra_rusak> --mask <mask> --gt <citra_asli>

# Mask dengan area hilang berwarna hitam (bukan putih)
python demo_live.py --image <citra> --mask <mask> --invert-mask
```

Keluaran ada di `outputs/live_demo/` (`comparison_grid.png`, hasil per metode, `summary.json`). Buka `comparison_grid.png` untuk ditunjukkan.

## 3. Parameter yang Mungkin Diminta Diubah dan Prediksi Dampaknya

| Parameter | Contoh | Prediksi (jelaskan SEBELUM menjalankan) |
|---|---|---|
| `--radius` | `1`, `3`, `15`, `31` | Hanya memengaruhi Telea dan NS. Radius = lingkungan piksel yang dipakai untuk mengisi tiap titik batas. Radius kecil: tepi lebih tajam tapi bisa berbintik. Radius besar: warna dari wilayah jauh ikut tercampur (*color bleeding*), hasil makin kabur, waktu naik. LaMa tidak berubah. |
| `--max-size` | `512`, `0` (asli) | Resolusi lebih besar: lubang dalam piksel ikut membesar. Telea/NS makin kabur di tengah lubang karena difusi harus menempuh jarak lebih jauh. LaMa dilatih di ~256-512 px, sehingga di resolusi tinggi tekstur bisa berulang atau muncul artefak, waktu naik. |
| `--no-composite` | | Output LaMa tidak ditempel kembali ke piksel asli di luar mask. Metrik seluruh citra turun sedikit karena encoder-decoder tidak merekonstruksi piksel luar mask secara sempurna. |
| `--device cpu` | | Telea/NS tidak berubah (selalu CPU). LaMa jauh lebih lambat (orde detik). |
| `--method` | `telea` | Hanya menjalankan satu metode. |

## 4. Peta Kode untuk Tanya Jawab

| Pertanyaan yang mungkin | Lokasi kode |
|---|---|
| "Di mana Telea dipanggil? Apa arti argumen ketiga?" | `src/inpainting.py`, `inpaint_telea()`: `cv2.inpaint(bgr, mask, radius, cv2.INPAINT_TELEA)`; argumen ketiga = `inpaintRadius` |
| "Kenapa dikonversi ke BGR?" | OpenCV menyimpan citra dalam urutan BGR; konversi agar kanal tidak tertukar |
| "Bagaimana input LaMa disiapkan?" | `LamaInpainter.inpaint()`: citra dinormalisasi ke [0,1], mask biner {0,1}, di-*pad* ke kelipatan 8 (karena downsampling encoder) lalu dipotong kembali |
| "Kenapa hasil LaMa ditempel ke citra asli?" | `composite_known=True`: piksel di luar mask diketahui, jadi hanya isi lubang yang diambil dari model |
| "Kenapa `optimized_execution(False)`?" | Lihat `AI_DECLARATION.md` Kasus 1: JIT TorchScript kompilasi ulang tiap ukuran input berubah |
| "Bagaimana mask 10/25/40% dibuat?" | `src/masks.py`, `generate_square_mask()`: sisi = `round(sqrt(r * H * W))`, rasio aktual dicatat di tabel |
| "PSNR di wilayah mask dihitung bagaimana?" | `src/metrics.py`, `compute_psnr_mask()`: MSE hanya pada piksel `mask > 0`, lalu `10 log10(255^2 / MSE)` |
| "SSIM mask?" | `compute_ssim_pair()`: peta SSIM penuh (jendela 11x11) dihitung dulu, lalu dirata-rata pada piksel mask, agar jendela di tepi mask tetap melihat konteks |
| "LPIPS mask?" | Potong *bounding box* mask (min 64x64 agar jaringan AlexNet punya konteks cukup), lalu LPIPS pada potongan. Untuk mask persegi, potongan = mask itu sendiri |
| "Kenapa metrik seluruh citra jauh lebih tinggi?" | Piksel di luar mask identik dengan GT (karena komposit), jadi metrik seluruh citra terdilusi; makin kecil mask, makin besar dilusinya |

## 5. Teori Singkat yang Harus Dikuasai

- **Telea (2004):** *Fast Marching Method*. Piksel batas lubang diproses berurutan dari luar ke dalam berdasarkan jarak ke batas. Setiap piksel diisi rata-rata berbobot tetangga yang sudah diketahui dalam radius `r`; bobot = faktor arah (sejajar normal batas), jarak geometris, dan jarak *level set*.
- **Navier-Stokes (Bertalmio, Bertozzi, Sapiro 2001):** Intensitas citra dianggap *stream function* fluida inkompresibel. Laplacian (kehalusan) dipropagasi sepanjang isophote (arah tegak lurus gradien), sehingga garis tepi cenderung diteruskan ke dalam lubang. Diselesaikan iteratif dengan difusi anisotropik.
- **Kenapa keduanya gagal pada lubang besar:** keduanya hanya menyebarkan informasi lokal dari batas (difusi PDE). Tidak ada sintesis tekstur, sehingga tengah lubang lebar menjadi gradasi halus (blur).
- **LaMa (Suvorov et al., WACV 2022):** *Fast Fourier Convolution* (FFC): sebagian kanal diproses di domain frekuensi (FFT 2D, konvolusi 1x1, inverse FFT), sehingga *receptive field* mencakup seluruh citra sejak lapisan awal. Dilatih dengan mask besar dan agresif. Loss: adversarial (PatchGAN), *high receptive field perceptual loss* (HRFPL, berbasis ResNet50 dilated segmentation), feature matching, dan L1 pada piksel yang diketahui.
- **Pengaruh desain loss (Sub-CPMK 4.3)**. Saat beberapa isi lubang sama-sama mungkin, minimisasi L2 per piksel mengarah ke rata-rata bersyarat, sedangkan L1 ke median bersyarat. Keduanya bisa menghilangkan detail. Loss perseptual membandingkan fitur, dan loss adversarial mendorong tambalan tampak wajar. Tekstur yang meyakinkan tetap bisa berbeda dari acuan. Eksperimen ini memakai bobot jadi, bukan ablation komponen loss.
- **PSNR vs. LPIPS:** PSNR menghukum setiap pergeseran piksel, sehingga hasil buram bisa mendapat PSNR lumayan. LPIPS membandingkan fitur jaringan dalam dan lebih selaras dengan persepsi manusia.
- **Etika:** inpainting bisa dipakai untuk memalsukan bukti foto (menghapus orang/objek). Data personal dengan izin, berlabel jelas, dan hasil manipulasi tidak disajikan sebagai foto asli.

## 6. Contoh latihan demo 7 menit 30 detik

[Video yang dikumpulkan](https://github.com/eycoo/cpmk4-inpainting/releases/tag/video-demo) berdurasi 4 menit 3 detik. Jadwal berikut dipakai untuk latihan yang lebih panjang.

Tampilkan wajah dan suara sendiri beserta layar. Siapkan bobot dan cache sebelum merekam. Contoh berikut memakai foto panel 03 dari `data/datagw/` yang disalin ke `data/raw/` beserta mask hasil `run_all.py`. Jelaskan bahwa salinan WhatsApp tidak menyimpan EXIF. Gunakan batas resolusi yang sama agar ukuran piksel mask tidak berubah.

```bash
python demo_live.py --image data/raw/img_03.jpg --mask outputs/images/img_03/mask_25pct/mask.png --max-size 768 --image-is-gt --radius 3 --output outputs/demo_r3
python demo_live.py --image data/raw/img_03.jpg --mask outputs/images/img_03/mask_25pct/mask.png --max-size 768 --image-is-gt --radius 15 --output outputs/demo_r15
```

| Waktu | Tunjukkan dan jelaskan dengan kata-kata sendiri |
|---|---|
| 0.00–0.45 | Nama, NRP, alasan memilih tiga metode dan luas mask. |
| 0.45–1.30 | Buka foto utuh dan mask. Putih menandai bagian yang harus dipulihkan. Tampilkan posisi garis yang terpotong. |
| 1.30–2.30 | Jalankan perintah pertama di layar. Buka `comparison_grid.png` dan `summary.json`. Sebut perangkat dan bedakan waktu metode dari waktu memuat model. |
| 2.30–4.00 | Buka `src/inpainting.py` dan telusuri `inpaint_telea` baris demi baris sesuai uraian di bawah. |
| 4.00–5.15 | Prediksi efek radius 15 sebelum menjalankan perintah kedua. Bandingkan tepi, LPIPS mask dan waktu. Radius tidak masuk ke LaMa. |
| 5.15–6.45 | Tunjukkan tabel final, satu contoh kegagalan dan rekap jawaban buatan AI. Bedakan jumlah pilihan dari skor LPIPS. |
| 6.45–7.30 | Simpulkan batas eksperimen, izin foto, risiko manipulasi dan bantuan AI. |

### Menjelaskan `inpaint_telea` dari atas ke bawah

1. Argumen `image_rgb`, `mask`, `radius` memisahkan foto, lokasi lubang, dan jarak pencarian tetangga dalam piksel.
2. `_ensure_binary_mask` mengubah nilai positif menjadi 255 dan sisanya 0 dalam satu kanal `uint8`. Warna putih pada gambar pratinjau bukan masukan penentu lubang.
3. `cv2.cvtColor` menukar kanal RGB ke BGR mengikuti konvensi OpenCV.
4. `time.perf_counter()` menandai awal pengukuran setelah persiapan input.
5. `cv2.inpaint` memakai mask dan radius bertipe `float`. Flag `INPAINT_TELEA` memilih pengisian dari batas ke dalam. Untuk pembanding klasik, `inpaint_ns` mengganti flag menjadi `INPAINT_NS`.
6. Selisih waktu mencakup panggilan inpainting, bukan baca file, konversi warna, hitung metrik, atau simpan gambar.
7. Konversi BGR ke RGB mengembalikan urutan kanal yang diharapkan penampil dan evaluator.
8. `return` mengirim citra hasil dan durasi dalam detik.

Jika bagian luar mask identik dengan acuan dan fraksi luas mask aktual adalah `p`, maka `MSE_full = p × MSE_mask`. Karena itu `PSNR_full = PSNR_mask - 10 log10(p)`. Pada mask 10% setiap metode mendapat tambahan sekitar 10 dB. **Selisih antarmetode dalam dB tidak mengecil** pada mask yang sama. SSIM dan LPIPS tidak mengikuti rumus tersebut.
