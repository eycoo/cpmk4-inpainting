# Hipotesis Eksperimen (Pre-Eksperimen)

- **Nama:** Ahmad Naufal Farras
- **NRP:** 5054241038
- **Mata Kuliah:** EA234503 Visi Komputer (Tugas CPMK 4)
- **Track:** Track I (Inpainting)
- **Penugasan NRP (`038`):**
  - `D1 = 8` (genap): Track I, baseline klasik `cv2.inpaint` Telea (`INPAINT_TELEA`) dan baseline deep learning LaMa pretrained.
  - `D2 = 3` (`3 mod 3 = 0`): Metode pembanding ketiga Navier-Stokes (`cv2.INPAINT_NS`).
  - `D3 = 0` (`0 mod 3 = 0`): Variasi eksperimen mask persegi dengan rasio luas 10%, 25%, dan 40%.
- **Tanggal Penyusunan:** 15 Desember 2026 (sebelum eksperimen dijalankan)

---

## 1. Landasan Singkat Karakteristik Tiga Metode

1. **Telea (`cv2.INPAINT_TELEA`, Fast Marching Method, 2004):**
   Mengisi lubang dari batas luar ke dalam menggunakan *Fast Marching Method* (FMM) dengan rata-rata berbobot piksel tetangga dalam radius `inpaintRadius` (bobot menggabungkan jarak, arah gradien, dan kedekatan terhadap kontur *level-set*). Bersifat lokal dan cepat, tetapi tidak memiliki pemahaman struktur global maupun sintesis tekstur berfrekuensi tinggi.
2. **Navier-Stokes (`cv2.INPAINT_NS`, Bertalmio et al., 2001):**
   Menganalogikan propagasi intensitas citra seperti dinamika fluida 2D: membawa informasi kelancaran (*smoothness* / Laplacian) sepanjang garis isophote (tegak lurus gradien citra) ke dalam daerah hilang sambil menjaga kontinuitas tepi. Lebih berorientasi pada kelanjutan kontur dibanding Telea, tetapi tetap terbatas pada difusi PDE lokal dan sensitif terhadap lebar lubang.
3. **LaMa (Large Mask Inpainting, Suvorov et al., WACV 2022):**
   Menggunakan arsitektur *Fast Fourier Convolutions* (FFC) yang memberikan *image-wide receptive field* sejak lapisan awal, dilatih dengan kombinasi *L1 / reconstruction loss*, *high receptive field perceptual loss* (HRFPL), *adversarial loss* (PatchGAN), dan *feature matching loss*. Mampu merekonstruksi tekstur periodik dan struktur geometris berskala besar pada mask yang luas.

---

## 2. Hipotesis Utama

### H1. Dominasi Metode Berdasarkan Ukuran Mask (10%, 25%, 40%)
- **Prediksi:** Pada semua ukuran mask (10%, 25%, 40%), **LaMa** akan mengungguli Telea dan Navier-Stokes secara signifikan pada **LPIPS** (semakin rendah semakin baik) serta **PSNR** dan **SSIM** di wilayah mask, dan selisih keunggulan LaMa akan **semakin melebar** saat rasio mask naik dari 10% ke 25% dan 40%.
- **Alasan:** Pada lubang 10% yang masih relatif sempit, difusi lokal Telea dan Navier-Stokes masih bisa meminjam warna dari tepi sekitar sehingga degradasi belum terlalu ekstrem pada area polos. Namun pada 25% dan 40%, ukuran lubang jauh melampaui `inpaintRadius` standar (misal 3 piksel), sehingga metode PDE klasik hanya meratakan gradien menjadi kabur (*over-smoothing*) di tengah lubang, sedangkan FFC pada LaMa mampu memanfaatkan konteks seluruh citra.

### H2. Perbandingan Telea vs. Navier-Stokes (Klasik vs. Klasik)
- **Prediksi:** Pada citra dengan **struktur tepi kuat** (garis bangunan, pagar, anak tangga), **Navier-Stokes** diperkirakan sedikit lebih baik atau lebih rapi menjaga arah garis isophote dekat perbatasan mask dibanding Telea, sedangkan pada area bertekstur acak atau ber-noise tinggi, **Telea** cenderung lebih stabil dan sedikit lebih cepat dibanding Navier-Stokes. Namun pada mask 25% dan 40%, keduanya akan sama-sama gagal merekonstruksi isi lubang secara realistis.
- **Alasan:** Persamaan Navier-Stokes secara eksplisit mempropagasi *vorticity*/Laplacian sepanjang garis isophote, tetapi aproksimasi numerik PDE mudah memunculkan artefak riak (*ringing*/smearing) jika gradien di tepi mask ber-noise tinggi.

### H3. Pengaruh Konten Citra (Area Bertekstur vs. Area Memotong Struktur)
- **Prediksi:**
  1. Pada **area bertekstur** (rumput, bata, kain bermotif), Telea dan Navier-Stokes akan gagal total (menghasilkan tambalan buram homogen), sedangkan **LaMa** akan jauh lebih unggul secara perseptual (LPIPS rendah) karena cabang spektral FFC efektif menangkap pola berulang. Meski demikian, **PSNR LaMa pada tekstur acak** bisa saja tidak selalu jauh lebih tinggi dari perkiraan karena piksel tekstur sintetis yang realistis tidak persis sejajar piksel-per-piksel dengan *ground truth*.
  2. Pada **area hilang besar (25% atau 40%) yang memotong struktur** (sudut gedung, garis pagar/tangga), ketiga metode akan mengalami penurunan metrik paling tajam. LaMa diperkirakan masih menyambung garis lurus utama, tetapi berpotensi melengkungkan garis perspektif atau kehilangan objek semantik unik yang seluruhnya tertutup mask.

### H4. Perbedaan Metrik Wilayah Mask vs. Seluruh Citra
- **Prediksi:** Selisih PSNR, SSIM, dan LPIPS antar metode akan tampak **sangat kontras di wilayah mask**, tetapi tampak **lebih rapat di seluruh citra** terutama pada mask 10% (karena 90% piksel identik dengan *ground truth*). Oleh karena itu, metrik wilayah mask lebih diagnostik dibanding metrik seluruh citra.

### H5. Pengaruh Parameter `inpaintRadius` (Ablation Study)
- **Prediksi:** Menaikkan `inpaintRadius` pada Telea dan Navier-Stokes (misal dari 1 ke 3, 7, 15, 31 piksel) akan:
  - Memperhalus artefak garis tipis pada radius sangat kecil (`r = 1`),
  - Mencapai titik optimal di sekitar radius kecil-menengah (`r = 3` hingga `7`),
  - Menurunkan ketajaman (PSNR/SSIM turun, LPIPS naik) dan **meningkatkan waktu komputasi secara drastis** pada radius besar (`r = 15, 31`) karena perataan mencampur warna dari wilayah jauh yang berbeda objek (*color bleeding*).

### H6. Trade-off Waktu Komputasi
- **Prediksi:** Pada GPU (RTX 4060 Laptop), **LaMa** akan berjalan cepat setelah *warm-up* (orde puluhan hingga ratusan milidetik per citra), tetapi pada CPU akan jauh lebih lambat dibanding Telea dan Navier-Stokes. Di antara metode klasik pada CPU, **Telea** diperkirakan lebih cepat daripada **Navier-Stokes** untuk ukuran mask dan radius yang sama.

---

## 3. Rencana Verifikasi Pasca-Eksperimen

Setelah seluruh 10 foto personal (beserta frame NRP dan EXIF utuh) diproses melalui `python run_all.py`, setiap hipotesis `H1` hingga `H6` di atas akan dibandingkan secara objektif terhadap tabel metrik kuantitatif, kurva ablation, grid visual + zoom, serta hasil voting responden, lalu dicatat mana yang **terkonfirmasi**, **terkonfirmasi sebagian**, atau **terbantahkan** beserta penjelasan teoritisnya.
