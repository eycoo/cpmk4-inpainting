# AI Usage Declaration

- **Nama:** Ahmad Naufal Farras
- **NRP:** 5054241038
- **Mata Kuliah:** EA234503 Visi Komputer, Tugas CPMK 4 (Track I: Inpainting)

## 1. Tabel Deklarasi

| Kolom | Isi |
|---|---|
| **Alat** | Antigravity CLI (agen koding Google), model Gemini 4 Neon (High) dan Claude Opus 5.5 (High), Desember 2026 |
| **Tujuan** | Membaca spesifikasi tugas dan menghitung penugasan NRP; menyusun kerangka repositori; menulis draf modul inpainting (Telea, Navier-Stokes, wrapper TorchScript LaMa), metrik (PSNR/SSIM/LPIPS), visualisasi, `run_all.py`, `demo_live.py`, skrip audit data dan rekap survei; menyusun draf `HIPOTESIS.md`, `README.md`, `LOGBOOK.md` |
| **Prompt utama** | "pahami task yg ada, namaku Ahmad Naufal Farras NRP 5054241038" lalu "kerjain" dan "lanjutin" (AI diberi PDF `Tugas_CPMK4_Visi_Komputer_16.pdf`) |
| **Bagian dari AI** | `src/utils.py`, `src/masks.py`, `src/inpainting.py`, `src/metrics.py`, `src/visualization.py`, `run_all.py`, `demo_live.py`, `scripts/download_models.py`, `scripts/check_data.py`, `scripts/tally_survey.py`, `tests/make_smoke_data.py`, draf awal `HIPOTESIS.md`, `README.md`, `LOGBOOK.md`, `GUIDE_LIVE_DEMO.md` (seluruhnya draf, lihat kolom berikut) |
| **Yang Anda ubah** | Perubahan mandiri mahasiswa belum dikonfirmasi. Koreksi oleh asisten dicatat terpisah di bawah dan bukan klaim pekerjaan mandiri. |

### Bantuan lanjutan, 15 Desember 2026

| Kolom | Isi |
|---|---|
| Alat | omp, model OpenAI Codex GPT-6.3 Astra (`openai-codex/gpt-6.3-astra`) |
| Prompt utama | “lanjutkan tugas ku hingga selesai” |
| Tujuan | Memeriksa data, menjalankan percobaan awal, membandingkan H1–H6, menyiapkan survei, presentasi percobaan, dan panduan video. |
| Bagian dari AI | `data/mask_config.json`, pemetaan salinan, `src/utils.py` bagian `inspect_exif`, `scripts/check_data.py` bagian audit frame dan kategori, `src/masks.py` dan `demo_live.py` bagian input mask, `run_all.py` bagian ZIP survei, `scripts/tally_survey.py` bagian validasi dan rekap. Juga README, logbook entri 3, panduan demo bagian 5–6 dan draf slide 1–14. |
| Koreksi oleh AI | Memisahkan foto tanpa EXIF dari data final, memeriksa tanggal pemotretan dan frame, menolak jawaban kosong atau berulang berdasarkan ID, memperbaiki penjelasan L1/L2, serta membandingkan prediksi H4 dengan angka aktual. |
| Batas bantuan | Tidak ada pembuatan EXIF, suara responden, persetujuan, rekaman wajah atau klaim tinjauan mandiri mahasiswa. |

### Penetapan data, 16 Desember 2026

Dengan prompt “pakai yg ada aja di datagw itu foto asli ku beserta nrp”, pemilik mengonfirmasi sumber data dan memilih memakai foto yang tersedia. Asisten omp (OpenAI Codex GPT-6.3 Astra) mencocokkan berkas berdasarkan SHA-256, menyalin data dan hasil ke folder standar, serta menyesuaikan README, logbook, panduan demo dan presentasi. Asisten tidak menambah foto, EXIF atau jawaban survei.

### Penambahan tiga foto, 23 Desember 2026

Pemilik menambahkan tiga foto dan meminta pemeriksaan kelengkapan serta penyesuaian presentasi. Asisten omp menempatkan mask, menjalankan eksperimen tambahan, menggabungkan hasil kedua sesi, dan memperbarui notebook serta slide TC. Penilaian gambar oleh AI disimpan terpisah dan tidak dihitung sebagai suara responden.

### Survei visual dan demo, 23–24 Desember 2026

Atas permintaan untuk membuat lima pola jawaban dan memasukkannya ke presentasi, asisten omp menyusun [30 pilihan](outputs/survey/simulasi_5_responden.csv) untuk enam soal. Slide 15 memuat rekap pilihan buatan AI, bukan respons manusia dari Google Forms. Slide 16 membandingkannya dengan kondisi semua jawaban A. Rekap tidak memuat nama atau alamat email.

Asisten juga menyusun notebook ringkas, membantu menguji antarmuka demo, menyesuaikan `scripts/tally_survey.py`, memeriksa kecocokan angka pada slide, serta menyiapkan berkas untuk Classroom dan GitHub. Mahasiswa menyediakan foto, menentukan data yang dipakai dan merekam video demo.

## 2. Contoh Saran AI yang Salah atau Kurang Tepat (Wajib)

### Kasus 1: Waktu proses LaMa terukur ~40x lebih lambat dari kenyataan

- **Saran AI:** Versi awal `LamaInpainter` (di `src/inpainting.py`) melakukan satu kali *warm-up* pada citra dummy 256x256, lalu mengukur waktu inferensi dengan `time.perf_counter()` di dalam `torch.inference_mode()`. AI menganggap satu *warm-up* sudah cukup agar waktu yang dilaporkan mencerminkan kecepatan model.
- **Cara mendeteksi:** Smoke test `demo_live.py` pada citra 512x512 melaporkan LaMa **4,36 detik**, padahal Telea dan Navier-Stokes hanya ~0,02 detik dan GPU RTX 4060 aktif. Angka ini tidak masuk akal untuk model ~51 juta parameter, sehingga dibuat tes profil: memanggil `inpaint()` berulang dengan beberapa ukuran input. Hasilnya:

  | Ukuran input | Panggilan ke-1 | ke-2 | ke-3 |
  |---|---|---|---|
  | 512x512 | 4,18 s | 3,21 s | 0,18 s |
  | 768x512 | 0,23 s | 4,57 s | 0,30 s |

  Polanya menunjukkan *profiling executor* TorchScript mengompilasi ulang graf setiap kali ukuran input berubah. Karena foto personal punya ukuran yang berbeda-beda, hampir setiap citra di `run_all.py` akan terkena biaya kompilasi ini dan tabel waktu proses menjadi salah.
- **Cara memperbaiki:** Inferensi dibungkus `torch.jit.optimized_execution(False)`. Setelah perbaikan, waktu stabil di ~0,09 s (512x512), ~0,12 s (768x512), dan ~0,47 s (1024x768, panggilan pertama ukuran baru). Komentar penjelasan ditambahkan di kode agar alasan perubahan bisa dijelaskan saat demo.
- **Pelajaran:** Angka benchmark dari kode yang ditulis AI harus diperiksa kewajarannya, bukan diterima begitu saja.

### Kasus 2. Prediksi selisih PSNR yang keliru

Draf H4 buatan AI memperkirakan bahwa selisih semua metrik akan mengecil pada seluruh foto. Pada tujuh foto awal dengan mask 10%, selisih PSNR LaMa dan Telea di mask adalah 24,1879 − 20,9612 = 3,2267 dB. Pada seluruh foto selisihnya 34,2013 − 30,9746 = 3,2267 dB juga. Setelah tiga foto ditambahkan, selisih pada kedua cakupan menjadi sekitar 4,43 dB.

Jika piksel luar mask sama dengan acuan, MSE seluruh foto adalah MSE mask dikali fraksi luas mask. Dalam skala desibel, setiap metode mendapat tambahan yang sama. Asisten memeriksa hubungan ini pada 63 baris hasil, lalu mencatat koreksi di logbook dan panduan demo. `HIPOTESIS.md` tetap seperti sebelum eksperimen.
