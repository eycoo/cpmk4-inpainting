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
