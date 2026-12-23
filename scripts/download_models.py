"""Unduh bobot model pretrained LaMa (big-lama.pt) dan cache bobot LPIPS.

Sesuai ketentuan tugas CPMK 4, bobot model pretrained tidak di-commit ke Git;
cukup jalankan skrip ini satu kali sebelum menjalankan run_all.py atau demo_live.py.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "big-lama.pt"

LAMA_URLS = [
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
]
MIN_EXPECTED_BYTES = 180_000_000  # ~196 MB


class _DownloadProgressBar(tqdm):
    def update_to(self, blocks: int = 1, block_size: int = 1, total_size: int | None = None) -> None:
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_lama(target_path: Path = DEFAULT_WEIGHTS_PATH, force: bool = False) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and not force:
        size = target_path.stat().st_size
        if size >= MIN_EXPECTED_BYTES:
            print(f"[OK] Bobot LaMa sudah tersedia: {target_path} ({size / 1e6:.1f} MB)")
            return target_path
        print(f"[WARN] File {target_path} terlalu kecil ({size} bytes), mengunduh ulang...")

    tmp_path = target_path.with_suffix(".pt.tmp")
    last_err: Exception | None = None
    for url in LAMA_URLS:
        print(f"[INFO] Mengunduh big-lama.pt dari: {url}")
        try:
            with _DownloadProgressBar(unit="B", unit_scale=True, unit_divisor=1024, miniters=1, desc="big-lama.pt") as pbar:
                urllib.request.urlretrieve(url, filename=tmp_path, reporthook=pbar.update_to)
            size = tmp_path.stat().st_size
            if size < MIN_EXPECTED_BYTES:
                raise RuntimeError(f"Ukuran unduhan tidak valid ({size} bytes).")
            shutil.move(str(tmp_path), str(target_path))
            digest = sha256_file(target_path)
            print(f"[OK] Selesai: {target_path} ({size / 1e6:.1f} MB, SHA256={digest[:16]}...)")
            return target_path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"[WARN] Gagal dari {url}: {exc}")

    raise RuntimeError(f"Gagal mengunduh big-lama.pt dari semua mirror. Error terakhir: {last_err}")


def warm_lpips_cache(net: str = "alex") -> None:
    try:
        import lpips
    except ImportError:
        print("[WARN] Paket lpips belum terpasang. Jalankan: pip install -r requirements.txt")
        return
    print(f"[INFO] Memastikan cache bobot LPIPS ({net}) tersedia...")
    _ = lpips.LPIPS(net=net)
    print(f"[OK] Cache bobot LPIPS ({net}) siap.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Unduh bobot pretrained LaMa (big-lama.pt) dan cache LPIPS.")
    parser.add_argument("--output", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Path tujuan file big-lama.pt")
    parser.add_argument("--force", action="store_true", help="Unduh ulang meskipun file sudah ada")
    parser.add_argument("--skip-lpips", action="store_true", help="Lewati pre-cache bobot LPIPS")
    args = parser.parse_args()

    download_lama(args.output, force=args.force)
    if not args.skip_lpips:
        warm_lpips_cache("alex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
