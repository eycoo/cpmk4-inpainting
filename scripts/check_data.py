"""Verifikasi kelengkapan data personal di data/raw/ sebelum menjalankan eksperimen penuh.

Memeriksa:
1. Minimal 10 foto personal (bukan awalan ext_, bukan frame NRP).
2. Setiap foto personal memiliki pasangan frame pendamping kertas NRP + tanggal.
3. Metadata EXIF utuh (Make/Model dan DateTimeOriginal) pada setiap foto asli.
4. Kelengkapan kondisi sulit pada data/mask_config.json (minimal 2 textured dan 1 structural).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import sys
from pathlib import Path

from src.utils import discover_dataset, inspect_exif


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit data personal CPMK 4 (NRP 5054241038).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--mask-config", type=Path, default=Path("data/mask_config.json"))
    args = parser.parse_args()

    ds = discover_dataset(args.data_dir)
    personal = ds["personal"]
    external = ds["external"]
    nrp_map = ds["nrp_map"]
    unpaired = ds["unpaired_nrp"]

    print("=" * 72)
    print(f"AUDIT DATA PERSONAL: {args.data_dir}")
    print("=" * 72)
    print(f"Foto personal ditemukan : {len(personal)} (syarat minimal: 10)")
    print(f"Foto eksternal (ext_)   : {len(external)}")
    if unpaired:
        print(f"[WARN] Frame NRP tanpa pasangan foto utama: {[p.name for p in unpaired]}")

    missing_nrp = []
    missing_exif = []
    print("-" * 72)
    print(f"{'Foto':<22} {'Resolusi':<12} {'Frame NRP':<22} {'EXIF':<10} {'Kamera / Waktu'}")
    print("-" * 72)
    for p in personal:
        exif = inspect_exif(p)
        nrp_path = nrp_map.get(p.name)
        nrp_str = nrp_path.name if nrp_path else "TIDAK ADA"
        if nrp_path is None:
            missing_nrp.append(p.name)
        elif not inspect_exif(nrp_path)["exif_intact"]:
            missing_exif.append(nrp_path.name)
        exif_status = "ADA" if exif["exif_intact"] else "KURANG"
        if not exif["exif_intact"]:
            missing_exif.append(p.name)
        res = f"{exif['width']}x{exif['height']}"
        cam = f"{exif['Make']} {exif['Model']} | {exif['DateTimeOriginal']}".strip(" |")
        print(f"{p.name:<22} {res:<12} {nrp_str:<22} {exif_status:<10} {cam}")

    print("-" * 72)
    ok = not unpaired
    if len({p.stem.lower() for p in personal}) != len(personal):
        print("[FAIL] Nama dasar foto harus unik agar frame dan hasil tidak tertukar.")
        ok = False
    if len(personal) < 10:
        print(f"[FAIL] Jumlah foto personal kurang ({len(personal)}/10).")
        ok = False
    else:
        print(f"[PASS] Jumlah foto personal terpenuhi ({len(personal)} >= 10).")

    if missing_nrp:
        print(f"[FAIL] {len(missing_nrp)} foto belum punya frame pendamping NRP: {missing_nrp}")
        ok = False
    elif personal:
        print("[PASS] Semua foto personal memiliki pasangan frame NRP.")

    if missing_exif:
        print(
            f"[FAIL] {len(missing_exif)} foto kehilangan EXIF (jangan kirim via WA/chat): {missing_exif}"
        )
        ok = False
    elif personal:
        print("[PASS] Informasi kamera dan DateTimeOriginal tersedia pada foto dan frame yang diperiksa.")

    if args.mask_config.exists():
        cfg = json.loads(args.mask_config.read_text(encoding="utf-8"))
        cats = [cfg.get(p.name, cfg.get(p.stem, {})).get("category", "general") for p in personal]
        n_tex = sum(c == "textured" for c in cats)
        n_str = sum(c == "structural" for c in cats)
        print(f"Kategori mask_config.json: textured={n_tex} (min 2), structural={n_str} (min 1)")
        if n_tex < 2 or n_str < 1:
            print("[WARN] Pastikan minimal 2 foto 'textured' dan 1 foto 'structural' di mask_config.json.")
            ok = False
    else:
        print(f"[FAIL] Buat {args.mask_config} untuk mencatat kondisi sulit tiap foto.")
        ok = False

    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
