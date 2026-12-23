"""Bangkitkan data uji (citra bawaan scikit-image, berawalan ext_) untuk smoke test pipeline.

Data ini HANYA untuk menguji bahwa kode berjalan; bukan data personal dan tidak dipakai di laporan.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage import data

OUT = Path(__file__).resolve().parent / "smoke_data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    samples = {
        "ext_astronaut.jpg": data.astronaut(),
        "ext_coffee.jpg": data.coffee(),
        "ext_chelsea.jpg": data.chelsea(),
        "ext_brick.jpg": np.repeat(data.brick()[..., None], 3, axis=2),
    }
    for name, arr in samples.items():
        Image.fromarray(arr).save(OUT / name, quality=95)

    # Mask goresan tak beraturan untuk menguji demo_live.py dengan mask non-persegi
    h, w = data.astronaut().shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 3), 40, 255, -1)
    cv2.line(mask, (50, h - 60), (w - 50, h - 120), 255, 18)
    Image.fromarray(mask).save(OUT / "mask_astronaut.png")
    print(f"[OK] Data uji tersimpan di {OUT}")

    # Simulasi struktur data personal (img_XX + img_XX_nrp + mask_config) untuk menguji
    # kolase, pemasangan frame NRP, kategori, dan paket survei. Tanpa EXIF, jadi check_data
    # memang harus melaporkan FAIL untuk EXIF dan jumlah foto.
    pers = OUT.parent / "smoke_personal"
    pers.mkdir(parents=True, exist_ok=True)
    config = {}
    cats = ["textured", "general", "general", "textured"]
    for idx, (arr, cat) in enumerate(zip(samples.values(), cats), start=1):
        Image.fromarray(arr).save(pers / f"img_{idx:02d}.jpg", quality=95)
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.putText(frame, "5054241038", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        cv2.putText(frame, "15-12-2026", (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        if idx != 4:  # sengaja satu foto tanpa frame NRP
            Image.fromarray(frame).save(pers / f"img_{idx:02d}_nrp.jpg")
        config[f"img_{idx:02d}.jpg"] = {"category": cat, "center_xy": [0.5, 0.5]}
    config["img_02.jpg"] = {"category": "structural", "center_xy": [0.55, 0.4]}
    import json
    (OUT.parent / "smoke_mask_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[OK] Data personal simulasi tersimpan di {pers}")


if __name__ == "__main__":
    main()
