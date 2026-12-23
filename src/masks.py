"""Generator mask persegi (10%, 25%, 40%) sesuai D3=0 dan loader mask eksternal."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

DEFAULT_AREA_RATIOS = (0.10, 0.25, 0.40)


def generate_square_mask(
    height: int,
    width: int,
    area_ratio: float,
    center_xy: tuple[float, float] = (0.5, 0.5),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bangkitkan mask persegi biner (255 = area hilang) dengan rasio luas tertentu.

    Luas target = area_ratio * height * width, sehingga panjang sisi persegi
    s = round(sqrt(area_ratio * height * width)). Jika citra sangat memanjang
    sehingga s melebihi sisi terpendek citra, s dibatasi agar tetap berada di
    dalam batas citra dan rasio aktual dicatat secara transparan.
    """
    if not (0.0 < area_ratio < 1.0):
        raise ValueError(f"area_ratio harus di antara 0 dan 1, diterima: {area_ratio}")

    total_pixels = height * width
    target_side = int(round(math.sqrt(area_ratio * total_pixels)))
    max_side = max(1, min(height, width) - 2)
    side = max(4, min(target_side, max_side))

    cx = int(round(np.clip(center_xy[0], 0.0, 1.0) * width))
    cy = int(round(np.clip(center_xy[1], 0.0, 1.0) * height))

    x0 = max(0, min(width - side, cx - side // 2))
    y0 = max(0, min(height - side, cy - side // 2))
    x1 = x0 + side
    y1 = y0 + side

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255

    actual_ratio = float(np.count_nonzero(mask)) / float(total_pixels)
    meta = {
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
        "side": int(side),
        "target_ratio": float(area_ratio),
        "actual_ratio": round(actual_ratio, 5),
        "clamped": side != target_side,
    }
    return mask, meta


def load_binary_mask(
    mask_path: Path,
    target_shape: tuple[int, int] | None = None,
    invert: bool = False,
    threshold: int = 127,
) -> np.ndarray:
    """Muat mask eksternal (unseen input) menjadi array uint8 biner {0, 255}."""
    with Image.open(mask_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode == "RGBA":
            arr = np.asarray(img, dtype=np.uint8)
            rgb_gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
            alpha = arr[:, :, 3]
            # Jika citra mask disimpan menggunakan kanal alpha transparan
            if rgb_gray.min() == rgb_gray.max() and alpha.min() != alpha.max():
                gray = alpha
            else:
                gray = rgb_gray
        else:
            gray = np.asarray(img.convert("L"), dtype=np.uint8)

    if target_shape is not None:
        th, tw = target_shape
        if gray.shape != (th, tw):
            gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_NEAREST)

    cutoff = 0 if gray.max() == 1 else threshold
    binary = np.where(gray > cutoff, 255, 0).astype(np.uint8)
    if invert:
        binary = 255 - binary
    active = np.count_nonzero(binary)
    if active == 0 or active == binary.size:
        raise ValueError(f"Mask {mask_path} harus memuat area hilang dan area yang dipertahankan.")
    return binary


def get_mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Kembalikan bounding box (x0, y0, x1, y1) eksklusif dari piksel mask > 0."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Mask tidak memiliki piksel aktif.")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def apply_mask_preview(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    fill_color: tuple[int, int, int] = (245, 245, 245),
    border_color: tuple[int, int, int] | None = (213, 94, 0),
) -> np.ndarray:
    """Visualisasikan citra masukan yang telah diberi mask untuk tampilan grid."""
    out = image_rgb.copy()
    mask_bool = mask > 0
    out[mask_bool] = np.array(fill_color, dtype=np.uint8)
    if border_color is not None:
        contours, _ = cv2.findContours(
            (mask_bool.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        thickness = max(1, int(round(min(out.shape[:2]) / 250.0)))
        cv2.drawContours(out, contours, -1, border_color, thickness=thickness)
    return out
