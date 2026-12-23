"""Evaluasi kuantitatif wajib Track I: PSNR, SSIM, dan LPIPS pada wilayah mask dan seluruh citra."""

from __future__ import annotations

import math

import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.masks import get_mask_bbox


def compute_psnr_full(gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
    """PSNR pada seluruh citra (dB)."""
    mse = float(np.mean((gt_rgb.astype(np.float64) - pred_rgb.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(peak_signal_noise_ratio(gt_rgb, pred_rgb, data_range=255))


def compute_psnr_mask(gt_rgb: np.ndarray, pred_rgb: np.ndarray, mask: np.ndarray) -> float:
    """PSNR khusus pada piksel di dalam wilayah mask (dB)."""
    mask_bool = mask > 0
    if not np.any(mask_bool):
        raise ValueError("Mask kosong saat menghitung PSNR wilayah mask.")
    diff = gt_rgb[mask_bool].astype(np.float64) - pred_rgb[mask_bool].astype(np.float64)
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim_pair(gt_rgb: np.ndarray, pred_rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Hitung (ssim_full, ssim_mask) menggunakan peta SSIM penuh agar konteks tepi mask terjaga."""
    h, w = gt_rgb.shape[:2]
    win_size = min(11, h, w)
    if win_size % 2 == 0:
        win_size -= 1
    win_size = max(3, win_size)

    ssim_full, ssim_map = structural_similarity(
        gt_rgb,
        pred_rgb,
        win_size=win_size,
        channel_axis=2,
        data_range=255,
        full=True,
    )
    mask_bool = mask > 0
    ssim_mask = float(np.mean(ssim_map[mask_bool]))
    return float(ssim_full), ssim_mask


def _rgb_to_lpips_tensor(image_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Konversi citra RGB uint8 [0, 255] ke tensor LPIPS float32 [-1, 1] bentuk [1, 3, H, W]."""
    arr = (image_rgb.astype(np.float32) / 127.5) - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _crop_mask_window(
    gt_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    mask: np.ndarray,
    min_side: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Ambil potongan bounding box mask (diperluas minimal 64x64 agar receptive field LPIPS valid)."""
    h, w = gt_rgb.shape[:2]
    x0, y0, x1, y1 = get_mask_bbox(mask)
    bw, bh = x1 - x0, y1 - y0
    if bw < min_side:
        pad = (min_side - bw + 1) // 2
        x0 = max(0, x0 - pad)
        x1 = min(w, x0 + min_side)
        x0 = max(0, x1 - min_side)
    if bh < min_side:
        pad = (min_side - bh + 1) // 2
        y0 = max(0, y0 - pad)
        y1 = min(h, y0 + min_side)
        y0 = max(0, y1 - min_side)
    return gt_rgb[y0:y1, x0:x1], pred_rgb[y0:y1, x0:x1]


class MetricEvaluator:
    """Evaluator terpadu untuk PSNR, SSIM, dan LPIPS (wilayah mask dan seluruh citra)."""

    def __init__(self, device: torch.device | None = None, lpips_net: str = "alex") -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lpips_net = lpips_net
        self.lpips_fn = lpips.LPIPS(net=lpips_net, verbose=False).to(self.device)
        self.lpips_fn.eval()

    def _compute_lpips(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        t_gt = _rgb_to_lpips_tensor(gt_rgb, self.device)
        t_pred = _rgb_to_lpips_tensor(pred_rgb, self.device)
        with torch.inference_mode():
            val = self.lpips_fn(t_gt, t_pred)
        return float(val.item())

    def evaluate(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        """Hitung seluruh metrik kuantitatif Track I."""
        psnr_full = compute_psnr_full(gt_rgb, pred_rgb)
        psnr_mask = compute_psnr_mask(gt_rgb, pred_rgb, mask)
        ssim_full, ssim_mask = compute_ssim_pair(gt_rgb, pred_rgb, mask)

        lpips_full = self._compute_lpips(gt_rgb, pred_rgb)
        gt_crop, pred_crop = _crop_mask_window(gt_rgb, pred_rgb, mask, min_side=64)
        lpips_mask = self._compute_lpips(gt_crop, pred_crop)

        return {
            "psnr_mask": round(psnr_mask, 4),
            "ssim_mask": round(ssim_mask, 4),
            "lpips_mask": round(lpips_mask, 4),
            "psnr_full": round(psnr_full, 4),
            "ssim_full": round(ssim_full, 4),
            "lpips_full": round(lpips_full, 4),
        }
