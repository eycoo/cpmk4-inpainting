"""Implementasi 3 metode wajib Track I (NRP 5054241038): Telea, Navier-Stokes, dan LaMa."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT_LAMA_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "big-lama.pt"


def _ensure_binary_mask(mask: np.ndarray) -> np.ndarray:
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def inpaint_telea(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    radius: int = 3,
) -> tuple[np.ndarray, float]:
    """Inpainting klasik berbasis Fast Marching Method (Telea, 2004)."""
    mask_u8 = _ensure_binary_mask(mask)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    res_bgr = cv2.inpaint(bgr, mask_u8, float(radius), cv2.INPAINT_TELEA)
    elapsed = time.perf_counter() - t0
    res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
    return res_rgb, elapsed


def inpaint_ns(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    radius: int = 3,
) -> tuple[np.ndarray, float]:
    """Inpainting klasik berbasis PDE Navier-Stokes / isophote (Bertalmio et al., 2001)."""
    mask_u8 = _ensure_binary_mask(mask)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    res_bgr = cv2.inpaint(bgr, mask_u8, float(radius), cv2.INPAINT_NS)
    elapsed = time.perf_counter() - t0
    res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
    return res_rgb, elapsed


def _pad_to_modulo(arr: np.ndarray, modulo: int = 8) -> tuple[np.ndarray, int, int]:
    """Pad array HxW atau HxWxC ke kelipatan modulo agar dimensi sesuai encoder-decoder LaMa."""
    h, w = arr.shape[:2]
    pad_h = (modulo - h % modulo) % modulo
    pad_w = (modulo - w % modulo) % modulo
    if pad_h == 0 and pad_w == 0:
        return arr, 0, 0
    mode = "reflect" if (h > pad_h and w > pad_w) else "edge"
    if arr.ndim == 3:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    else:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode=mode)
    return padded, pad_h, pad_w


class LamaInpainter:
    """Wrapper inferensi TorchScript untuk LaMa pretrained (Fast Fourier Convolutions)."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_LAMA_WEIGHTS,
        device: torch.device | None = None,
        pad_modulo: int = 8,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Bobot LaMa tidak ditemukan di {self.weights_path}. "
                "Jalankan 'python scripts/download_models.py' terlebih dahulu."
            )
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pad_modulo = pad_modulo
        self.model = torch.jit.load(str(self.weights_path), map_location=self.device)
        self.model.eval()
        self._warmed_up = False

    def warmup(self, size: int = 256) -> None:
        """Satu inferensi dummy agar inisialisasi konteks CUDA tidak masuk ke waktu ukur citra pertama."""
        if self._warmed_up:
            return
        dummy_img = np.zeros((size, size, 3), dtype=np.uint8)
        dummy_mask = np.zeros((size, size), dtype=np.uint8)
        dummy_mask[size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = 255
        self.inpaint(dummy_img, dummy_mask)
        self._warmed_up = True

    def inpaint(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        composite_known: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Jalankan inpainting LaMa dan kembalikan (citra_RGB_uint8, waktu_detik)."""
        orig_h, orig_w = image_rgb.shape[:2]
        mask_u8 = _ensure_binary_mask(mask)

        img_pad, _, _ = _pad_to_modulo(image_rgb, self.pad_modulo)
        mask_pad, _, _ = _pad_to_modulo(mask_u8, self.pad_modulo)

        img_tensor = (
            torch.from_numpy(img_pad.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        mask_tensor = (
            torch.from_numpy((mask_pad > 0).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        # Profiling executor TorchScript mengoptimasi ulang graf setiap ukuran input berubah
        # (terukur ~4 detik vs ~0,1 detik steady-state pada RTX 4060), sehingga waktu proses
        # per citra menjadi tidak representatif. Optimisasi JIT dimatikan agar pengukuran stabil.
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            pred = self.model(img_tensor, mask_tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        pred_np = pred[0].detach().cpu().permute(1, 2, 0).numpy()
        # TorchScript big-lama umumnya mengeluarkan rentang [0, 255]; deteksi otomatis jika [0, 1]
        if float(pred_np.max()) <= 1.5:
            pred_np = pred_np * 255.0
        pred_rgb = np.clip(np.round(pred_np[:orig_h, :orig_w, :]), 0, 255).astype(np.uint8)

        if composite_known:
            mask_bool = (mask_u8 > 0)[..., None]
            pred_rgb = np.where(mask_bool, pred_rgb, image_rgb)

        return pred_rgb, elapsed
