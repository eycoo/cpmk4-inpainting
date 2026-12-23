"""CLI Live Demo Unseen Input untuk asesmen langsung CPMK 4 (Track I - NRP 5054241038).

Contoh pemakaian:
    python demo_live.py --image unseen.jpg --mask unseen_mask.png --radius 3 --output outputs/live_demo
    python demo_live.py --image unseen.jpg --mask unseen_mask.png --radius 15 --image-is-gt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.inpainting import DEFAULT_LAMA_WEIGHTS, LamaInpainter, inpaint_ns, inpaint_telea
from src.masks import apply_mask_preview, load_binary_mask
from src.metrics import MetricEvaluator
from src.utils import get_device, get_device_info, load_image_rgb, save_image_rgb, set_seed
from src.visualization import METHOD_ORDER, save_comparison_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Demo Unseen Input: Inpainting Telea, Navier-Stokes, dan LaMa (NRP 5054241038)."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path citra masukan")
    parser.add_argument("--mask", type=Path, required=True, help="Mask biner 0/1 atau 0/255, putih = area hilang")
    parser.add_argument("--gt", type=Path, default=None, help="Path citra ground truth opsional untuk hitung metrik")
    parser.add_argument(
        "--image-is-gt",
        action="store_true",
        help="Gunakan --image sendiri sebagai ground truth (jika citra masukan belum rusak sebelum dimask)",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=3,
        help="Parameter inpaintRadius (piksel) untuk Telea dan Navier-Stokes (default: 3)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=("all", "telea", "ns", "lama"),
        help="Metode yang dijalankan (default: all)",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1024,
        help="Batas sisi terpanjang citra (0 = gunakan resolusi asli, default: 1024)",
    )
    parser.add_argument(
        "--invert-mask",
        action="store_true",
        help="Balik mask jika area hilang pada file mask berwarna hitam (0) bukan putih (255)",
    )
    parser.add_argument(
        "--no-composite",
        action="store_true",
        help="Jangan tempel ulang piksel luar mask pada output LaMa (untuk demonstrasi efek komposit)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_LAMA_WEIGHTS, help="Path bobot big-lama.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/live_demo"), help="Direktori keluaran")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    dev_info = get_device_info(device)

    if not args.image.exists():
        print(f"[ERROR] Citra tidak ditemukan: {args.image}", file=sys.stderr)
        return 1
    if not args.mask.exists():
        print(f"[ERROR] Mask tidak ditemukan: {args.mask}", file=sys.stderr)
        return 1

    max_size = args.max_size if args.max_size > 0 else None
    image_rgb = load_image_rgb(args.image, max_size=max_size)
    h, w = image_rgb.shape[:2]
    try:
        mask = load_binary_mask(args.mask, target_shape=(h, w), invert=args.invert_mask)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    mask_ratio = 100.0 * float(np.count_nonzero(mask)) / float(h * w)

    gt_rgb: np.ndarray | None = None
    if args.gt is not None:
        gt_rgb = load_image_rgb(args.gt, max_size=max_size)
        if gt_rgb.shape != image_rgb.shape:
            import cv2
            gt_rgb = cv2.resize(gt_rgb, (w, h), interpolation=cv2.INTER_AREA)
    elif args.image_is_gt:
        gt_rgb = image_rgb.copy()

    print("=" * 72)
    print("LIVE DEMO UNSEEN INPUT - TRACK I INPAINTING (NRP 5054241038)")
    print("=" * 72)
    print(f"Citra     : {args.image} ({w}x{h} px)")
    print(f"Mask      : {args.mask} (luas mask: {mask_ratio:.2f}%)")
    print(f"Radius    : {args.radius} px (Telea & Navier-Stokes)")
    print(f"Perangkat : {dev_info['active_device']} | GPU: {dev_info['gpu_name'] or 'N/A'}")
    print("-" * 72)

    methods_to_run = list(METHOD_ORDER) if args.method == "all" else [
        "navier_stokes" if args.method == "ns" else args.method
    ]

    results: dict[str, np.ndarray] = {}
    runtimes: dict[str, float] = {}

    if "telea" in methods_to_run:
        out, dt = inpaint_telea(image_rgb, mask, radius=args.radius)
        results["telea"] = out
        runtimes["telea"] = dt

    if "navier_stokes" in methods_to_run:
        out, dt = inpaint_ns(image_rgb, mask, radius=args.radius)
        results["navier_stokes"] = out
        runtimes["navier_stokes"] = dt

    if "lama" in methods_to_run:
        lama = LamaInpainter(weights_path=args.weights, device=device)
        lama.warmup()
        out, dt = lama.inpaint(image_rgb, mask, composite_known=not args.no_composite)
        results["lama"] = out
        runtimes["lama"] = dt

    metrics: dict[str, dict[str, float]] | None = None
    if gt_rgb is not None:
        evaluator = MetricEvaluator(device=device)
        metrics = {}
        for mname, out_img in results.items():
            metrics[mname] = evaluator.evaluate(gt_rgb, out_img, mask)

    args.output.mkdir(parents=True, exist_ok=True)
    save_image_rgb(args.output / "masked_input.png", apply_mask_preview(image_rgb, mask))
    for mname, out_img in results.items():
        save_image_rgb(args.output / f"{mname}.png", out_img)

    grid_path = args.output / "comparison_grid.png"
    save_comparison_grid(
        output_path=grid_path,
        image_rgb=image_rgb,
        mask=mask,
        results=results,
        runtimes=runtimes,
        metrics=metrics,
        gt_rgb=gt_rgb,
        title=f"Live Demo: {args.image.name} | Mask {mask_ratio:.1f}% | inpaintRadius={args.radius}px",
    )

    # Cetak ringkasan hasil
    if metrics:
        header = f"{'Metode':<16} {'Waktu(s)':>9} {'PSNR_m':>8} {'SSIM_m':>8} {'LPIPS_m':>8} {'PSNR_f':>8} {'SSIM_f':>8} {'LPIPS_f':>8}"
        print(header)
        print("-" * len(header))
        for mname in methods_to_run:
            m = metrics[mname]
            print(
                f"{mname:<16} {runtimes[mname]:>9.4f} "
                f"{m['psnr_mask']:>8.2f} {m['ssim_mask']:>8.4f} {m['lpips_mask']:>8.4f} "
                f"{m['psnr_full']:>8.2f} {m['ssim_full']:>8.4f} {m['lpips_full']:>8.4f}"
            )
    else:
        print(f"{'Metode':<16} {'Waktu (detik)':>14} {'Waktu (ms)':>12}")
        print("-" * 44)
        for mname in methods_to_run:
            print(f"{mname:<16} {runtimes[mname]:>14.4f} {runtimes[mname] * 1000.0:>12.1f}")

    summary: dict[str, Any] = {
        "image": str(args.image),
        "mask": str(args.mask),
        "resolution": [w, h],
        "mask_ratio_pct": round(mask_ratio, 3),
        "radius": args.radius,
        "composite_known": not args.no_composite,
        "device": dev_info,
        "runtimes_sec": {k: round(v, 5) for k, v in runtimes.items()},
        "metrics": metrics,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("-" * 72)
    print(f"[OK] Grid perbandingan tersimpan di: {grid_path}")
    print(f"[OK] Semua keluaran tersimpan di   : {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
