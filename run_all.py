"""Pipeline reproduksi penuh Tugas CPMK 4 (Track I - NRP 5054241038).

Menjalankan seluruh eksperimen dari data/raw/ dengan satu perintah:
    python run_all.py

Menghasilkan:
- Audit EXIF & kolase data personal + frame NRP
- Evaluasi kuantitatif (PSNR, SSIM, LPIPS pada wilayah mask & seluruh citra) + waktu proses
- Grid kualitatif + potongan zoom batas mask untuk setiap citra dan rasio mask (10%, 25%, 40%)
- Ablation study parameter inpaintRadius (>= 4 nilai) + grafik
- Daftar kandidat kasus gagal terurut dari metrik terburuk
- Paket survei buta (A/B/C diacak) untuk evaluasi subyektif >= 5 responden
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.inpainting import DEFAULT_LAMA_WEIGHTS, LamaInpainter, inpaint_ns, inpaint_telea
from src.masks import DEFAULT_AREA_RATIOS, apply_mask_preview, generate_square_mask
from src.metrics import MetricEvaluator
from src.utils import (
    discover_dataset,
    get_device,
    get_device_info,
    inspect_exif,
    load_image_rgb,
    save_image_rgb,
    set_seed,
)
from src.visualization import (
    METHOD_ORDER,
    generate_blind_survey_kit,
    plot_ablation_radius,
    plot_metrics_by_mask_ratio,
    plot_runtime_comparison,
    save_comparison_grid,
    save_personal_data_collage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduksi penuh eksperimen CPMK 4 Track I (NRP 5054241038)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Direktori foto asli")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Direktori hasil")
    parser.add_argument(
        "--mask-config",
        type=Path,
        default=Path("data/mask_config.json"),
        help="Konfigurasi posisi mask & kategori (opsional)",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_AREA_RATIOS),
        help="Rasio luas mask persegi (default: 0.10 0.25 0.40)",
    )
    parser.add_argument("--radius", type=int, default=3, help="inpaintRadius default Telea & NS")
    parser.add_argument(
        "--ablation-radii",
        type=int,
        nargs="+",
        default=[1, 3, 7, 15, 31],
        help="Nilai inpaintRadius untuk ablation study (>= 4 nilai)",
    )
    parser.add_argument(
        "--ablation-ratio",
        type=float,
        default=0.25,
        help="Rasio mask untuk ablation study (default: 0.25)",
    )
    parser.add_argument("--max-size", type=int, default=768, help="Batas sisi terpanjang citra (0 = asli)")
    parser.add_argument("--seed", type=int, default=42, help="Seed acak deterministik")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_LAMA_WEIGHTS, help="Path bobot big-lama.pt")
    parser.add_argument(
        "--survey-ratio",
        type=float,
        default=0.25,
        help="Rasio mask yang dipakai pada lembar survei buta (default: 0.25)",
    )
    parser.add_argument(
        "--survey-count",
        type=int,
        default=6,
        help="Jumlah soal pada paket survei buta (default: 6)",
    )
    return parser.parse_args()


def load_mask_config(config_path: Path) -> dict[str, dict[str, Any]]:
    if not config_path.exists():
        return {}
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return raw


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    dev_info = get_device_info(device)

    dataset = discover_dataset(args.data_dir)
    personal_paths: list[Path] = dataset["personal"]
    external_paths: list[Path] = dataset["external"]
    nrp_map: dict[str, Path | None] = dataset["nrp_map"]

    if not personal_paths and not external_paths:
        print(f"[ERROR] Tidak ada citra ditemukan di {args.data_dir}.", file=sys.stderr)
        print("Letakkan minimal 10 foto asli (EXIF utuh) + frame NRP di data/raw/,", file=sys.stderr)
        print("lalu cek dengan 'python scripts/check_data.py'.", file=sys.stderr)
        return 1

    if len(personal_paths) < 10:
        print(
            f"[WARN] Ditemukan {len(personal_paths)} foto personal di {args.data_dir} "
            "(ketentuan tugas: minimal 10 foto asli + frame NRP)."
        )

    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    grids_dir = args.output_dir / "grids"
    images_dir = args.output_dir / "images"
    survey_dir = args.output_dir / "survey"
    for d in (tables_dir, figures_dir, grids_dir, images_dir, survey_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Audit EXIF dan kolase data personal
    all_eval_paths = personal_paths + external_paths
    exif_rows = []
    for p in personal_paths:
        rec = inspect_exif(p)
        rec["source"] = "personal"
        rec["nrp_frame"] = nrp_map[p.name].name if nrp_map.get(p.name) else ""
        exif_rows.append(rec)
    for p in external_paths:
        rec = inspect_exif(p)
        rec["source"] = "external"
        rec["nrp_frame"] = "N/A"
        exif_rows.append(rec)
    pd.DataFrame(exif_rows).to_csv(tables_dir / "exif_audit.csv", index=False)

    if personal_paths:
        save_personal_data_collage(personal_paths, nrp_map, figures_dir / "personal_data_collage.png")

    # 2. Inisialisasi model LaMa & evaluator LPIPS
    print("=" * 72)
    print("CPMK 4 TRACK I - INPAINTING BENCHMARK (NRP 5054241038)")
    print("=" * 72)
    print(f"Perangkat : {dev_info['active_device']} | GPU: {dev_info['gpu_name'] or 'CPU only'}")
    print(f"Data      : {len(personal_paths)} personal, {len(external_paths)} eksternal")
    print(f"Rasio mask: {[int(round(r * 100)) for r in args.ratios]}% | radius={args.radius}px | seed={args.seed}")
    print("-" * 72)

    lama = LamaInpainter(weights_path=args.weights, device=device)
    lama.warmup()
    evaluator = MetricEvaluator(device=device)

    mask_cfg = load_mask_config(args.mask_config)
    max_size = args.max_size if args.max_size > 0 else None

    metric_rows: list[dict[str, Any]] = []
    survey_candidates: list[dict[str, Any]] = []
    loaded_cache: list[dict[str, Any]] = []

    # 3. Eksperimen utama: 3 metode x 3 rasio mask persegi (10%, 25%, 40%)
    for img_path in all_eval_paths:
        source_type = "external" if img_path in external_paths else "personal"
        cfg = mask_cfg.get(img_path.name, mask_cfg.get(img_path.stem, {}))
        category = str(cfg.get("category", "general"))
        center_raw = cfg.get("center_xy", [0.5, 0.5])
        center_xy = (float(center_raw[0]), float(center_raw[1]))

        gt_rgb = load_image_rgb(img_path, max_size=max_size)
        h, w = gt_rgb.shape[:2]
        loaded_cache.append(
            {
                "path": img_path,
                "name": img_path.name,
                "source": source_type,
                "category": category,
                "center_xy": center_xy,
                "gt_rgb": gt_rgb,
            }
        )

        for ratio in args.ratios:
            ratio_pct = int(round(ratio * 100))
            mask, mask_meta = generate_square_mask(h, w, ratio, center_xy=center_xy)

            res_telea, t_telea = inpaint_telea(gt_rgb, mask, radius=args.radius)
            res_ns, t_ns = inpaint_ns(gt_rgb, mask, radius=args.radius)
            res_lama, t_lama = lama.inpaint(gt_rgb, mask, composite_known=True)

            results = {"telea": res_telea, "navier_stokes": res_ns, "lama": res_lama}
            runtimes = {"telea": t_telea, "navier_stokes": t_ns, "lama": t_lama}
            metrics_map: dict[str, dict[str, float]] = {}

            for method in METHOD_ORDER:
                m = evaluator.evaluate(gt_rgb, results[method], mask)
                metrics_map[method] = m
                metric_rows.append(
                    {
                        "image": img_path.name,
                        "source": source_type,
                        "category": category,
                        "width": w,
                        "height": h,
                        "mask_ratio_pct": ratio_pct,
                        "actual_mask_ratio_pct": round(mask_meta["actual_ratio"] * 100.0, 2),
                        "mask_side_px": mask_meta["side"],
                        "method": method,
                        "radius": args.radius if method != "lama" else None,
                        "runtime_sec": round(runtimes[method], 5),
                        **m,
                    }
                )

            # Simpan output citra dan grid perbandingan + zoom
            img_out_dir = images_dir / img_path.stem / f"mask_{ratio_pct}pct"
            save_image_rgb(img_out_dir / "masked_input.png", apply_mask_preview(gt_rgb, mask))
            save_image_rgb(img_out_dir / "mask.png", np.repeat(mask[..., None], 3, axis=2))
            for method in METHOD_ORDER:
                save_image_rgb(img_out_dir / f"{method}.png", results[method])

            save_comparison_grid(
                output_path=grids_dir / f"{img_path.stem}_mask{ratio_pct}.png",
                image_rgb=gt_rgb,
                mask=mask,
                results=results,
                runtimes=runtimes,
                metrics=metrics_map,
                gt_rgb=gt_rgb,
                title=f"{img_path.name} ({category}) | Mask Persegi {ratio_pct}% ({mask_meta['side']}x{mask_meta['side']} px)",
            )

            if source_type == "personal" and abs(ratio - args.survey_ratio) < 1e-6:
                survey_candidates.append(
                    {
                        "image_name": img_path.name,
                        "mask_ratio_pct": ratio_pct,
                        "image_rgb": gt_rgb,
                        "mask": mask,
                        "results": results,
                    }
                )

            print(
                f"  {img_path.name:<18} mask={ratio_pct:>2}% | "
                f"PSNR_m: Telea={metrics_map['telea']['psnr_mask']:5.2f}, "
                f"NS={metrics_map['navier_stokes']['psnr_mask']:5.2f}, "
                f"LaMa={metrics_map['lama']['psnr_mask']:5.2f} | "
                f"LPIPS_m: Telea={metrics_map['telea']['lpips_mask']:.3f}, "
                f"NS={metrics_map['navier_stokes']['lpips_mask']:.3f}, "
                f"LaMa={metrics_map['lama']['lpips_mask']:.3f}"
            )

    df_all = pd.DataFrame(metric_rows)
    df_all.to_csv(tables_dir / "per_image_metrics.csv", index=False)

    # Ringkasan utama hanya dari data personal (eksternal dipisahkan jika ada)
    df_personal = df_all[df_all["source"] == "personal"].copy()
    if df_personal.empty:
        df_personal = df_all.copy()

    metric_cols = ["psnr_mask", "ssim_mask", "lpips_mask", "psnr_full", "ssim_full", "lpips_full", "runtime_sec"]
    summary = (
        df_personal.groupby(["mask_ratio_pct", "method"])[metric_cols]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary.reset_index().to_csv(tables_dir / "summary_metrics.csv", index=False)

    cat_summary = (
        df_personal.groupby(["category", "mask_ratio_pct", "method"])[["psnr_mask", "ssim_mask", "lpips_mask"]]
        .agg(["mean", "std"])
        .round(4)
    )
    cat_summary.columns = [f"{col}_{stat}" for col, stat in cat_summary.columns]
    cat_summary.reset_index().to_csv(tables_dir / "category_summary.csv", index=False)

    # Kandidat kasus gagal (diurutkan dari LPIPS mask tertinggi / PSNR mask terendah)
    failures = df_personal.sort_values(by=["lpips_mask", "psnr_mask"], ascending=[False, True])
    failures.to_csv(tables_dir / "failure_candidates.csv", index=False)

    # Plot kuantitatif utama & waktu proses
    plot_metrics_by_mask_ratio(df_personal, figures_dir / "metrics_by_mask_ratio.png")
    device_label = (
        f"Telea & Navier-Stokes: CPU {dev_info['cpu']} | LaMa: GPU {dev_info['gpu_name']} (CUDA)"
        if dev_info["gpu_name"] and device.type == "cuda"
        else f"Semua metode: CPU {dev_info['cpu']}"
    )
    plot_runtime_comparison(df_personal, figures_dir / "runtime_comparison.png", device_label)

    # 4. Ablation Study: variasi inpaintRadius (>= 4 nilai) pada data personal
    print("-" * 72)
    print(f"Menjalankan Ablation Study: inpaintRadius = {args.ablation_radii} pada mask {int(round(args.ablation_ratio * 100))}%...")
    ablation_rows: list[dict[str, Any]] = []
    ablation_items = [x for x in loaded_cache if x["source"] == "personal"] or loaded_cache
    abl_ratio_pct = int(round(args.ablation_ratio * 100))

    for item in ablation_items:
        gt_rgb = item["gt_rgb"]
        h, w = gt_rgb.shape[:2]
        mask, _ = generate_square_mask(h, w, args.ablation_ratio, center_xy=item["center_xy"])
        for rad in args.ablation_radii:
            for method, fn in (("telea", inpaint_telea), ("navier_stokes", inpaint_ns)):
                out_img, dt = fn(gt_rgb, mask, radius=rad)
                m = evaluator.evaluate(gt_rgb, out_img, mask)
                ablation_rows.append(
                    {
                        "image": item["name"],
                        "category": item["category"],
                        "mask_ratio_pct": abl_ratio_pct,
                        "method": method,
                        "radius": rad,
                        "runtime_sec": round(dt, 5),
                        **m,
                    }
                )

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(tables_dir / "ablation_radius.csv", index=False)

    abl_summary = (
        df_ablation.groupby(["method", "radius"])[["psnr_mask", "ssim_mask", "lpips_mask", "runtime_sec"]]
        .agg(["mean", "std"])
        .round(4)
    )
    abl_summary.columns = [f"{col}_{stat}" for col, stat in abl_summary.columns]
    abl_summary.reset_index().to_csv(tables_dir / "ablation_radius_summary.csv", index=False)

    lama_sub = df_personal[(df_personal["method"] == "lama") & (df_personal["mask_ratio_pct"] == abl_ratio_pct)]
    lama_ref = (
        {
            "psnr_mask": float(lama_sub["psnr_mask"].mean()),
            "ssim_mask": float(lama_sub["ssim_mask"].mean()),
            "lpips_mask": float(lama_sub["lpips_mask"].mean()),
            "runtime_sec": float(lama_sub["runtime_sec"].mean()),
        }
        if not lama_sub.empty
        else None
    )
    plot_ablation_radius(df_ablation, figures_dir / "ablation_radius.png", lama_ref=lama_ref)

    # 5. Paket Survei Buta (>= 5 responden)
    if survey_candidates:
        selected_survey = survey_candidates[: max(1, min(args.survey_count, len(survey_candidates)))]
        generate_blind_survey_kit(selected_survey, survey_dir, seed=args.seed)
        with ZipFile(survey_dir / "soal.zip", "w") as archive:
            for i, item in enumerate(selected_survey, 1):
                qid = f"Q{i:02d}"
                archive.write(survey_dir / f"{qid}_{Path(item['image_name']).stem}.png", f"{qid}.png")

    # 6. Metadata reproduksi
    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "nrp": "5054241038",
        "student": "Ahmad Naufal Farras",
        "track": "Track I: Inpainting (Telea vs. Navier-Stokes vs. LaMa)",
        "mask_variation": "Square mask 10%, 25%, 40%",
        "seed": args.seed,
        "max_size": args.max_size,
        "default_radius": args.radius,
        "ablation_radii": args.ablation_radii,
        "ablation_ratio": args.ablation_ratio,
        "personal_image_count": len(personal_paths),
        "external_image_count": len(external_paths),
        "device_info": dev_info,
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=" * 72)
    print("[OK] Seluruh eksperimen berhasil direproduksi!")
    print(f"  - Tabel   : {tables_dir}")
    print(f"  - Grafik  : {figures_dir}")
    print(f"  - Grid    : {grids_dir}")
    print(f"  - Survei  : {survey_dir}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
