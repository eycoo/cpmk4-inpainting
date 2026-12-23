"""Visualisasi ilmiah untuk Track I: grid kualitatif + zoom, grafik metrik, ablation, kolase, dan survei buta."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.masks import apply_mask_preview, get_mask_bbox
from src.utils import load_image_rgb

# Palet Okabe-Ito (aman bagi buta warna) + marker & linestyle redundan
METHOD_STYLES = {
    "telea": {
        "label": "Telea (INPAINT_TELEA)",
        "short": "Telea",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "navier_stokes": {
        "label": "Navier-Stokes (INPAINT_NS)",
        "short": "Navier-Stokes",
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--",
    },
    "lama": {
        "label": "LaMa (Pretrained FFC)",
        "short": "LaMa",
        "color": "#009E73",
        "marker": "^",
        "linestyle": "-",
    },
}

METHOD_ORDER = ("telea", "navier_stokes", "lama")


def _apply_clean_rc() -> dict[str, Any]:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": ":",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }


def compute_boundary_zoom_box(
    image_shape: tuple[int, int],
    mask: np.ndarray,
    pad_fraction: float = 0.22,
) -> tuple[int, int, int, int]:
    """Hitung kotak zoom yang mencakup area mask sekaligus tepi transisinya."""
    h, w = image_shape[:2]
    x0, y0, x1, y1 = get_mask_bbox(mask)
    bw, bh = x1 - x0, y1 - y0
    pad_x = max(16, int(round(bw * pad_fraction)))
    pad_y = max(16, int(round(bh * pad_fraction)))
    zx0 = max(0, x0 - pad_x)
    zy0 = max(0, y0 - pad_y)
    zx1 = min(w, x1 + pad_x)
    zy1 = min(h, y1 + pad_y)
    return zx0, zy0, zx1, zy1


def save_comparison_grid(
    output_path: Path,
    image_rgb: np.ndarray,
    mask: np.ndarray,
    results: dict[str, np.ndarray],
    runtimes: dict[str, float],
    metrics: dict[str, dict[str, float]] | None = None,
    gt_rgb: np.ndarray | None = None,
    title: str = "",
) -> None:
    """Simpan grid perbandingan berdampingan (baris 1: citra penuh, baris 2: zoom wilayah kritis)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    zx0, zy0, zx1, zy1 = compute_boundary_zoom_box(image_rgb.shape, mask)

    panels: list[tuple[str, np.ndarray]] = [
        ("Input (Masked)", apply_mask_preview(image_rgb, mask))
    ]
    for method in METHOD_ORDER:
        if method not in results:
            continue
        short = METHOD_STYLES[method]["short"]
        t_ms = runtimes.get(method, 0.0) * 1000.0
        if metrics and method in metrics:
            m = metrics[method]
            subtitle = (
                f"{short} ({t_ms:.0f} ms)\n"
                f"PSNR={m['psnr_mask']:.2f} | SSIM={m['ssim_mask']:.3f} | LPIPS={m['lpips_mask']:.3f}"
            )
        else:
            subtitle = f"{short}\nWaktu: {t_ms:.0f} ms"
        panels.append((subtitle, results[method]))

    if gt_rgb is not None:
        panels.append(("Ground Truth (Asli)", gt_rgb))

    ncols = len(panels)
    with plt.rc_context(_apply_clean_rc()):
        fig, axes = plt.subplots(
            2,
            ncols,
            figsize=(3.2 * ncols, 6.2),
            layout="constrained",
        )
        if ncols == 1:
            axes = np.asarray(axes).reshape(2, 1)

        for col, (panel_title, img) in enumerate(panels):
            ax_top = axes[0, col]
            ax_top.imshow(img)
            ax_top.set_title(panel_title, fontsize=9, fontweight="bold" if col == ncols - 1 else "normal")
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for spine in ax_top.spines.values():
                spine.set_visible(True)
                spine.set_color("#CCCCCC")
                spine.set_linewidth(0.7)

            rect = patches.Rectangle(
                (zx0, zy0),
                zx1 - zx0,
                zy1 - zy0,
                linewidth=1.3,
                edgecolor="#D55E00",
                facecolor="none",
                linestyle="--",
            )
            ax_top.add_patch(rect)

            ax_bot = axes[1, col]
            ax_bot.imshow(img[zy0:zy1, zx0:zx1])
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
            if col == 0:
                ax_bot.set_ylabel("Zoom Batas Mask", fontsize=9, fontweight="bold")
            for spine in ax_bot.spines.values():
                spine.set_visible(True)
                spine.set_color("#D55E00")
                spine.set_linewidth(1.0)

        if title:
            fig.suptitle(title, fontsize=11.5, fontweight="bold")
        fig.savefig(output_path, dpi=250)
        plt.close(fig)


def plot_metrics_by_mask_ratio(df: pd.DataFrame, output_path: Path) -> None:
    """Plot 2x3 kurva PSNR, SSIM, dan LPIPS (wilayah mask & seluruh citra) terhadap rasio mask."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ratios = sorted(df["mask_ratio_pct"].unique())

    specs = [
        ("psnr_mask", "PSNR Wilayah Mask (dB, tinggi = lebih baik)"),
        ("ssim_mask", "SSIM Wilayah Mask (tinggi = lebih baik)"),
        ("lpips_mask", "LPIPS Wilayah Mask (rendah = lebih baik)"),
        ("psnr_full", "PSNR Seluruh Citra (dB, tinggi = lebih baik)"),
        ("ssim_full", "SSIM Seluruh Citra (tinggi = lebih baik)"),
        ("lpips_full", "LPIPS Seluruh Citra (rendah = lebih baik)"),
    ]

    with plt.rc_context(_apply_clean_rc()):
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), layout="constrained")
        for ax, (col_name, ylabel) in zip(axes.flat, specs):
            for method in METHOD_ORDER:
                sub = df[df["method"] == method]
                if sub.empty:
                    continue
                grouped = sub.groupby("mask_ratio_pct")[col_name].agg(["mean", "std"]).reindex(ratios)
                means = grouped["mean"].values
                stds = grouped["std"].fillna(0.0).values
                style = METHOD_STYLES[method]
                ax.errorbar(
                    ratios,
                    means,
                    yerr=stds,
                    label=style["label"],
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=2.0,
                    markersize=6.5,
                    capsize=3.5,
                )
            ax.set_xticks(ratios)
            ax.set_xticklabels([f"{int(r)}%" for r in ratios])
            ax.set_xlabel("Rasio Luas Mask Persegi")
            ax.set_ylabel(ylabel)
            if "ssim" in col_name:
                ax.set_ylim(0.0, 1.05)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.055))
        n_imgs = df["image"].nunique()
        fig.suptitle(
            f"Evaluasi Kuantitatif Inpainting pada Data Personal (n = {n_imgs} citra, mean +/- SD)",
            fontsize=12.5,
            fontweight="bold",
            y=1.1,
        )
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_runtime_comparison(df: pd.DataFrame, output_path: Path, device_label: str) -> None:
    """Plot bar perbandingan waktu komputasi rata-rata per citra (baseline nol)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ratios = sorted(df["mask_ratio_pct"].unique())
    x = np.arange(len(ratios))
    width = 0.25

    with plt.rc_context(_apply_clean_rc()):
        fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
        for idx, method in enumerate(METHOD_ORDER):
            sub = df[df["method"] == method]
            if sub.empty:
                continue
            grouped = sub.groupby("mask_ratio_pct")["runtime_sec"].agg(["mean", "std"]).reindex(ratios)
            means = grouped["mean"].values
            stds = grouped["std"].fillna(0.0).values
            style = METHOD_STYLES[method]
            bars = ax.bar(
                x + (idx - 1) * width,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=style["label"],
                color=style["color"],
                alpha=0.92,
            )
            for bar, val, sd in zip(bars, means, stds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + sd,
                    f"{val:.3f}s",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([f"Mask {int(r)}%" for r in ratios])
        ax.set_ylabel("Waktu Proses per Citra (detik, mean +/- SD)")
        ax.set_ylim(bottom=0.0)
        ax.margins(y=0.12)
        ax.set_title("Perbandingan Waktu Komputasi Inpainting", fontweight="bold")
        fig.text(0.5, -0.02, device_label, ha="center", va="top", fontsize=8.5, color="#333333")
        ax.legend(frameon=True, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_ablation_radius(
    df_ablation: pd.DataFrame,
    output_path: Path,
    lama_ref: dict[str, float] | None = None,
) -> None:
    """Plot studi ablation parameter inpaintRadius (>= 4 nilai) pada Telea dan Navier-Stokes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    radii = sorted(df_ablation["radius"].unique())

    metrics_spec = [
        ("psnr_mask", "PSNR Wilayah Mask (dB, tinggi = lebih baik)"),
        ("ssim_mask", "SSIM Wilayah Mask (tinggi = lebih baik)"),
        ("lpips_mask", "LPIPS Wilayah Mask (rendah = lebih baik)"),
        ("runtime_sec", "Waktu Proses (detik, rendah = lebih baik)"),
    ]

    with plt.rc_context(_apply_clean_rc()):
        fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), layout="constrained")
        for ax, (col_name, ylabel) in zip(axes, metrics_spec):
            for method in ("telea", "navier_stokes"):
                sub = df_ablation[df_ablation["method"] == method]
                if sub.empty:
                    continue
                grouped = sub.groupby("radius")[col_name].agg(["mean", "std"]).reindex(radii)
                style = METHOD_STYLES[method]
                ax.errorbar(
                    radii,
                    grouped["mean"].values,
                    yerr=grouped["std"].fillna(0.0).values,
                    label=style["label"],
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=2.0,
                    markersize=6,
                    capsize=3,
                )
            if lama_ref and col_name in lama_ref:
                ax.axhline(
                    lama_ref[col_name],
                    color=METHOD_STYLES["lama"]["color"],
                    linestyle=":",
                    linewidth=1.8,
                    label="LaMa (referensi tetap)",
                )
            ax.set_xticks(radii)
            ax.set_xlabel("inpaintRadius (piksel)")
            ax.set_ylabel(ylabel)
            if col_name == "runtime_sec":
                ax.set_ylim(bottom=0.0)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.07))
        ratio_pct = int(df_ablation["mask_ratio_pct"].iloc[0]) if not df_ablation.empty else 25
        n_imgs = df_ablation["image"].nunique()
        fig.suptitle(
            f"Ablation Study: Pengaruh Parameter inpaintRadius (Mask {ratio_pct}%, n = {n_imgs} citra, mean +/- SD)",
            fontsize=11.5,
            fontweight="bold",
            y=1.14,
        )
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def generate_blind_survey_kit(
    items: list[dict[str, Any]],
    output_dir: Path,
    seed: int = 42,
) -> Path:
    """Bangkitkan lembar survei buta (urutan A/B/C diacak) untuk penilaian >= 5 responden."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    answer_key: dict[str, Any] = {}
    labels = ["A", "B", "C"]

    for idx, item in enumerate(items, start=1):
        qid = f"Q{idx:02d}"
        methods = list(METHOD_ORDER)
        rng.shuffle(methods)
        mapping = {label: method for label, method in zip(labels, methods)}
        answer_key[qid] = {
            "image": item["image_name"],
            "mask_ratio_pct": item["mask_ratio_pct"],
            "mapping": mapping,
        }

        image_rgb = item["image_rgb"]
        mask = item["mask"]
        results = item["results"]
        zx0, zy0, zx1, zy1 = compute_boundary_zoom_box(image_rgb.shape, mask)

        panels = [("Input (Masked)", apply_mask_preview(image_rgb, mask))]
        for label in labels:
            panels.append((f"Pilihan {label}", results[mapping[label]]))

        with plt.rc_context(_apply_clean_rc()):
            fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.2), layout="constrained")
            for col, (panel_title, img) in enumerate(panels):
                axes[0, col].imshow(img)
                axes[0, col].set_title(panel_title, fontsize=10, fontweight="bold")
                axes[0, col].set_xticks([])
                axes[0, col].set_yticks([])

                axes[1, col].imshow(img[zy0:zy1, zx0:zx1])
                axes[1, col].set_xticks([])
                axes[1, col].set_yticks([])
                if col == 0:
                    axes[1, col].set_ylabel("Zoom", fontsize=9.5, fontweight="bold")
            fig.suptitle(
                f"Soal {qid} - Pilih hasil yang paling realistis (A, B, atau C)",
                fontsize=11.5,
                fontweight="bold",
            )
            fig.savefig(output_dir / f"{qid}_{Path(item['image_name']).stem}.png", dpi=200)
            plt.close(fig)

    key_path = output_dir / "survey_key.json"
    key_path.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    # Template CSV untuk merekap jawaban >= 5 responden
    qids = list(answer_key.keys())
    header = ["respondent_id"] + qids
    rows = [",".join(header)]
    for r in range(1, 6):
        rows.append(",".join([f"R{r:02d}"] + [""] * len(qids)))
    (output_dir / "survey_responses_template.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return key_path


def save_personal_data_collage(
    personal_paths: list[Path],
    nrp_map: dict[str, Path | None],
    output_path: Path,
    thumb_max: int = 360,
) -> None:
    """Buat kolase pasangan foto personal + frame NRP untuk Slide 3 presentasi."""
    if not personal_paths:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(personal_paths)
    ncols = 4  # 2 pasang (foto + NRP) per baris
    nrows = int(np.ceil(n / 2.0))

    with plt.rc_context(_apply_clean_rc()):
        fig, axes = plt.subplots(nrows, ncols, figsize=(13.0, 2.7 * nrows), layout="constrained")
        axes = np.asarray(axes).reshape(nrows, ncols)
        for ax in axes.flat:
            ax.axis("off")

        for idx, p in enumerate(personal_paths):
            row = idx // 2
            base_col = (idx % 2) * 2
            img = load_image_rgb(p, max_size=thumb_max)
            axes[row, base_col].imshow(img)
            axes[row, base_col].set_title(p.name, fontsize=8.5, fontweight="bold")

            nrp_path = nrp_map.get(p.name)
            ax_nrp = axes[row, base_col + 1]
            if nrp_path and nrp_path.exists():
                nrp_img = load_image_rgb(nrp_path, max_size=thumb_max)
                ax_nrp.imshow(nrp_img)
                ax_nrp.set_title(f"NRP: {nrp_path.name}", fontsize=8)
            else:
                ax_nrp.text(
                    0.5,
                    0.5,
                    "Frame NRP\nbelum ada",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#B00020",
                )
                ax_nrp.set_title(f"{p.stem}_nrp (?)", fontsize=8, color="#B00020")

        fig.suptitle(
            f"Kolase Data Personal & Frame Pendamping NRP 5054241038 (Total: {n} foto)",
            fontsize=12,
            fontweight="bold",
        )
        fig.savefig(output_path, dpi=220)
        plt.close(fig)
