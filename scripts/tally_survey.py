"""Rekap hasil penilaian subyektif (blind test >= 5 responden) dari paket survei."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.visualization import METHOD_ORDER, METHOD_STYLES


def _normalize_choice(val: str) -> str:
    s = str(val).strip().upper()
    if s in {"A", "B", "C"}:
        return s
    m = re.match(r"^(?:PILIHAN\s+)?([ABC])\b", s)
    return m.group(1) if m else s


def _normalize_responses_df(df_resp: pd.DataFrame, key: dict) -> pd.DataFrame | None:
    """Terima baik format template (respondent_id, Q01..Q06) maupun ekspor CSV Google Forms."""
    qids = list(key.keys())
    if set(df_resp.columns) == {"respondent_id", *qids}:
        out = df_resp[["respondent_id", *qids]].copy()
        for qid in qids:
            out[qid] = out[qid].map(_normalize_choice)
        return out

    # Deteksi otomatis ekspor Google Forms (mis. kolom "Nama atau Inisial Responden", "Q01 — ...")
    col_map: dict[str, str] = {}
    for qid in qids:
        pat = re.compile(rf"^{re.escape(qid)}(?:\b|[\s—–:\-])", re.IGNORECASE)
        matches = [c for c in df_resp.columns if pat.match(str(c).strip())]
        if len(matches) != 1:
            return None
        col_map[qid] = matches[0]

    id_col = None
    for priority_keys in (("respondent_id", "id_simulasi"), ("nama", "inisial", "responden"), ("email",)):
        for c in df_resp.columns:
            cl = str(c).strip().lower()
            if any(k in cl for k in priority_keys):
                id_col = c
                break
        if id_col is not None:
            break

    out = pd.DataFrame()
    if id_col is not None:
        raw_ids = df_resp[id_col].astype(str).str.strip()
        # Jika ada nama sama, tambahkan indeks unik dari baris Google Forms agar tetap terhitung bila beda responden?
        # Tidak: biarkan duplikat terdeteksi oleh validasi agar satu responden tidak mengisi dua kali.
        out["respondent_id"] = raw_ids
    else:
        out["respondent_id"] = [f"R{i:02d}" for i in range(1, len(df_resp) + 1)]

    for qid in qids:
        out[qid] = df_resp[col_map[qid]].map(_normalize_choice)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Hitung rekap suara penilaian subyektif blind test.")
    parser.add_argument("--key", type=Path, default=Path("outputs/survey/survey_key.json"))
    parser.add_argument("--responses", type=Path, default=Path("outputs/survey/survey_responses.csv"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/tables/survey_results.csv"))
    parser.add_argument("--out-fig", type=Path, default=Path("outputs/figures/survey_votes.png"))
    args = parser.parse_args()

    if not args.key.exists():
        print(f"[ERROR] Kunci survei tidak ditemukan: {args.key}", file=sys.stderr)
        return 1
    if not args.responses.exists():
        print(f"[ERROR] File jawaban responden tidak ditemukan: {args.responses}", file=sys.stderr)
        print("Salin outputs/survey/survey_responses_template.csv ke survey_responses.csv lalu isi pilihan A/B/C.", file=sys.stderr)
        return 1

    key = json.loads(args.key.read_text(encoding="utf-8"))
    df_raw = pd.read_csv(args.responses, dtype=str, keep_default_na=False)
    simulasi = "id_simulasi" in df_raw.columns
    df_resp = _normalize_responses_df(df_raw, key) if key else None
    if df_resp is None:
        print("[ERROR] Kolom jawaban tidak sesuai dengan paket soal.", file=sys.stderr)
        return 1

    ids = df_resp["respondent_id"].str.strip().str.casefold()
    n_resp = len(ids)
    if n_resp < 5 or ids.eq("").any() or ids.duplicated().any():
        print("[ERROR] Perlu minimal 5 responden dengan ID unik dan tidak kosong.", file=sys.stderr)
        return 1

    counts = pd.Series(0, index=METHOD_ORDER, dtype=int)
    for qid, qinfo in key.items():
        methods = df_resp[qid].str.strip().str.upper().map(qinfo["mapping"])
        if methods.isna().any():
            invalid = df_resp.loc[methods.isna(), "respondent_id"].tolist()
            print(f"[ERROR] {qid} harus diisi A/B/C oleh {invalid}.", file=sys.stderr)
            return 1
        counts += methods.value_counts().reindex(METHOD_ORDER, fill_value=0)
    total = int(counts.sum())

    summary = pd.DataFrame(
        {
            "method": METHOD_ORDER,
            "votes": [int(counts[m]) for m in METHOD_ORDER],
            "percentage": [round(100.0 * counts[m] / total, 2) for m in METHOD_ORDER],
        }
    )
    if simulasi:
        summary["sumber"] = "Simulasi"
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_csv, index=False)

    print("=" * 60)
    judul = "Survei simulasi" if simulasi else "Hasil Penilaian Subyektif Blind Test"
    satuan = "profil" if simulasi else "responden"
    ringkasan = f"{n_resp} {satuan}, {total} total pilihan"
    if simulasi:
        print(f"{judul} ({ringkasan})")
    else:
        print(f"REKAP PENILAIAN SUBYEKTIF ({n_resp} responden, {total} total suara)")
    print("=" * 60)
    print(summary.to_string(index=False))

    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    colors = [METHOD_STYLES[m]["color"] for m in METHOD_ORDER]
    labels = [METHOD_STYLES[m]["short"] for m in METHOD_ORDER]
    bars = ax.bar(labels, summary["votes"], color=colors, width=0.52)
    for bar, v, pct in zip(bars, summary["votes"], summary["percentage"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.3, total * 0.02),
            f"{v} suara\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Jumlah Suara")
    ax.set_ylim(0, max(summary["votes"]) * 1.25 + 1)
    ax.set_title(f"{judul}\n({ringkasan})", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.28, linestyle=":")
    fig.savefig(args.out_fig, dpi=300)
    plt.close(fig)
    print(f"[OK] Disimpan ke {args.out_csv} dan {args.out_fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
