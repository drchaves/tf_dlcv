#!/usr/bin/env python3
"""Generate IEEE-ready comparative figures and LaTeX tables from `results/experiments.csv`.

Supports both single-dataset (`Rain100H`) and multi-dataset (`Rain100H` + `Rain100L`)
experiment logs seamlessly:
1. `results/figures/ablation_lambda_sensitivity.{pdf,png}`:
   PSNR(Y), SSIM(Y), and LPIPS sensitivity vs. `lambda` (one row per dataset so
   heavy-rain and light-rain scales are never mixed).
2. `results/figures/perception_distortion_tradeoff.{pdf,png}`:
   Perception-Distortion plane (PSNR vs. LPIPS) faceted by dataset.
3. `results/figures/efficiency_train_vs_latency.{pdf,png}`:
   Training time & peak VRAM vs. synchronized CUDA inference latency (mean + p95).
4. `results/figures/qualitative_comparison.{pdf,png}`:
   Multi-model visual comparison strip + zoomed detail crops on `Rain100H` when
   trained checkpoints are present on disk.
5. `results/tables/ablation_results.tex`:
   Publication-ready `booktabs` LaTeX table grouped by dataset, highlighting best
   (bold) and second-best (underlined) metrics independently within each dataset.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

LOSS_DISPLAY_LABELS: Dict[str, str] = {
    "baseline": "MSLKAD Baseline (ICIP'26)",
    "loss_edge": "+ Sobel Edge (loss_edge)",
    "loss_ssim": "+ MS-SSIM (loss_ssim)",
    "loss_lpips": "+ LPIPS (loss_lpips)",
    "loss_hybrid": "+ Hybrid (Edge+SSIM+LPIPS)",
}

LOSS_PALETTE: Dict[str, str] = {
    "baseline": "#333333",
    "loss_edge": "#1f77b4",
    "loss_ssim": "#2ca02c",
    "loss_lpips": "#d62728",
    "loss_hybrid": "#9467bd",
}


def load_completed_dataframe(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Results CSV '{csv_path}' is empty.")

    df = df[df["status"].astype(str).str.lower() == "completed"].copy()
    if df.empty:
        raise ValueError(f"No rows with status == 'completed' found in '{csv_path}'.")

    df = df.drop_duplicates(subset=["exp_id"], keep="last").reset_index(drop=True)
    numeric_cols = [
        "lambda_weight",
        "epochs",
        "num_eval_images",
        "psnr_db",
        "ssim",
        "lpips",
        "latency_ms_mean",
        "latency_ms_p95",
        "fps",
        "peak_vram_mb",
        "train_time_sec",
        "eval_time_sec",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def apply_metric_override(df: pd.DataFrame, tsv_path: Path) -> pd.DataFrame:
    """Replace PSNR/SSIM/LPIPS with a re-evaluation TSV from `scripts/eval_checkpoints.py`.

    Only rows whose checkpoint name ends in `_last.pt` are used (last training epoch);
    they are matched to `exp_id` by stripping that suffix. Latency, VRAM and the other
    columns keep the values recorded in the original experiments CSV.
    """
    df = df.copy()
    replaced = 0
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) != 5 or not parts[0].endswith("_last.pt"):
            continue
        exp_id = parts[0][: -len("_last.pt")]
        mask = df["exp_id"] == exp_id
        if mask.any():
            df.loc[mask, ["psnr_db", "ssim", "lpips"]] = [float(parts[2]), float(parts[3]), float(parts[4])]
            replaced += int(mask.sum())
    logging.info("Applied %d metric override(s) from '%s'.", replaced, tsv_path)
    return df


def _configure_ieee_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 300,
        }
    )


def _save_dual_format(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sensitivity(df: pd.DataFrame, fig_dir: Path) -> None:
    """Plot PSNR, SSIM, and LPIPS vs. lambda, faceted one row per dataset."""
    datasets = list(dict.fromkeys(df["dataset"].astype(str)))
    n_rows = len(datasets)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(13.2, 3.6 * n_rows),
        squeeze=False,
    )
    metrics_spec = [
        ("psnr_db", "PSNR(Y) [dB] (↑)"),
        ("ssim", "SSIM(Y) (↑)"),
        ("lpips", "LPIPS (↓)"),
    ]

    for row_idx, ds_name in enumerate(datasets):
        sub = df[df["dataset"].astype(str) == ds_name]
        base_rows = sub[sub["loss_type"] == "baseline"]
        ablation_df = sub[sub["loss_type"] != "baseline"].sort_values("lambda_weight")

        for col_idx, (col, ylabel) in enumerate(metrics_spec):
            ax = axes[row_idx, col_idx]
            if not base_rows.empty:
                base_val = float(base_rows[col].mean())
                ax.axhline(
                    base_val,
                    color=LOSS_PALETTE["baseline"],
                    linestyle="--",
                    linewidth=1.6,
                    label="ICIP'26 Baseline",
                )

            for loss_type, grp in ablation_df.groupby("loss_type", sort=False):
                color = LOSS_PALETTE.get(str(loss_type), None)
                label = LOSS_DISPLAY_LABELS.get(str(loss_type), str(loss_type))
                ax.plot(
                    grp["lambda_weight"],
                    grp[col],
                    marker="o",
                    linewidth=1.8,
                    markersize=6,
                    color=color,
                    label=label,
                )

            ax.set_xlabel(r"Peso de Regularização $\lambda$")
            ax.set_ylabel(ylabel)
            title_prefix = f"[{ds_name}] " if n_rows > 1 else ""
            ax.set_title(f"{title_prefix}{ylabel.split(' (')[0]}", fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0 + 0.05 / n_rows),
            ncol=min(5, len(labels)),
            frameon=True,
        )
    plt.tight_layout()
    _save_dual_format(fig, fig_dir, "ablation_lambda_sensitivity")


def plot_perception_distortion(df: pd.DataFrame, fig_dir: Path) -> None:
    """Scatter plot of PSNR (distortion) vs. LPIPS (perception), faceted by dataset."""
    datasets = list(dict.fromkeys(df["dataset"].astype(str)))
    n_cols = len(datasets)
    fig, axes = plt.subplots(1, n_cols, figsize=(6.2 * n_cols, 4.3), squeeze=False)

    for idx, ds_name in enumerate(datasets):
        ax = axes[0, idx]
        sub = df[df["dataset"].astype(str) == ds_name]
        for loss_type, grp in sub.groupby("loss_type", sort=False):
            color = LOSS_PALETTE.get(str(loss_type), "#555555")
            label = LOSS_DISPLAY_LABELS.get(str(loss_type), str(loss_type))
            marker = "D" if loss_type == "baseline" else "o"
            ax.scatter(
                grp["lpips"],
                grp["psnr_db"],
                s=95 if loss_type == "baseline" else 75,
                color=color,
                marker=marker,
                edgecolors="black",
                linewidths=0.7,
                label=label,
                zorder=4,
            )
            for _, row in grp.iterrows():
                tag = "base" if row["loss_type"] == "baseline" else f"λ={row['lambda_weight']:g}"
                ax.annotate(
                    tag,
                    (row["lpips"], row["psnr_db"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                    alpha=0.88,
                )

        ax.set_xlabel("Distância Perceptual — LPIPS (↓ melhor)")
        ax.set_ylabel("Fidelidade — PSNR(Y) [dB] (↑ melhor)")
        ds_title = f" ({ds_name})" if n_cols >= 1 else ""
        ax.set_title(f"Fronteira Percepção–Distorção{ds_title}", fontweight="bold")
        if idx == 0:
            ax.legend(loc="best", frameon=True)
        ax.grid(True, linestyle=":", alpha=0.7)

    plt.tight_layout()
    _save_dual_format(fig, fig_dir, "perception_distortion_tradeoff")


def plot_efficiency(df: pd.DataFrame, fig_dir: Path) -> None:
    """Compare training wall-time, inference CUDA latency (mean/p95), and peak VRAM."""
    # Use the first dataset block so x-axis remains compact and uncluttered
    primary_ds = str(df["dataset"].iloc[0])
    sub = df[df["dataset"].astype(str) == primary_ds].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    x = np.arange(len(sub))
    colors = [LOSS_PALETTE.get(str(lt), "#4c72b0") for lt in sub["loss_type"]]

    ax1 = axes[0]
    ax1.bar(x - 0.18, sub["train_time_sec"] / 60.0, width=0.36, color=colors, alpha=0.88, label="Treino (min)")
    ax1.set_ylabel("Tempo de Treinamento [min]")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sub["variant_name"], rotation=32, ha="right")
    ax1.set_title(f"Custo de Treino e Pico de VRAM ({primary_ds})", fontweight="bold")

    ax1_vram = ax1.twinx()
    ax1_vram.plot(
        x + 0.18,
        sub["peak_vram_mb"] / 1024.0,
        color="#ff7f0e",
        marker="s",
        linewidth=1.5,
        linestyle="--",
        label="Pico VRAM (GB)",
    )
    ax1_vram.set_ylabel("Pico de VRAM Alocada [GB]", color="#d95f02")
    ax1_vram.set_ylim(0, 24.0)
    ax1_vram.grid(False)

    ax2 = axes[1]
    err_upper = np.maximum(0.0, sub["latency_ms_p95"].to_numpy() - sub["latency_ms_mean"].to_numpy())
    ax2.bar(
        x,
        sub["latency_ms_mean"],
        yerr=[np.zeros_like(err_upper), err_upper],
        capsize=3.5,
        color=colors,
        alpha=0.88,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(sub["variant_name"], rotation=32, ha="right")
    ax2.set_ylabel("Latência CUDA Sincronizada [ms] (Média + P95)")
    ax2.set_title("Invariância de Latência em Inferência (256×256)", fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.7)

    plt.tight_layout()
    _save_dual_format(fig, fig_dir, "efficiency_train_vs_latency")


def generate_qualitative_comparison_figure(
    fig_dir: Path,
    checkpoints_dir: Path = Path("checkpoints"),
    data_root: Path = Path("datasets/Rain100H"),
) -> bool:
    """Render a side-by-side visual strip + zoom crop comparing key trained variants."""
    if not data_root.is_dir() or not checkpoints_dir.is_dir():
        return False

    selected_ckpts: List[Tuple[str, Path]] = [
        ("Baseline (ICIP'26)", checkpoints_dir / "rain100h_icip2026_baseline_e20_best.pt"),
        ("+Sobel (λ=0.05)", checkpoints_dir / "rain100h_loss_edge_l0p05_e20_best.pt"),
        ("+LPIPS (λ=0.10)", checkpoints_dir / "rain100h_loss_lpips_l0p1_e20_best.pt"),
    ]
    if not all(p.is_file() for _, p in selected_ckpts):
        return False

    try:
        from src.metrics import compute_psnr_ssim
        from src.mslkad_adapter import (
            PairedDerainingDataset,
            build_mslkad_model,
            load_mslkad_checkpoint,
            load_mslkad_config,
            mslkad_forward_image,
        )
        from src.train_eval import _select_high_detail_crop_box
    except Exception as exc:
        logging.warning("Skipping qualitative comparison figure import: %s", exc)
        return False

    # Run on CPU if CUDA is busy with another training job (> 4 GB already in use)
    use_cuda = False
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            if (total_b - free_b) < 4 * (1024 ** 3):
                use_cuda = True
        except Exception:
            use_cuda = False
    dev = torch.device("cuda:0" if use_cuda else "cpu")

    eval_ds = PairedDerainingDataset(data_root / "test", is_train=False)
    sample_idx = min(3, len(eval_ds) - 1)
    rainy_chw, clean_chw, fname = eval_ds[sample_idx]
    rainy_b = rainy_chw.unsqueeze(0).to(dev)
    clean_b = clean_chw.unsqueeze(0)

    in_psnr, in_ssim = compute_psnr_ssim(rainy_chw.unsqueeze(0), clean_b, test_y_channel=True)
    panels: List[Tuple[str, np.ndarray, str]] = [
        (
            "Entrada Chuvosa",
            rainy_chw.clamp(0, 1).permute(1, 2, 0).numpy(),
            f"{in_psnr:.2f} dB / {in_ssim:.3f}",
        )
    ]

    cfg = load_mslkad_config()
    model, _ = build_mslkad_model(cfg, device=dev)
    model.eval()
    with torch.inference_mode():
        for label, ckpt_path in selected_ckpts:
            load_mslkad_checkpoint(model, ckpt_path)
            pred_b = mslkad_forward_image(model, rainy_b).cpu()
            p_val, s_val = compute_psnr_ssim(pred_b, clean_b, test_y_channel=True)
            panels.append(
                (
                    label,
                    pred_b[0].clamp(0, 1).permute(1, 2, 0).numpy(),
                    f"{p_val:.2f} dB / {s_val:.3f}",
                )
            )

    clean_np = clean_chw.clamp(0, 1).permute(1, 2, 0).numpy()
    panels.append(("Ground Truth (HR)", clean_np, f"Rain100H ({fname})"))

    y0, x0, ch, cw = _select_high_detail_crop_box(panels[0][1], clean_np, crop_size=96)
    n_cols = len(panels)
    fig, axes = plt.subplots(2, n_cols, figsize=(2.65 * n_cols, 4.9), dpi=250)

    for col, (title, img, subtitle) in enumerate(panels):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.imshow(img)
        ax_bot.imshow(img[y0 : y0 + ch, x0 : x0 + cw])

        rect = patches.Rectangle((x0, y0), cw, ch, linewidth=1.4, edgecolor="#00e5ff", facecolor="none")
        ax_top.add_patch(rect)
        ax_top.set_title(title, fontsize=9.5, fontweight="bold")
        ax_bot.set_title(subtitle, fontsize=8.5)
        ax_top.axis("off")
        ax_bot.axis("off")

    plt.tight_layout()
    _save_dual_format(fig, fig_dir, "qualitative_comparison")
    del model
    if use_cuda:
        torch.cuda.empty_cache()
    return True


def _decimal_comma(text: str) -> str:
    """Use the Brazilian Portuguese decimal separator, matching the paper text."""
    return text.replace(".", ",")


TABLE_VARIANT_NAMES: Dict[str, str] = {
    "baseline": "MSLKAD original",
    "loss_edge": "Sobel",
    "loss_ssim": "MS-SSIM",
    "loss_lpips": "LPIPS",
    "loss_hybrid": "Híbrida",
}


def _table_variant_name(loss_type: str) -> str:
    """Reader-facing variant name used in the paper text (no code identifiers)."""
    return TABLE_VARIANT_NAMES.get(str(loss_type), str(loss_type).replace("_", r"\_"))


def _format_ranked_column(values: pd.Series, higher_better: bool, fmt: str) -> list[str]:
    valid = values.dropna()
    if valid.empty:
        return ["--"] * len(values)

    unique_sorted = sorted(valid.unique(), reverse=higher_better)
    best_val = unique_sorted[0]
    second_val = unique_sorted[1] if len(unique_sorted) > 1 else None

    formatted: list[str] = []
    for val in values:
        if pd.isna(val):
            formatted.append("--")
            continue
        s = _decimal_comma(format(float(val), fmt))
        if np.isclose(val, best_val):
            formatted.append(rf"\textbf{{{s}}}")
        elif second_val is not None and np.isclose(val, second_val):
            formatted.append(rf"\underline{{{s}}}")
        else:
            formatted.append(s)
    return formatted


# Fonte do artigo: o IEEEtran (pdflatex) usa Times. A STIX vem com o matplotlib,
# foi desenhada para combinar com a Times (inclusive na matemática) e embute no PDF.
PAPER_FIG_RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
}


def _comma_formatter(decimals: int):
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _pos: f"{v:.{decimals}f}".replace(".", ","))


def plot_column_summary(df: pd.DataFrame, fig_dir: Path, figsize: Tuple[float, float] = (3.45, 2.9)) -> None:
    """Figura 2x2 do artigo, no tamanho exato de uma coluna IEEE (incluir com width=\\columnwidth).

    Usa a fonte do artigo (estilo Times), vírgula decimal e os nomes de variante do texto.
    """
    datasets = list(dict.fromkeys(df["dataset"].astype(str)))
    target_ds = datasets[:2] if len(datasets) >= 2 else datasets
    n_rows = len(target_ds)
    short_labels = {
        "loss_edge": "Sobel",
        "loss_ssim": "MS-SSIM",
        "loss_lpips": "LPIPS",
        "loss_hybrid": "Híbrida",
    }
    metrics = [("psnr_db", "PSNR(Y) (dB)", 2), ("lpips", "LPIPS", 3)]
    order = ["loss_edge", "loss_ssim", "loss_lpips", "loss_hybrid"]

    with plt.rc_context(PAPER_FIG_RC):
        fig, axes = plt.subplots(n_rows, 2, figsize=figsize, squeeze=False, layout="constrained")
        for r_idx, ds_name in enumerate(target_ds):
            sub = df[df["dataset"].astype(str) == ds_name]
            base_rows = sub[sub["loss_type"] == "baseline"]
            ab_df = sub[sub["loss_type"] != "baseline"].sort_values("lambda_weight")

            for c_idx, (col, ylabel, decimals) in enumerate(metrics):
                ax = axes[r_idx, c_idx]
                if not base_rows.empty:
                    bval = float(base_rows[col].mean())
                    ax.axhline(bval, color=LOSS_PALETTE["baseline"], linestyle="--", linewidth=1.0,
                               label="MSLKAD original")
                for lt in [o for o in order if o in set(ab_df["loss_type"])]:
                    grp = ab_df[ab_df["loss_type"] == lt]
                    ax.plot(
                        grp["lambda_weight"],
                        grp[col],
                        marker="o",
                        linewidth=1.1,
                        markersize=3.2,
                        color=LOSS_PALETTE.get(str(lt)),
                        label=short_labels.get(str(lt), str(lt)),
                    )
                ax.set_xticks([0.05, 0.10])
                ax.xaxis.set_major_formatter(_comma_formatter(2))
                ax.yaxis.set_major_formatter(_comma_formatter(decimals))
                ax.set_xlim(0.038, 0.112)
                ax.set_title(f"{ds_name}: {ylabel}", pad=2)
                if r_idx == n_rows - 1:
                    ax.set_xlabel(r"Peso $\lambda$", labelpad=1)
                ax.tick_params(axis="both", length=2, pad=1.5)
                ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False,
                       handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.04, hspace=0.04)
        fig_dir.mkdir(parents=True, exist_ok=True)
        stem = "column_ablation_summary"
        fig.savefig(fig_dir / f"{stem}.pdf")
        fig.savefig(fig_dir / f"{stem}.png", dpi=300)
        plt.close(fig)


def export_latex_table(df: pd.DataFrame, table_path: Path) -> None:
    """Export compact IEEE `table*[!t]` (side-by-side when Rain100H & Rain100L exist)."""
    table_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = list(dict.fromkeys(df["dataset"].astype(str)))

    if len(datasets) >= 2 and {"Rain100H", "Rain100L"}.issubset(set(datasets)):
        df_h = df[df["dataset"] == "Rain100H"].reset_index(drop=True)
        df_l = df[df["dataset"] == "Rain100L"].set_index("variant_name")

        aligned_l = df_l.reindex(df_h["variant_name"]).reset_index()

        psnr_h = _format_ranked_column(df_h["psnr_db"], higher_better=True, fmt=".2f")
        ssim_h = _format_ranked_column(df_h["ssim"], higher_better=True, fmt=".4f")
        lpips_h = _format_ranked_column(df_h["lpips"], higher_better=False, fmt=".4f")

        psnr_l = _format_ranked_column(aligned_l["psnr_db"], higher_better=True, fmt=".2f")
        ssim_l = _format_ranked_column(aligned_l["ssim"], higher_better=True, fmt=".4f")
        lpips_l = _format_ranked_column(aligned_l["lpips"], higher_better=False, fmt=".4f")

        lines = [
            "% Auto-generated by plot_results.py",
            r"\begin{table*}[!t]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4.8pt}",
            r"\renewcommand{\arraystretch}{0.96}",
            r"\caption{Resultados quantitativos em Rain100H e Rain100L (100 imagens cada), com o modelo da última época (20). "
            r"Latência: média (percentil 95), na RTX 3090. VRAM: pico de memória durante o treino. \textbf{Negrito}: 1º lugar; \underline{sublinhado}: 2º lugar.}",
            r"\label{tab:ablation_results}",
            r"\begin{tabular}{lc ccc ccc cc}",
            r"\toprule",
            r" & & \multicolumn{3}{c}{\textbf{Rain100H (Chuva Densa)}} & \multicolumn{3}{c}{\textbf{Rain100L (Chuva Leve)}} & \multicolumn{2}{c}{\textbf{Eficiência (GPU)}} \\",
            r"Variante & $\lambda$ & PSNR(Y)$\uparrow$ & SSIM(Y)$\uparrow$ & LPIPS$\downarrow$ & PSNR(Y)$\uparrow$ & SSIM(Y)$\uparrow$ & LPIPS$\downarrow$ & Latência [ms] & VRAM [MB] \\",
            r"\midrule",
        ]

        for idx, (_, row_h) in enumerate(df_h.iterrows()):
            vname = _table_variant_name(row_h["loss_type"])
            lam_str = "--" if row_h["loss_type"] == "baseline" else _decimal_comma(f"{row_h['lambda_weight']:.2f}")
            lat_str = _decimal_comma(f"{row_h['latency_ms_mean']:.1f} ({row_h['latency_ms_p95']:.1f})")
            vram_str = f"{row_h['peak_vram_mb']:.0f}"

            lines.append(
                f"{vname} & {lam_str} & {psnr_h[idx]} & {ssim_h[idx]} & {lpips_h[idx]} "
                f"& {psnr_l[idx]} & {ssim_l[idx]} & {lpips_l[idx]} & {lat_str} & {vram_str} \\\\"
            )
            if row_h["loss_type"] == "baseline" and idx < len(df_h) - 1:
                lines.append(r"\midrule")

        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table*}",
                "",
            ]
        )
        table_path.write_text("\n".join(lines), encoding="utf-8")
        return

    # Single-dataset fallback
    sub = df.reset_index(drop=True)
    psnr_col = _format_ranked_column(sub["psnr_db"], higher_better=True, fmt=".2f")
    ssim_col = _format_ranked_column(sub["ssim"], higher_better=True, fmt=".4f")
    lpips_col = _format_ranked_column(sub["lpips"], higher_better=False, fmt=".4f")

    lines = [
        "% Auto-generated by plot_results.py",
        r"\begin{table*}[!t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Resultados quantitativos sobre o MSLKAD (IEEE ICIP 2026) na RTX 3090.}",
        r"\label{tab:ablation_results}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Variante & Perda & $\lambda$ & PSNR(Y) $\uparrow$ & SSIM(Y) $\uparrow$ & LPIPS $\downarrow$ & Latência [ms] & FPS & VRAM [MB] \\",
        r"\midrule",
    ]
    for idx, (_, row) in enumerate(sub.iterrows()):
        vname = str(row["variant_name"]).replace("_", r"\_")
        ltype = str(row["loss_type"]).replace("_", r"\_")
        lam_str = "--" if row["loss_type"] == "baseline" else _decimal_comma(f"{row['lambda_weight']:.2f}")
        lat_str = _decimal_comma(f"{row['latency_ms_mean']:.1f} ({row['latency_ms_p95']:.1f})")
        lines.append(
            f"{vname} & \\texttt{{{ltype}}} & {lam_str} & {psnr_col[idx]} & {ssim_col[idx]} & {lpips_col[idx]} "
            f"& {lat_str} & {_decimal_comma(format(row['fps'], '.2f'))} & {row['peak_vram_mb']:.0f} \\\\"
        )
        if row["loss_type"] == "baseline" and idx < len(sub) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    table_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Path to experiments CSV (defaults to results/experiments.csv, or dry-run CSV if absent).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Output directory for PDF/PNG plots (default: results/figures).",
    )
    parser.add_argument(
        "--table-path",
        type=Path,
        default=Path("results/tables/ablation_results.tex"),
        help="Output path for LaTeX booktabs table (default: results/tables/ablation_results.tex).",
    )
    parser.add_argument(
        "--override-tsv",
        type=Path,
        action="append",
        default=[],
        help="Re-evaluation TSV (scripts/eval_checkpoints.py) whose *_last.pt rows replace PSNR/SSIM/LPIPS. "
        "Can be repeated. Example: results/rain100l_epoch20.tsv",
    )
    parser.add_argument(
        "--skip-qualitative",
        action="store_true",
        help="Skip rendering the multi-checkpoint qualitative comparison strip.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    csv_path = args.csv_path
    if csv_path is None:
        primary = Path("results/experiments.csv")
        fallback = Path("results/experiments_dry_run.csv")
        if primary.is_file():
            csv_path = primary
        elif fallback.is_file():
            logging.warning("'%s' not found; plotting smoke-test CSV '%s'.", primary, fallback)
            csv_path = fallback
        else:
            raise FileNotFoundError("Neither 'results/experiments.csv' nor 'results/experiments_dry_run.csv' exists.")

    _configure_ieee_style()
    df = load_completed_dataframe(csv_path)
    for tsv in args.override_tsv:
        df = apply_metric_override(df, tsv)

    plot_lambda_sensitivity(df, args.figures_dir)
    plot_perception_distortion(df, args.figures_dir)
    plot_efficiency(df, args.figures_dir)
    plot_column_summary(df, args.figures_dir)
    export_latex_table(df, args.table_path)

    if not args.skip_qualitative:
        rendered = generate_qualitative_comparison_figure(args.figures_dir)
        if rendered:
            logging.info("Generated multi-model qualitative figure in '%s/qualitative_comparison.{pdf,png}'.", args.figures_dir)

    logging.info("Saved comparative figures to '%s' and LaTeX table to '%s'.", args.figures_dir, args.table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
