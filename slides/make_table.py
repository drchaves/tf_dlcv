"""Gera a tabela de resultados dos slides (`slides/tabela_resultados.tex`).

Usa os mesmos dados e funções da Tabela II do artigo (`plot_results.py`):
`results/experiments.csv`, com as métricas do Rain100L substituídas pela
reavaliação da última época (`results/rain100l_epoch20.tsv`). Mostra só
PSNR(Y), SSIM(Y) e LPIPS; latência e VRAM ficam no artigo.

Uso (a partir da raiz do repositório):
  python slides/make_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import plot_results as pr  # noqa: E402


def main() -> None:
    df = pr.load_completed_dataframe(REPO / "results" / "experiments.csv")
    df = pr.apply_metric_override(df, REPO / "results" / "rain100l_epoch20.tsv")

    df_h = df[df["dataset"] == "Rain100H"].reset_index(drop=True)
    df_l = df[df["dataset"] == "Rain100L"].set_index("variant_name").reindex(df_h["variant_name"]).reset_index()

    cols = []
    for sub in (df_h, df_l):
        cols.append(pr._format_ranked_column(sub["psnr_db"], higher_better=True, fmt=".2f"))
        cols.append(pr._format_ranked_column(sub["ssim"], higher_better=True, fmt=".4f"))
        cols.append(pr._format_ranked_column(sub["lpips"], higher_better=False, fmt=".4f"))

    lines = [
        "% Gerado por slides/make_table.py -- não editar à mão",
        r"\begin{tabular}{lc ccc ccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{Rain100H (chuva densa)}} & \multicolumn{3}{c}{\textbf{Rain100L (chuva leve)}} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Variante & $\lambda$ & PSNR(Y)$\uparrow$ & SSIM(Y)$\uparrow$ & LPIPS$\downarrow$"
        r" & PSNR(Y)$\uparrow$ & SSIM(Y)$\uparrow$ & LPIPS$\downarrow$ \\",
        r"\midrule",
    ]
    for i, row in df_h.iterrows():
        name = pr._table_variant_name(row["loss_type"])
        lam = "--" if row["loss_type"] == "baseline" else pr._decimal_comma(f"{row['lambda_weight']:.2f}")
        cells = " & ".join(c[i] for c in cols)
        lines.append(f"{name} & {lam} & {cells} \\\\")
        if row["loss_type"] == "baseline":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]

    out = REPO / "slides" / "tabela_resultados.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"salvo: {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
