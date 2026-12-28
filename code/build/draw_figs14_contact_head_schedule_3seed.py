"""Render Supplementary Figure S14 (complete 3-seed contact-head & schedule forest plot) from repo TSVs."""
import argparse
import csv
import math
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from publication_style import INK, EDGE, GRID

ROOT = Path(__file__).resolve().parents[2]
SUPP = ROOT / "tables/supplementary"
T_CRIT_DF2 = 4.302652729911275
COL_PDB = "#0b5d7a"
COL_CAMEO = "#b45617"

ROWS = [
    ("contact_res2d",                       "Res2D-only (4×Res2D)",        "reference_i02_contact"),
    ("constant_contact_weight_i02_contact", "Const. λ = 0.05 (I02)†",      "reference_i02_contact"),
    ("dora_i02_all33",                      "All-33 DoRA (I02)",           "reference_i02_contact"),
    ("i02_plus_rel_dist",                   "I02 + rel. dist.",            "reference_i02_contact"),
    ("contact_blocks6",                     "6-block head (I02)†",         "reference_i02_contact"),
    ("contact_blocks2",                     "2-block head (I02)†",         "reference_i02_contact"),
    ("constant_contact_weight_e11_joint",   "Const. λ = 0.05 (E11)†",      "reference_e11_joint"),
    ("contact_embedding_pair",              "Embedding-pair (I02)",        "reference_i02_contact"),
    ("contact_triangle_lite",               "Triangle-lite only (I02)†",   "reference_i02_contact"),
    ("contact_linear",                      "Linear pair head (I02)†",     "reference_i02_contact"),
]
SEEDS = [123, 2024, 3407]
COHORTS = [
    ("pdb_timesplit_2025_02_nr25",   COL_PDB,   "o", +0.16),
    ("cameo_timesplit_2025_02_nr25", COL_CAMEO, "s", -0.16),
]


def render(outdir: Path):
    mpl.rcParams.update({
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "axes.edgecolor": EDGE, "axes.linewidth": 0.75,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    })
    scores = {}
    with (SUPP / "S6_block04_S6_base112_contact_ranges.tsv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["distance_range"] in ("Short", "Medium", "Long"):
                scores[(r["model"], r["cohort"], r["distance_range"])] = float(r["AP_grouped"])
    with (SUPP / "S6_block05_Tier2_TableS6_common_metrics.tsv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["Short_AP_grouped"] != "":
                scores[(r["job"], r["cohort"], "Short")] = float(r["Short_AP_grouped"])
                scores[(r["job"], r["cohort"], "Medium")] = float(r["Medium_AP_grouped"])
                scores[(r["job"], r["cohort"], "Long")] = float(r["Long_AP_grouped"])

    fig, axes = plt.subplots(1, 2, figsize=(170.0 / 25.4, 120.0 / 25.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.11})
    fig.set_facecolor("white")
    n_rows = len(ROWS)
    ys = list(range(n_rows - 1, -1, -1))
    specs = [
        (axes[0], "Long",  "A  Long-range ΔAP (≥24 res.)",  (-0.235, 0.085)),
        (axes[1], "Short", "B  Short-range ΔAP (6–11 res.)", (-0.205, 0.065)),
    ]
    xticks = [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05]
    for ax, rng, title, xlim in specs:
        ax.set_facecolor("white")
        for idx, y in enumerate(ys):
            if idx == 0:
                ax.axhspan(y - 0.45, y + 0.45, color="#e9f5ef", zorder=0)
            elif idx % 2 == 1:
                ax.axhspan(y - 0.45, y + 0.45, color="#f5f7f9", zorder=0)
        ax.axhline(ys[5] - 0.5, color="#cfd8df", lw=0.65, ls=":", zorder=1)
        ax.axhline(ys[6] - 0.5, color="#cfd8df", lw=0.65, ls=":", zorder=1)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=1)
        ax.axvline(0.0, color=INK, lw=0.95, ls="--", alpha=0.80, zorder=2)
        for idx, (cfg, _, ref_cfg) in enumerate(ROWS):
            y = ys[idx]
            for cohort, col, mk, dy in COHORTS:
                ds = [scores[(f"{cfg}_seed{sd}", cohort, rng)] - scores[(f"{ref_cfg}_seed{sd}", cohort, rng)] for sd in SEEDS]
                mu = sum(ds) / 3.0
                sd_v = math.sqrt(sum((d - mu) ** 2 for d in ds) / 2.0)
                hw = T_CRIT_DF2 * sd_v / math.sqrt(3.0)
                yc = y + dy
                ax.scatter(ds, [yc] * 3, s=11, color=col, alpha=0.35, linewidths=0.0, zorder=3)
                ax.errorbar(mu, yc, xerr=[[hw], [hw]], fmt=mk, color=col, ecolor=col,
                            markersize=4.6, markeredgecolor="white", markeredgewidth=0.55,
                            elinewidth=1.45, capsize=2.3, capthick=1.1, zorder=4)
        ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=7)
        ax.set_xlabel("Paired 3-seed ΔAP (ablation − A4 Ref)", fontsize=7.9, color=INK, labelpad=4)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x:+.2f}" if x != 0 else "0.00" for x in xticks], fontsize=7.6)
        ax.set_ylim(-0.65, n_rows - 0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[1] for r in ROWS], fontsize=8.0, color=INK)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    h_pdb = mlines.Line2D([], [], color=COL_PDB, marker="o", markersize=5.0, markeredgecolor="white", markeredgewidth=0.5, lw=1.45, label="PDB (n = 369): mean ± 95% t-CI")
    h_cam = mlines.Line2D([], [], color=COL_CAMEO, marker="s", markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, lw=1.45, label="CAMEO (n = 2,869): mean ± 95% t-CI")
    h_sd = mlines.Line2D([], [], color="#5a6b78", marker="o", markersize=3.5, alpha=0.5, lw=0, label="Seeds (123, 2024, 3407)")
    fig.legend(handles=[h_pdb, h_cam, h_sd], loc="upper center", bbox_to_anchor=(0.51, 0.985), ncol=3, frameon=False, fontsize=7.6, columnspacing=1.0, handletextpad=0.4)
    fig.text(0.018, 0.016,
             "† Upgraded from 1-seed to full 3-seed coverage (seeds 123, 2024, 3407) in v1.1.0 (62/62 S6 configs).\n"
             "Matched A4 Ref: reference_i02_contact (I02 rows) or reference_e11_joint (E11 row); 95% paired t-CI (df = 2, t = 4.303).",
             fontsize=7.5, color="#495a67", ha="left", va="bottom", linespacing=1.3)
    fig.subplots_adjust(left=0.255, right=0.980, top=0.860, bottom=0.195, wspace=0.10)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / "FigS14_contact_head_schedule_3seed"
    fig.savefig(str(stem) + ".pdf", format="pdf")
    fig.savefig(str(stem) + ".svg", format="svg")
    fig.savefig(str(stem) + ".png", format="png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    render(ap.parse_args().outdir)
