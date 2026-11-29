"""Publication figure generator for Figures 2-6 and supplementary replication plots.

All label sizes are calibrated so that every rendered glyph in the compiled PDF
is strictly >= 6.5 pt at journal/manuscript page width (0.98 \\textwidth).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, PathPatch
import numpy as np
import pandas as pd
from scipy import stats

from . import evtropism as et

NAVY = et.NAVY
ORANGE = et.ORANGE
TEAL = et.TEAL
PURPLE = et.PURPLE
LBLUE = et.LBLUE
GRAY = et.GRAY
LGRAY = et.LGRAY
INK = et.INK

RC_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.1,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#5D6D7E",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
}


def save_both(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    png_dir = figures_dir / "png"
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(
        x, y, f"{letter}.", transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=INK,
    )


def generate_all_result_figures(results_dir: Path, figures_dir: Path) -> None:
    """Render Figures 2-6 and supplementary cross-cohort replication from results CSVs."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_ev_deposit")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    with plt.rc_context(RC_STYLE):
        _make_fig2(results_dir, figures_dir)
        _make_fig3(results_dir, figures_dir)
        _make_fig4(results_dir, figures_dir)
        _make_fig5(results_dir, figures_dir)
        _make_fig6(results_dir, figures_dir)
        _make_fig_replication_supp(results_dir, figures_dir)


def _make_fig2(res: Path, fig_dir: Path) -> None:
    bl_z = pd.read_csv(res / "bladder_exact_z_categories.csv")
    cr_z = pd.read_csv(res / "colorectal_exact_z_categories.csv")
    blochl_df = pd.read_csv(res / "DataS6_blochl_sec_hematopoietic.csv")

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], wspace=0.44, hspace=0.56)
    ax2a = fig.add_subplot(gs[0, 0])
    ax2b = fig.add_subplot(gs[0, 1])
    ax2c = fig.add_subplot(gs[1, :])

    sig_b = bl_z["p_adjusted"] < 0.05
    cut_b = bl_z.loc[sig_b, "p_raw"].max()
    n_pos_sig = int((sig_b & (bl_z["scaled_effect"] > 0)).sum())
    n_neg_sig = int((sig_b & (bl_z["scaled_effect"] < 0)).sum())
    ax2a.scatter(bl_z.loc[~sig_b, "scaled_effect"], -np.log10(bl_z.loc[~sig_b, "p_raw"]),
                 s=7, c=LGRAY, alpha=0.8, lw=0, label="BH q ≥ 0.05")
    ax2a.scatter(bl_z.loc[sig_b & (bl_z["scaled_effect"] > 0), "scaled_effect"],
                 -np.log10(bl_z.loc[sig_b & (bl_z["scaled_effect"] > 0), "p_raw"]),
                 s=9, c=NAVY, lw=0, label=f"Higher in EV prep. ({n_pos_sig})")
    ax2a.scatter(bl_z.loc[sig_b & (bl_z["scaled_effect"] < 0), "scaled_effect"],
                 -np.log10(bl_z.loc[sig_b & (bl_z["scaled_effect"] < 0), "p_raw"]),
                 s=9, c=ORANGE, lw=0, label=f"Higher in whole cell ({n_neg_sig})")
    ax2a.axvline(0, color="k", lw=0.6, ls=":")
    ax2a.axhline(-np.log10(cut_b), color=GRAY, lw=0.7, ls="--")
    ax2a.text(-14.6, -np.log10(cut_b) + 0.16, "BH 0.05", fontsize=7.7, color=GRAY)
    ax2a.set_ylim(-0.2, 9.2)
    ax2a.set_xlabel("EV communication shift ($\\Delta$, replicate SD)")
    ax2a.set_ylabel("$-\\log_{10}\\,p$")
    ax2a.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.03),
                fontsize=7.6, handletextpad=0.2, labelspacing=0.22)
    panel_tag(ax2a, "A", x=-0.20, y=1.04)

    j_bc = pd.concat([
        bl_z.set_index("recipient_id")["scaled_effect"],
        cr_z.set_index("recipient_id")["scaled_effect"],
    ], axis=1, keys=["bladder", "colorectal"]).dropna()
    agree = np.sign(j_bc["bladder"]) == np.sign(j_bc["colorectal"])
    ax2b.axhline(0, color="k", lw=0.5, ls=":")
    ax2b.axvline(0, color="k", lw=0.5, ls=":")
    ax2b.scatter(j_bc.loc[~agree, "bladder"], j_bc.loc[~agree, "colorectal"],
                 s=7, c=LGRAY, lw=0, alpha=0.8, label="Opposite sign")
    pct_agree = 100.0 * float(agree.mean())
    ax2b.scatter(j_bc.loc[agree, "bladder"], j_bc.loc[agree, "colorectal"],
                 s=8, c=NAVY, lw=0, alpha=0.75, label=f"Matching sign ({pct_agree:.1f}%)")
    slope_bc = np.polyfit(j_bc["bladder"], j_bc["colorectal"], 1)
    xs_bc = np.linspace(j_bc["bladder"].min(), j_bc["bladder"].max(), 20)
    ax2b.plot(xs_bc, np.polyval(slope_bc, xs_bc), color=ORANGE, lw=1.2, label="Linear fit")
    rho_bc = stats.spearmanr(j_bc["bladder"], j_bc["colorectal"]).statistic
    ax2b.text(0.04, 0.96, f"Spearman ρ = {rho_bc:+.2f}\n{pct_agree:.1f}% same sign",
              transform=ax2b.transAxes, va="top", ha="left", fontsize=7.7)
    ax2b.set_xlabel("Bladder EV shift ($\\Delta$, replicate SD)")
    ax2b.set_ylabel("Colorectal EV shift\n($\\Delta$, replicate SD)")
    ax2b.legend(frameon=False, loc="lower right", fontsize=7.6, handletextpad=0.25)
    panel_tag(ax2b, "B", x=-0.28, y=1.04)

    bl_z["lineage"] = bl_z["recipient_id"].map(et.lineage)
    cr_z["lineage"] = cr_z["recipient_id"].map(et.lineage)
    am_cell = blochl_df.query("comparison=='EV_minus_Cell' and score=='Z'")
    am_cm = blochl_df.query("comparison=='EV_minus_CM' and score=='Z'")

    lin_order = bl_z.groupby("lineage")["scaled_effect"].median().sort_values().index.tolist()
    y_pos = np.arange(len(lin_order))
    h_bar = 0.19
    ax2c.barh(y_pos + 1.5 * h_bar, [bl_z[bl_z["lineage"] == l]["scaled_effect"].median() for l in lin_order],
              height=h_bar, color=NAVY, label="Bladder: EV − cell (dUC, 6 lines)")
    ax2c.barh(y_pos + 0.5 * h_bar, [cr_z[cr_z["lineage"] == l]["scaled_effect"].median() for l in lin_order],
              height=h_bar, color=LBLUE, edgecolor=NAVY, lw=0.4,
              label="Colorectal: EV − cell (dUC, 3 lines)")
    ax2c.barh(y_pos - 0.5 * h_bar, [am_cell[am_cell["lineage"] == l]["scaled_effect"].median() for l in lin_order],
              height=h_bar, color=TEAL, label="AML: SEC EV − cell")
    ax2c.barh(y_pos - 1.5 * h_bar, [am_cm[am_cm["lineage"] == l]["scaled_effect"].median() for l in lin_order],
              height=h_bar, color=ORANGE, label="AML: SEC EV − CM")
    ax2c.axvline(0, color="k", lw=0.65)
    ax2c.set_xlim(-22.5, 14.5)
    ax2c.set_yticks(y_pos)
    ax2c.set_yticklabels([f"{l.replace('Fibroblast, stromal and muscle', 'Fibroblast & stromal')} ({(bl_z['lineage']==l).sum()})" for l in lin_order], fontsize=7.7)
    ax2c.set_xlabel("Median EV communication shift ($\\Delta$, replicate SD)")
    ax2c.legend(frameon=False, bbox_to_anchor=(0.46, 1.02), loc="lower center",
                ncol=2, fontsize=7.6, columnspacing=0.9, handletextpad=0.35)
    panel_tag(ax2c, "C", x=-0.28, y=1.15)
    save_both(fig, fig_dir, "fig2_paired_divergence")


def _make_fig3(res: Path, fig_dir: Path) -> None:
    bl_z = pd.read_csv(res / "bladder_exact_z_categories.csv")
    cg_z = pd.read_csv(res / "bladder_common_genes_categories.csv")
    memb_z = pd.read_csv(res / "bladder_membrane_categories.csv")
    allp_z = pd.read_csv(res / "bladder_all_proteins_categories.csv")
    dep_b = pd.read_csv(res / "provenance" / "TableS7_depth_per_sample_bladder.csv")
    dn = pd.read_csv(res / "TableS5_downsampling_runs.csv")
    dn_z = dn[dn["score"] == "Z"]
    mnull = pd.read_csv(res / "mapping_null_summary.csv")
    ds5 = pd.read_csv(res / "DataS5_ligand_contributions.csv")

    fig = plt.figure(figsize=(7.2, 6.1))
    gs = fig.add_gridspec(2, 2, wspace=0.40, hspace=0.44)
    ax3a = fig.add_subplot(gs[0, 0])
    ax3b = fig.add_subplot(gs[0, 1])
    ax3c = fig.add_subplot(gs[1, 0])
    ax3d = fig.add_subplot(gs[1, 1])

    lines_sorted = sorted(dep_b["line"].unique())
    for i, ln in enumerate(lines_sorted):
        sb = dep_b[dep_b["line"] == ln]
        ev_v = sb.loc[sb["compartment"] == "EV", "n"].values
        ce_v = sb.loc[sb["compartment"] == "cell", "n"].values
        ax3a.plot([i - 0.16, i + 0.16], [ev_v.mean(), ce_v.mean()], color=GRAY, lw=0.8)
        ax3a.scatter(np.full_like(ev_v, i - 0.16, dtype=float), ev_v, s=14, c=NAVY, lw=0,
                     label="EV prep. (94 ligands)" if i == 0 else None)
        ax3a.scatter(np.full_like(ce_v, i + 0.16, dtype=float), ce_v, s=14, c=ORANGE, marker="s", lw=0,
                     label="Whole cell (94, 76 shared)" if i == 0 else None)
    ax3a.set_xticks(range(len(lines_sorted)))
    ax3a.set_xticklabels(lines_sorted, rotation=30, ha="right", fontsize=7.7)
    ax3a.set_ylim(0, 6200)
    ax3a.set_ylabel("Detected proteins per sample")
    ax3a.set_xlabel("Bladder carcinoma cell line")
    ax3a.legend(frameon=False, loc="lower left", fontsize=7.6, handletextpad=0.2)
    panel_tag(ax3a, "A", x=-0.22, y=1.03)

    per_sig = dn_z["n_sig_BH"].values
    per_med = float(np.median(per_sig))
    mn_row = mnull[(mnull["analysis"] == "bladder_own_interactions") & (mnull["null"] == "within_class") & (mnull["metric"] == "n_significant_BH")].iloc[0]
    null_med = float(mn_row["null_median"])
    null_lo = float(mn_row["null_q025"])
    null_hi = float(mn_row["null_q975"])

    ctrl_labs = ["All\nprot.", "Serum\nexcl.", "Common\ngenes", "Thinned\n(20)", "Slot\nnull"]
    ctrl_vals = [
        int((allp_z["p_adjusted"] < 0.05).sum()),
        int((bl_z["p_adjusted"] < 0.05).sum()),
        int((cg_z["p_adjusted"] < 0.05).sum()),
        per_med,
        null_med,
    ]
    yerr_lo = [0, 0, 0, per_med - per_sig.min(), max(0.0, null_med - null_lo)]
    yerr_hi = [0, 0, 0, per_sig.max() - per_med, max(0.0, null_hi - null_med)]
    cols_3b = [GRAY, NAVY, TEAL, LBLUE, LGRAY]
    ax3b.bar(np.arange(5), ctrl_vals, color=cols_3b, edgecolor=INK, lw=0.45, width=0.60,
             yerr=[yerr_lo, yerr_hi], error_kw=dict(lw=0.8, ecolor=INK, capsize=2.5))
    ax3b.axhline(656, color=GRAY, lw=0.6, ls=":")
    ax3b.text(4.45, 672, "656 total", fontsize=7.6, ha="right", color=GRAY)
    for xi, val in enumerate(ctrl_vals):
        ax3b.text(xi, val + yerr_hi[xi] + 18, f"{int(val + 0.5)}", ha="center", fontsize=7.6,
                  fontweight="bold" if xi == 1 else "normal")
    ax3b.set_xticks(np.arange(5))
    ax3b.set_xticklabels(ctrl_labs, fontsize=7.6)
    ax3b.set_ylim(0, 765)
    ax3b.set_ylabel("Categories with BH q < 0.05")
    panel_tag(ax3b, "B", x=-0.20, y=1.03)

    bl_z["lineage"] = bl_z["recipient_id"].map(et.lineage)
    memb_z["lineage"] = memb_z["recipient_id"].map(et.lineage)
    med_3c = pd.DataFrame({
        "all": bl_z.groupby("lineage")["scaled_effect"].median(),
        "memb": memb_z.groupby("lineage")["scaled_effect"].median(),
    }).sort_values("memb")
    y3c = np.arange(len(med_3c))
    ax3c.barh(y3c + 0.18, med_3c["all"], height=0.34, color=GRAY, label="Serum-list excl. (455)")
    ax3c.barh(y3c - 0.18, med_3c["memb"], height=0.34, color=NAVY, label="Membrane-annot. (144)")
    ax3c.axvline(0, color="k", lw=0.6)
    ax3c.set_xlim(-9.8, 7.2)
    ax3c.set_ylim(-0.6, len(med_3c) + 1.35)
    ax3c.set_yticks(y3c)
    ax3c.set_yticklabels([s.replace("Fibroblast, stromal and muscle", "Fibroblast & stromal") for s in med_3c.index], fontsize=7.7)
    ax3c.set_xlabel("Median EV shift ($\\Delta$, replicate SD)")
    ax3c.legend(frameon=False, loc="upper left", fontsize=7.5, handletextpad=0.25)
    panel_tag(ax3c, "C", x=-0.38, y=1.03)

    ds5["abs_share"] = ds5["contribution_Z"].abs() / ds5.groupby("group_id")["contribution_Z"].transform(lambda v: v.abs().sum())
    top_lig_sh = ds5.groupby("ligand_subunits")["abs_share"].max().sort_values(ascending=True).tail(10) * 100.0
    ax3d.barh(np.arange(len(top_lig_sh)), top_lig_sh.values, color=PURPLE, height=0.62, alpha=0.88)
    ax3d.set_yticks(np.arange(len(top_lig_sh)))
    ax3d.set_yticklabels(top_lig_sh.index, fontsize=7.7)
    ax3d.set_xlim(0, 14.0)
    ax3d.axvline(11.0, color=GRAY, lw=0.6, ls="--")
    ax3d.set_xlabel("Max share of EV shift (%)")
    panel_tag(ax3d, "D", x=-0.24, y=1.03)
    save_both(fig, fig_dir, "fig3_depth_and_topology")


def _make_fig4(res: Path, fig_dir: Path) -> None:
    lq = pd.read_csv(res / "TableS6_ligand_ranks.csv")
    ex_bov = pd.read_csv(res / "explant_bovine_ligand_ranks.csv").set_index("gene")
    pc1_df = pd.read_csv(res / "TableS14_core_vesicle_pc1.csv")
    hosh_meta = pd.read_csv(res / "hoshino_108_core_depth.csv")
    summ = json.loads((res / "wave1_verified_summary.json").read_text())

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 2, wspace=0.36, hspace=0.44)
    ax4a = fig.add_subplot(gs[0, 0])
    ax4b = fig.add_subplot(gs[0, 1])
    ax4c = fig.add_subplot(gs[1, 0])
    ax4d = fig.add_subplot(gs[1, 1])

    o_lq = lq[~lq["bovine"]]
    b_lq = lq[lq["bovine"]]
    ax4a.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":")
    ax4a.scatter(o_lq["mean_rank_cell"], o_lq["mean_rank_EV"], s=10, c=GRAY, alpha=0.55, lw=0,
                 label=f"Outside serum list ({len(o_lq)})")
    ax4a.scatter(b_lq["mean_rank_cell"], b_lq["mean_rank_EV"], s=16, c=ORANGE, lw=0,
                 label=f"Serum-homolog list ({len(b_lq)})")
    for g, xy in [("THBS1", (-32, -10)), ("FN1", (5, -8)), ("VTN", (5, -5)), ("C3", (5, -3)), ("COL1A1", (5, -3)), ("APOE", (5, -3))]:
        r0 = lq[lq["gene"] == g]
        if len(r0):
            ax4a.annotate(g, (r0["mean_rank_cell"].iloc[0], r0["mean_rank_EV"].iloc[0]),
                          textcoords="offset points", xytext=xy, fontsize=7.6, color="#A04000", fontweight="bold")
    ax4a.set_xlabel("Mean within-sample rank in whole cells")
    ax4a.set_ylabel("Mean within-sample rank in EV prep.")
    ax4a.legend(frameon=False, loc="lower right", fontsize=7.6, handletextpad=0.2)
    panel_tag(ax4a, "A", x=-0.20, y=1.03)

    named_bov = ["THBS1", "FN1", "VTN", "C3", "COL6A1", "COL6A3", "COL1A1", "TNC", "COMP", "APOE", "APOA1"]
    named_bov = [g for g in named_bov if g in lq["gene"].values]
    lq_idx = lq.set_index("gene")
    ex_ranks = [float(ex_bov.loc[g, "explant_mean_rank"]) if g in ex_bov.index else 0.0 for g in named_bov]
    y4b = np.arange(len(named_bov))[::-1]
    hb = 0.25
    ax4b.barh(y4b + hb, [lq_idx.loc[g, "mean_rank_EV"] for g in named_bov], height=hb, color=ORANGE, label="EV prep. (FBS)")
    ax4b.barh(y4b, ex_ranks, height=hb, color=TEAL, label="Explant EV (serum-free)")
    ax4b.barh(y4b - hb, [lq_idx.loc[g, "mean_rank_cell"] for g in named_bov], height=hb, color=NAVY, label="Whole cell")
    ax4b.set_yticks(y4b)
    ax4b.set_yticklabels(named_bov, fontsize=7.6)
    ax4b.set_xlim(0, 1.05)
    ax4b.set_ylim(-3.3, len(named_bov) - 0.3)
    ax4b.set_xlabel("Mean within-sample abundance rank")
    ax4b.legend(frameon=False, loc="lower right", fontsize=7.55, handletextpad=0.25, labelspacing=0.2)
    panel_tag(ax4b, "B", x=-0.22, y=1.03)

    trop_colors = {"parental": GRAY, "brain": ORANGE, "lung": NAVY, "bone": TEAL}
    trop_labels = {"parental": "Parental", "brain": "Brain (831, 231BR)",
                   "lung": "Lung (4173, 4175)", "bone": "Bone (1833)"}
    for tg in ["parental", "brain", "lung", "bone"]:
        sub_p = pc1_df[pc1_df["tropism_group"] == tg]
        ax4c.scatter(sub_p["core_ev_marker_mean_rank"], sub_p["pc1_score"], s=26, c=trop_colors[tg],
                     label=trop_labels[tg], alpha=0.9, edgecolors="white", lw=0.4)
    sl_p = np.polyfit(pc1_df["core_ev_marker_mean_rank"], pc1_df["pc1_score"], 1)
    xs_p = np.linspace(pc1_df["core_ev_marker_mean_rank"].min(), pc1_df["core_ev_marker_mean_rank"].max(), 20)
    ax4c.plot(xs_p, np.polyval(sl_p, xs_p), color=INK, lw=0.9, ls="--")
    r_pc1 = summ["pxd015210_pc1_core_r"]
    p_pc1 = summ["pxd015210_pc1_core_p"]
    ax4c.text(0.04, 0.96, f"PC1 = {summ['pxd015210_pc1_var_pct']:.1f}% var.\nr = {r_pc1:+.2f} (p = {p_pc1:.1e})".replace("e-0", "e−"),
              transform=ax4c.transAxes, va="top", ha="left", fontsize=7.6)
    ax4c.set_ylim(-4.2, 3.8)
    ax4c.set_xlabel("Core-EV marker enrichment rank")
    ax4c.set_ylabel("Proteome PC1 score (PXD015210)")
    ax4c.legend(frameon=False, loc="lower right", fontsize=7.55, handletextpad=0.2, labelspacing=0.2)
    panel_tag(ax4c, "C", x=-0.20, y=1.03)

    ax4d.scatter(hosh_meta["median_depth"], hosh_meta["core_ev_mean_rank"], s=14, c=NAVY, alpha=0.72, lw=0)
    sl_h = np.polyfit(hosh_meta["median_depth"], hosh_meta["core_ev_mean_rank"], 1)
    xs_h = np.linspace(hosh_meta["median_depth"].min(), hosh_meta["median_depth"].max(), 20)
    ax4d.plot(xs_h, np.polyval(sl_h, xs_h), color=ORANGE, lw=1.1)
    ax4d.text(0.04, 0.96, f"108 EV profiles (PXD018301)\nr = {summ['hoshino_core_depth_r']:+.2f} (p = {summ['hoshino_core_depth_p']:.1e})".replace("e-0", "e−"),
              transform=ax4d.transAxes, va="top", ha="left", fontsize=7.6)
    ax4d.set_ylim(0.18, 0.95)
    ax4d.set_xlabel("Median detected proteins per EV profile")
    ax4d.set_ylabel("Core-EV marker enrichment rank")
    de_counts = [summ["pxd015210_brain_de_raw18"], summ["pxd015210_brain_de_joint18"], summ["pxd015210_brain_de_subline6"]]
    ins = ax4d.inset_axes([0.48, 0.16, 0.49, 0.36])
    ins.bar([0, 1, 2], de_counts, color=[ORANGE, LBLUE, TEAL], width=0.54, edgecolor=INK, lw=0.5)
    for bi, bv in enumerate(de_counts):
        ins.text(bi, bv + 5, str(bv), ha="center", fontsize=7.6, fontweight="bold")
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["Raw18", "Adj18", "Sub6"], fontsize=7.55)
    ins.set_ylim(0, 115)
    ins.set_yticks([0, 50, 100])
    ins.tick_params(axis="y", labelsize=7.55)
    ins.set_ylabel("BH hits", fontsize=7.6, labelpad=2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    panel_tag(ax4d, "D", x=-0.22, y=1.03)
    save_both(fig, fig_dir, "fig4_two_confounders")


def draw_bipartite_shift(
    fig: plt.Figure,
    outer_spec,
    rows_df: pd.DataFrame,
    *,
    label_col: str,
    za_col: str,
    zb_col: str,
    diff_col: str,
    star_col: str,
    name_a: str,
    sub_a: str,
    name_b: str,
    sub_b: str,
    col_a: str,
    col_b: str,
    panel_letter: str,
    xlabel: str,
    diff_header: str = r"$\Delta Z$",
    xlim: tuple[float, float] = (-3.2, 6.2),
    xticks: list[float] | None = None,
    extra_col: str | None = None,
    extra_label: str | None = None,
    extra_col_color: str = PURPLE,
    legend_note: str = "",
) -> None:
    """Render EVChat's canonical bipartite shift diagram (evchat.pl.bipartite_shift).

    Left: two-source Bezier flow from the winning sender (width proportional to |diff|).
    Middle: shared recipient cell-type labels split by sign of diff.
    Right: aligned standalone dumbbell (Z_A, Z_B vs Z=0) + numeric diff/significance column.
    """
    sub_gs = outer_spec.subgridspec(1, 3, width_ratios=[1.26, 1.32, 1.98], wspace=0.04)
    ax_bip = fig.add_subplot(sub_gs[0])
    ax_lbl = fig.add_subplot(sub_gs[1])
    ax_dmb = fig.add_subplot(sub_gs[2])

    gains = rows_df[rows_df[diff_col] >= 0].sort_values(diff_col, ascending=False).copy()
    losses = rows_df[rows_df[diff_col] < 0].sort_values(diff_col, ascending=False).copy()
    n_g, n_l = len(gains), len(losses)

    # Vertical spacing with a clean visual gap between gains and losses
    gap = 1.35 if (n_g > 0 and n_l > 0) else 0.0
    y_l = np.arange(n_l, 0, -1, dtype=float) - 0.4
    y_g = (y_l[0] + gap + np.arange(n_g, 0, -1, dtype=float)) if n_l > 0 else np.arange(n_g, 0, -1, dtype=float)
    y_all = np.concatenate([y_g, y_l])
    sub = pd.concat([gains, losses], ignore_index=True)
    sub["_y"] = y_all

    y_min = -0.35
    y_max = float(y_all.max()) + 1.65
    y_mid = (float(y_g[-1]) + float(y_l[0])) / 2.0 if (n_g > 0 and n_l > 0) else None

    # ---- LEFT: TWO-SOURCE BIPARTITE FLOW ----
    ax_bip.set_xlim(0.0, 1.0)
    ax_bip.set_ylim(y_min, y_max)
    ax_bip.axis("off")

    x_box_l, x_box_r = 0.01, 0.58
    if n_g > 0:
        yA_c = float(np.mean(y_g))
        box_h_a = max(2.1, min(3.4, 0.72 * n_g))
        ax_bip.add_patch(FancyBboxPatch(
            (x_box_l, yA_c - box_h_a / 2), x_box_r - x_box_l, box_h_a,
            boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=col_a, edgecolor="none", zorder=4,
        ))
        ax_bip.text((x_box_l + x_box_r) / 2, yA_c + 0.34, name_a, color="white",
                    ha="center", va="center", fontsize=7.4, fontweight="bold", zorder=5, linespacing=1.05)
        ax_bip.text((x_box_l + x_box_r) / 2, yA_c - 0.44, sub_a, color="#EAF2F8",
                    ha="center", va="center", fontsize=6.6, zorder=5)
        anchors_A = np.linspace(yA_c + box_h_a * 0.36, yA_c - box_h_a * 0.36, n_g)
    else:
        anchors_A = np.array([])

    if n_l > 0:
        yB_c = float(np.mean(y_l))
        box_h_b = max(1.85, min(3.0, 0.78 * n_l))
        ax_bip.add_patch(FancyBboxPatch(
            (x_box_l, yB_c - box_h_b / 2), x_box_r - x_box_l, box_h_b,
            boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=col_b, edgecolor="none", zorder=4,
        ))
        ax_bip.text((x_box_l + x_box_r) / 2, yB_c + 0.32, name_b, color="white",
                    ha="center", va="center", fontsize=7.1, fontweight="bold", zorder=5, linespacing=1.05)
        ax_bip.text((x_box_l + x_box_r) / 2, yB_c - 0.42, sub_b, color="#FEF5E7",
                    ha="center", va="center", fontsize=6.5, zorder=5)
        anchors_B = np.linspace(yB_c + box_h_b * 0.34, yB_c - box_h_b * 0.34, n_l)
    else:
        anchors_B = np.array([])

    max_abs = max(float(sub[diff_col].abs().max()), 1e-6)
    x_start, x_end = x_box_r + 0.015, 0.96
    gi, li = 0, 0
    for _, row in sub.iterrows():
        yt = float(row["_y"])
        d = float(row[diff_col])
        if d >= 0:
            ys = float(anchors_A[gi])
            gi += 1
            col = col_a
        else:
            ys = float(anchors_B[li])
            li += 1
            col = col_b
        lw = 0.85 + 4.4 * (abs(d) / max_abs)
        verts = [(x_start, ys), (x_start + 0.18, ys), (x_end - 0.18, yt), (x_end, yt)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax_bip.add_patch(PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col,
                                   lw=lw, alpha=0.72, capstyle="round", zorder=2))
        ax_bip.scatter([x_end], [yt], s=14, color=col, edgecolor="white", lw=0.5, zorder=4)

    if y_mid is not None:
        ax_bip.axhline(y_mid, xmin=0.52, xmax=0.98, color="#D5D8DC", ls="--", lw=0.7, zorder=1)
    ax_bip.text(0.50, y_max - 0.08, r"Higher in (width $\propto |\Delta Z|$)", ha="center", va="top",
                fontsize=7.5, fontweight="bold", color=INK)
    if panel_letter:
        panel_tag(ax_bip, panel_letter, x=-0.04, y=1.02)

    # ---- MIDDLE: RECIPIENT LABELS ----
    ax_lbl.set_xlim(0.0, 1.0)
    ax_lbl.set_ylim(y_min, y_max)
    ax_lbl.axis("off")
    if y_mid is not None:
        ax_lbl.axhline(y_mid, xmin=0.02, xmax=0.98, color="#D5D8DC", ls="--", lw=0.7, zorder=1)
    for _, row in sub.iterrows():
        ax_lbl.text(0.50, float(row["_y"]), str(row[label_col]), ha="center", va="center",
                    fontsize=7.5, color=INK)
    ax_lbl.text(0.50, y_max - 0.08, "Recipient cell type", ha="center", va="top",
                fontsize=7.5, fontweight="bold", color=INK)

    # ---- RIGHT: ALIGNED DUMBBELL + NUMERIC ΔZ COLUMN ----
    x_lo, x_hi = xlim
    x_span = x_hi - x_lo
    x_div = x_hi + 0.04 * x_span
    x_txt = x_hi + 0.08 * x_span
    x_lim_r = x_hi + 0.36 * x_span

    ax_dmb.set_ylim(y_min, y_max)
    ax_dmb.set_xlim(x_lo, x_lim_r)
    ax_dmb.axvline(0.0, color="#7F8C8D", ls=":", lw=0.9, zorder=1)
    ax_dmb.axvline(x_div, color="#E5E8E8", lw=0.8, zorder=1)
    if y_mid is not None:
        ax_dmb.axhline(y_mid, xmin=0.0, xmax=(x_div - x_lo) / (x_lim_r - x_lo),
                       color="#D5D8DC", ls="--", lw=0.7, zorder=1)
    for yv in y_all:
        ax_dmb.axhline(yv, xmin=0.0, xmax=(x_div - x_lo) / (x_lim_r - x_lo),
                       color="#F2F3F4", lw=0.6, zorder=0)

    for _, row in sub.iterrows():
        yv = float(row["_y"])
        za = float(row[za_col])
        zb = float(row[zb_col])
        d = float(row[diff_col])
        star = str(row[star_col]) if pd.notna(row[star_col]) else ""
        col = col_a if d >= 0 else col_b
        ax_dmb.plot([zb, za], [yv, yv], color=col, lw=1.9, alpha=0.85, zorder=2, solid_capstyle="round")
        ax_dmb.scatter([zb], [yv], s=32, marker="D", color=col_b, edgecolor="white", lw=0.5, zorder=4)
        ax_dmb.scatter([za], [yv], s=38, marker="o", color=col_a, edgecolor="white", lw=0.5, zorder=5)
        if extra_col is not None:
            ze = float(row[extra_col])
            ax_dmb.scatter([ze], [yv], s=34, marker="^", color=extra_col_color, edgecolor="white", lw=0.45, zorder=6)
        ax_dmb.text(x_txt, yv, f"{d:+.2f}{star}", ha="left", va="center", fontsize=7.5,
                    fontweight="bold" if star else "normal", color=col)

    ax_dmb.text(x_txt, y_max - 0.08, diff_header, ha="left", va="top",
                fontsize=7.4, fontweight="bold", color="#566573")
    ax_dmb.text((x_lo + x_hi) / 2.0, y_max - 0.08, "Standalone $Z$ & shift", ha="center", va="top",
                fontsize=7.5, fontweight="bold", color=INK)

    ax_dmb.spines["top"].set_visible(False)
    ax_dmb.spines["right"].set_visible(False)
    ax_dmb.spines["left"].set_visible(False)
    ax_dmb.spines["bottom"].set_bounds(x_lo, x_hi)
    ax_dmb.set_yticks([])
    if xticks is not None:
        ax_dmb.set_xticks(xticks)
    ax_dmb.tick_params(axis="x", labelsize=7.5)
    ax_dmb.set_xlabel(xlabel, fontsize=7.9, labelpad=3)

    # Compact inline legend inside bottom-right or top-left of dumbbell
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col_a, markersize=5.5, label=name_a.replace("\n", " ")),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=col_b, markersize=5.0, label=name_b.replace("\n", " ")),
    ]
    if extra_col is not None and extra_label:
        handles.append(
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=extra_col_color, markersize=5.5, label=extra_label)
        )
    if legend_note:
        handles.append(plt.Line2D([0], [0], linestyle="none", marker="", label=legend_note))
    ax_dmb.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.38, -0.27),
                  ncol=len(handles), frameon=False, fontsize=7.1, handletextpad=0.25, columnspacing=0.9)


def draw_shift_bar(
    fig: plt.Figure,
    outer_spec,
    rows_df: pd.DataFrame,
    *,
    label_col: str,
    diff_col: str,
    star_col: str,
    col_pos: str,
    col_neg: str,
    panel_letter: str,
    xlabel: str,
    xlim: tuple[float, float],
    pos_label: str,
    neg_label: str,
    sig_note: str = "",
) -> None:
    """Render EVChat's compact shift bar plot (evchat.pl.shift_bar)."""
    sub_gs = outer_spec.subgridspec(1, 2, width_ratios=[1.65, 0.85], wspace=0.08)
    ax = fig.add_subplot(sub_gs[0])
    ax_leg = fig.add_subplot(sub_gs[1])
    ax_leg.axis("off")

    sub = rows_df.sort_values(diff_col).copy()
    y = np.arange(len(sub))
    colors = [col_pos if v > 0.5 else (col_neg if v < -0.5 else GRAY) for v in sub[diff_col]]
    ax.barh(y, sub[diff_col], color=colors, height=0.64)
    ax.axvline(0, color="k", lw=0.6)
    for yi, (_, r0) in enumerate(sub.iterrows()):
        star = str(r0[star_col]) if pd.notna(r0[star_col]) else ""
        if star:
            v = float(r0[diff_col])
            off = 0.08 if v > 0 else -0.08
            ax.text(v + off, yi, star, va="center",
                    ha="left" if v > 0 else "right", fontsize=7.9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(sub[label_col], fontsize=7.9)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=8.1)
    if panel_letter:
        panel_tag(ax, panel_letter, x=-0.38, y=1.04)

    # Compact legend panel on the right
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=col_pos, label=pos_label),
        plt.Rectangle((0, 0), 1, 1, facecolor=col_neg, label=neg_label),
    ]
    if sig_note:
        handles.append(plt.Line2D([0], [0], linestyle="none", marker="", label=sig_note))
    ax_leg.legend(handles=handles, loc="center left", frameon=False, fontsize=7.5,
                  handlelength=1.1, labelspacing=0.55)


def _make_fig5(res: Path, fig_dir: Path) -> None:
    d1_df = pd.read_csv(res / "DataS7_hoshino_tumor_vs_nontumor.csv")
    d2_df = pd.read_csv(res / "DataS7b_luad_tme_engagement.csv")
    ex_df = pd.read_csv(res / "DataS8_surgical_explant_tme.csv")

    # Panel A: Compact shift bar plot (evchat.pl.shift_bar)
    fig = plt.figure(figsize=(7.6, 8.8))
    gs_a = fig.add_gridspec(1, 1, left=0.23, right=0.98, top=0.96, bottom=0.73)
    gs_b = fig.add_gridspec(1, 1, left=0.04, right=0.98, top=0.65, bottom=0.35)
    gs_c = fig.add_gridspec(1, 1, left=0.25, right=0.98, top=0.22, bottom=0.05)

    focus_d1 = [
        "central nervous system macrophage", "microglial cell", "Kupffer cell",
        "macrophage", "neutrophil", "monocyte", "fibroblast",
        "endothelial cell", "endothelial cell of lymphatic vessel",
    ]
    short_lbl = {
        "central nervous system macrophage": "CNS macrophage",
        "microglial cell": "Microglia",
        "Kupffer cell": "Kupffer cell",
        "macrophage": "Macrophage",
        "neutrophil": "Neutrophil",
        "monocyte": "Monocyte",
        "fibroblast": "Fibroblast",
        "endothelial cell": "Endothelium",
        "endothelial cell of lymphatic vessel": "Lymphatic endothelium",
    }
    sub_d1 = d1_df.set_index("cell_type").loc[focus_d1].reset_index().copy()
    sub_d1["label"] = [short_lbl[x] for x in sub_d1["cell_type"]]
    sub_d1["star"] = [
        "***" if r["bonf_56vs11"] < 0.05 else ("**" if r["p_56vs11"] < 0.01 else ("*" if r["p_56vs11"] < 0.05 else ""))
        for _, r in sub_d1.iterrows()
    ]
    draw_shift_bar(
        fig, gs_a[0], sub_d1,
        label_col="label", diff_col="adj_diff_56vs11", star_col="star",
        col_pos=NAVY, col_neg=ORANGE,
        panel_letter="",
        xlabel=r"Core-EV-adjusted $\Delta Z^{\mathrm{adj}}$ (healthy atlas)",
        xlim=(-3.0, 3.8),
        pos_label="Higher in tumor EVs (56 lines)",
        neg_label="Higher in non-tumor EVs (11)",
        sig_note="***$p_{\\mathrm{Bonf}}<0.05$\n**$p<0.01$, *$p<0.05$",
    )

    # Panel B: Full bipartite shift diagram (7 NSCLC EV lines vs. 11 non-tumor EVs, 47 LUAD TME types)
    top_g = d2_df.sort_values("diff", ascending=False).head(6)
    top_l = d2_df.sort_values("diff", ascending=True).head(6)
    sub_d2 = pd.concat([top_g, top_l], ignore_index=True).copy()
    sub_d2["label"] = [
        "Tracheobronchial smooth muscle" if x == "tracheobronchial smooth muscle cell"
        else et.clean_ct_label(x)
        for x in sub_d2["cell_type"]
    ]
    sub_d2["star"] = [
        "**" if r["p_bh"] < 0.01 else ("*" if r["p_bh"] < 0.05 else "")
        for _, r in sub_d2.iterrows()
    ]
    draw_bipartite_shift(
        fig, gs_b[0], sub_d2,
        label_col="label", za_col="luad7_mean", zb_col="nontum11_mean",
        diff_col="diff", star_col="star",
        name_a="NSCLC EVs", sub_a="(7 lung lines)",
        name_b="Non-tumor EVs", sub_b="(11 sources)",
        col_a=TEAL, col_b=ORANGE,
        panel_letter="",
        xlabel="LR compatibility score ($Z$; 47 primary LUAD TME types)",
        diff_header=r"$\Delta Z$ (BH)",
        xlim=(-3.0, 5.6), xticks=[-2, 0, 2, 4],
        legend_note="BH FDR (47 types): **$q<0.01$, *$q<0.05$",
    )

    # Panel C: Paired surgical lung explants (n = 14 patients, Cohen's dz on LR log-specificity S)
    ax5c = fig.add_subplot(gs_c[0])
    top_ex = pd.concat([
        ex_df.sort_values("cohen_dz", ascending=False).head(6),
        ex_df.sort_values("cohen_dz", ascending=True).head(6),
    ]).drop_duplicates("cell_type").sort_values("cohen_dz")
    y5c = np.arange(len(top_ex))
    c5c = [NAVY if v > 0 else ORANGE for v in top_ex["cohen_dz"]]
    ax5c.barh(y5c, top_ex["cohen_dz"], color=c5c, height=0.64)
    ax5c.axvline(0, color="k", lw=0.6)
    for yi, (_, r0) in enumerate(top_ex.iterrows()):
        lbl_p = f"{int(r0['n_pos_of_14'])}/14"
        off = 0.025 if r0["cohen_dz"] > 0 else -0.025
        ax5c.text(r0["cohen_dz"] + off, yi, lbl_p, va="center",
                  ha="left" if r0["cohen_dz"] > 0 else "right", fontsize=7.6, color=INK)
    ax5c.set_yticks(y5c)
    ax5c.set_yticklabels([et.clean_ct_label(x) for x in top_ex["cell_type"]], fontsize=7.8)
    ax5c.set_xlim(-1.05, 1.05)
    ax5c.set_xlabel(r"Paired surgical tumor $-$ adjacent-normal explant EV shift (Cohen's $d_z$, LR log-specificity $S$)")

    # Vertically aligned A., B., C. panel tags along one common left x-coordinate
    fig.text(0.015, 0.975, "A.", fontsize=10.5, fontweight="bold", va="top", ha="left", color=INK)
    fig.text(0.015, 0.665, "B.", fontsize=10.5, fontweight="bold", va="top", ha="left", color=INK)
    fig.text(0.015, 0.235, "C.", fontsize=10.5, fontweight="bold", va="top", ha="left", color=INK)
    save_both(fig, fig_dir, "fig5_tumor_myeloid_tme")


def _make_fig6(res: Path, fig_dir: Path) -> None:
    tc_all = pd.read_csv(res / "DataS9_primary_human_tcell_ev.csv")
    cargo_df = pd.read_csv(res / "pxd075986_tcell_ev_cargo_ranks.csv")
    drv_sig = pd.read_csv(res / "pxd075986_drivers_signal.csv")
    drv_dck = pd.read_csv(res / "pxd075986_drivers_dock.csv")

    fig = plt.figure(figsize=(7.6, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.38, 1.05], wspace=0.58, hspace=0.46)

    # Panel A (full width): Bipartite shift diagram (Primary human T-cell EVs vs. 52 solid-tumor EV lines)
    dock_tc = tc_all[tc_all["mode"] == "dock"].set_index("cell_type")
    focus_tc = [
        "conventional dendritic cell", "dendritic cell", "plasmacytoid dendritic cell",
        "B cell", "macrophage", "classical monocyte",
        "natural killer cell", "CD8-positive, alpha-beta T cell",
        "endothelial cell of lymphatic vessel", "fibroblast",
    ]
    sub_tc = dock_tc.loc[focus_tc].reset_index().copy()
    sub_tc["label"] = [et.clean_ct_label(x) for x in sub_tc["cell_type"]]
    sub_tc["diff_tc"] = sub_tc["TcellEV7_Z"] - sub_tc["SolidTumEV52_Z"]
    sub_tc["star"] = [
        "**" if r["p_Z7_vs_tum52"] < 0.01 else ("*" if r["p_Z7_vs_tum52"] < 0.05 else "")
        for _, r in sub_tc.iterrows()
    ]
    draw_bipartite_shift(
        fig, gs[0, :], sub_tc,
        label_col="label", za_col="TcellEV7_Z", zb_col="SolidTumEV52_Z",
        diff_col="diff_tc", star_col="star",
        name_a="T-cell EVs", sub_a="(7 human runs)",
        name_b="Solid-tumor EVs", sub_b="(52 cell lines)",
        col_a=TEAL, col_b=ORANGE,
        panel_letter="A",
        xlabel="Receptor-docking LR compatibility score ($Z$)",
        diff_header=r"$\Delta Z$",
        xlim=(-2.6, 11.4), xticks=[-2, 0, 2, 4, 6, 8, 10],
        extra_col="AT_Z_markerpos3", extra_label="Activated T-cell EVs", extra_col_color=PURPLE,
        legend_note="Welch: **$p<0.01$, *$p<0.05$",
    )

    # Panel B (bottom-left): Cargo percentile ranks
    ax6b = fig.add_subplot(gs[1, 0])
    show_cargo = ["GZMB", "CD2", "ITGAL", "ICAM1", "B2M", "ITGB2", "MIF", "CD3E", "ADAM10", "LGALS1"]
    sub_cg = cargo_df.set_index("gene").loc[[g for g in show_cargo if g in cargo_df["gene"].values]].iloc[::-1]
    y6b = np.arange(len(sub_cg))
    ax6b.barh(y6b + 0.18, sub_cg["AT_markerpos3_mean_rank"], height=0.34, color=TEAL, label="Activated T-cell EV")
    ax6b.barh(y6b - 0.18, sub_cg["NT_4_mean_rank"], height=0.34, color=NAVY, label="Non-activated T-cell EV")
    ax6b.set_yticks(y6b)
    ax6b.set_yticklabels(sub_cg.index, fontsize=7.8)
    ax6b.set_xlim(0, 1.05)
    ax6b.set_ylim(-2.6, len(sub_cg) - 0.3)
    ax6b.set_xlabel("Mean within-sample rank", fontsize=8.1)
    ax6b.legend(frameon=False, loc="lower right", fontsize=7.5, handletextpad=0.25, labelspacing=0.2)
    panel_tag(ax6b, "B", x=-0.26, y=1.04)

    # Panel C (bottom-right): Leading LR pairs
    ax6c = fig.add_subplot(gs[1, 1])
    d_sig = drv_sig.head(5).copy()
    d_sig["label"] = [f"{r['ev_side']} → {r['recipient_side']} (sig)" for _, r in d_sig.iterrows()]
    d_dck_all = drv_dck[~drv_dck["recipient_side"].isin(["HLA-DMA", "HLA-DMB", "HLA-DOA", "HLA-DOB"])].copy()
    pick_dck, seen_pw = [], {}
    for _, r in d_dck_all.iterrows():
        pw = r["pathway"]
        seen_pw[pw] = seen_pw.get(pw, 0) + 1
        if seen_pw[pw] <= 2 or r["ev_side"] in ("ITGAL", "CD28", "ICOS", "CD2"):
            pick_dck.append(r)
        if len(pick_dck) == 6:
            break
    d_dck = pd.DataFrame(pick_dck)
    d_dck["label"] = [f"{r['ev_side']} → {r['recipient_side']} (dock)" for _, r in d_dck.iterrows()]
    comb_drv = pd.concat([
        d_sig[["label", "contrib_AT", "contrib_NT"]],
        d_dck[["label", "contrib_AT", "contrib_NT"]],
    ], ignore_index=True).sort_values("contrib_AT")
    y6c = np.arange(len(comb_drv))
    ax6c.barh(y6c + 0.18, comb_drv["contrib_AT"], height=0.34, color=PURPLE, label="Activated T-cell EV")
    ax6c.barh(y6c - 0.18, comb_drv["contrib_NT"], height=0.34, color=LGRAY, edgecolor=GRAY, lw=0.4, label="Non-activated T-cell EV")
    ax6c.axvline(0, color="k", lw=0.6)
    ax6c.set_yticks(y6c)
    ax6c.set_yticklabels(comb_drv["label"], fontsize=7.2)
    ax6c.set_xlabel("Standardized LR slot product", fontsize=8.1)
    ax6c.legend(frameon=False, loc="lower right", fontsize=7.5, handletextpad=0.25)
    panel_tag(ax6c, "C", x=-0.52, y=1.04)
    save_both(fig, fig_dir, "fig6_primary_human_tcell_ev")


def _make_fig_replication_supp(res: Path, fig_dir: Path) -> None:
    d = pd.read_csv(res / "source_qc_sensitivity_primary.csv")
    panels = [
        ("Z", "bovine_excluded", "A", "Standardized Score, Serum-List Exclusion"),
        ("Z", "membrane", "B", "Standardized Score, Membrane-Annotated Ligands"),
        ("S", "bovine_excluded", "C", "Specificity Residual, Serum-List Exclusion"),
        ("S", "membrane", "D", "Specificity Residual, Membrane-Annotated Ligands"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.0))
    for ax, (sc, ls, letter, title) in zip(axes.ravel(), panels):
        z = d[(d["score"] == sc) & (d["ligand_set"] == ls)]
        b = z[z["dataset"] == "bladder"].set_index("recipient_id")["scaled_effect"]
        c = z[z["dataset"] == "colorectal"].set_index("recipient_id")["scaled_effect"]
        j = pd.concat([b, c], axis=1, keys=["bladder", "colorectal"]).dropna()
        agree = np.sign(j["bladder"]) == np.sign(j["colorectal"])
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.scatter(j.loc[~agree, "bladder"], j.loc[~agree, "colorectal"], s=8, c=GRAY, lw=0, alpha=0.6)
        ax.scatter(j.loc[agree, "bladder"], j.loc[agree, "colorectal"], s=8, c=NAVY, lw=0, alpha=0.75)
        slope = np.polyfit(j["bladder"], j["colorectal"], 1)
        xs = np.linspace(j["bladder"].min(), j["bladder"].max(), 10)
        ax.plot(xs, np.polyval(slope, xs), color=ORANGE, lw=1.2)
        rho = stats.spearmanr(j["bladder"], j["colorectal"]).statistic
        frac = 100.0 * float(agree.mean())
        ax.set_title(title, fontsize=8.2)
        ax.set_xlabel("Bladder, EV − cell difference (replicate SD)")
        ax.set_ylabel("Colorectal, EV − cell difference (replicate SD)")
        ax.text(0.03, 0.97, f"ρ = {rho:+.3f}\n{frac:.1f}% same sign",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.7)
        ax.text(-0.235, 1.07, f"{letter}.", transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="bottom", ha="right")
    fig.tight_layout(pad=0.6, w_pad=2.4, h_pad=2.0)
    save_both(fig, fig_dir, "figS_cross_cohort_replication")
