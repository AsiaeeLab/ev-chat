"""Publication figure generator for Figures 2-6 and supplementary replication plots.

All label sizes are calibrated so that every rendered glyph in the compiled PDF
is strictly >= 6.5 pt at journal/manuscript page width (0.98 \\textwidth).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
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


def save_both(fig: plt.Figure, figures_dir: Path, stem: str, *, full_canvas: bool = False) -> None:
    png_dir = figures_dir / "png"
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    bounds = {} if full_canvas else {"bbox_inches": "tight", "pad_inches": 0.05}
    fig.savefig(figures_dir / f"{stem}.pdf", **bounds)
    png = png_dir / f"{stem}.png"
    fig.savefig(png, dpi=300, **bounds)
    if full_canvas:
        shutil.copyfile(png, figures_dir / png.name)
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


def _tag_rows(fig, grid, rows):
    """Keep the panel letters on common column and row baselines."""
    for row, pair in enumerate(rows):
        y = grid[row, 0].get_position(fig).y1 + 24 / (72 * fig.get_figheight())
        for x, letter in zip((0.016, 0.505), pair):
            fig.text(x, y, f"{letter}.", fontsize=11, weight="bold", va="center")


def _volcano(ax, data, cohort):
    shift = data["scaled_effect"]
    log_p = -np.log10(data["p_raw"])
    hit = data["p_adjusted"] < 0.05
    ax.axvline(0, color=GRAY, lw=0.65, ls=":", zorder=0)
    nonsig = ax.scatter(shift[~hit], log_p[~hit], s=9, color=LGRAY, lw=0,
                        label="BH q ≥ 0.05")
    directions = []
    for mask, color, label in [(hit & (shift > 0), NAVY, "EV higher"),
                               (hit & (shift < 0), ORANGE, "Cell higher")]:
        directions.append(ax.scatter(shift[mask], log_p[mask], s=12, color=color,
                                     alpha=0.85, lw=0, label=f"{label} ({mask.sum()})"))
    # Raw-p coordinate of the last discovery at the cohort's 5% BH threshold.
    cutoff = ax.axhline(log_p[hit].min(), color=GRAY, lw=0.8, ls="--",
                        zorder=0, label=f"5% BH ({hit.sum()}/{len(hit)})")
    ax.legend(handles=[*directions, nonsig, cutoff], loc="lower left",
              bbox_to_anchor=(0, 1.025), frameon=False, ncol=2, borderaxespad=0,
              handlelength=1.35, handletextpad=0.4, columnspacing=1.4, labelspacing=0.25)
    ax.set_xlabel(f"{cohort} EV shift (Δ, rep. SD)")
    ax.set_ylabel("−log₁₀ p")
    ax.margins(x=0.055)
    ax.set_ylim(-0.025 * log_p.max(), log_p.max() * 1.14)


def _lineage_labels(lineages):
    short = {"Fibroblast, stromal and muscle": "Fibroblast, stromal\nand muscle",
             "Neural and glial cells": "Neural and glial", "B and plasma cells": "B and plasma"}
    return [short.get(name, name) for name in lineages]


@plt.rc_context(RC_STYLE)
def _make_fig2(res: Path, fig_dir: Path) -> None:
    bladder = pd.read_csv(res / "bladder_exact_z_categories.csv").set_index("recipient_id")
    colorectal = pd.read_csv(res / "colorectal_exact_z_categories.csv").set_index("recipient_id")
    aml = (pd.read_csv(res / "DataS6_blochl_sec_hematopoietic.csv")
           .query("comparison == 'EV_minus_Cell' and score == 'Z'")
           .rename(columns={"p_bh": "p_adjusted"}).set_index("cell_type"))
    effects = pd.read_csv(res / "DataS1_per_label_effects.csv").query(
        "dataset == 'bladder' and ligand_set == 'bovine_excluded' and score == 'Z'")
    depth = pd.read_csv(res / "provenance" / "TableS7_depth_per_sample_bladder.csv")

    fig = plt.figure(figsize=(7.4, 8.6))
    grid = fig.add_gridspec(3, 2, left=0.084, right=0.976, top=0.929, bottom=0.064,
                            wspace=0.34, hspace=0.54)
    _tag_rows(fig, grid, ("AB", "CD", "EF"))
    _volcano(fig.add_subplot(grid[0, 0]), bladder, "Bladder")

    split = grid[0, 1].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.45)
    heat = fig.add_subplot(split[0])
    # evtropism.line_tests serializes contrasts in sorted metadata line order.
    lines = sorted(depth["line"].unique())
    contrasts = effects["line_contrasts"].str.split(";", expand=True).astype(float)
    contrasts.columns = lines
    corr = contrasts.corr(method="spearman")
    pairs = corr.to_numpy()[np.triu_indices(len(lines), k=1)]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("line_rho", ["#eff5f8", NAVY])
    heat.imshow(corr, cmap=cmap, vmin=0.5, vmax=1, interpolation="nearest")
    for row, col in np.ndindex(corr.shape):
        rho = corr.iat[row, col]
        label = "1" if row == col else f"{rho:.2f}".lstrip("0")
        heat.text(col, row, label, ha="center", va="center",
                  color="white" if rho >= 0.80 else INK, fontsize=8.1)
    heat.set_xticks(range(len(lines)), lines, rotation=65, ha="right", rotation_mode="anchor")
    heat.set_yticks(range(len(lines)), lines)
    edges = np.arange(len(lines) - 1) + 0.5
    heat.set_xticks(edges, minor=True)
    heat.set_yticks(edges, minor=True)
    heat.grid(which="minor", color="white", linewidth=0.5)
    heat.tick_params(which="both", length=0, pad=2)
    heat.spines[:].set_visible(False)
    heat.set_xlabel(f"Median Spearman ρ = {np.median(pairs):+.3f}", labelpad=4)

    spread = fig.add_subplot(split[1])
    sd = effects["between_line_contrast_SD"]
    magnitude = effects["mean_EV_minus_cell"].abs()
    hit = effects["p_adjusted"] < 0.05
    ratio = (magnitude[hit] / sd[hit]).median()
    spread.scatter(sd[~hit], magnitude[~hit], s=8, color=LGRAY, lw=0)
    spread.scatter(sd[hit], magnitude[hit], s=9, color=NAVY, alpha=0.7, lw=0,
                   label=f"BH hits ({hit.sum()})\nMedian ratio = {ratio:.1f}×")
    x_max = sd.max() * 1.08
    spread.plot([0, x_max], [0, x_max], ls="--", lw=0.8, color=GRAY)
    spread.set(xlim=(0, x_max), ylim=(0, magnitude.max() * 1.07),
               xlabel="Between-line SD", ylabel="|Mean EV − cell shift|")
    spread.legend(loc="lower right", bbox_to_anchor=(1, 1.025), frameon=False,
                  borderaxespad=0, handlelength=0.8, handletextpad=0.3)

    _volcano(fig.add_subplot(grid[1, 0]), colorectal, "Colorectal")
    cross = fig.add_subplot(grid[1, 1])
    paired = bladder[["scaled_effect"]].join(colorectal[["scaled_effect"]], how="outer",
                                             lsuffix="_bl", rsuffix="_cr", validate="one_to_one")
    if paired.isna().any().any():
        raise ValueError("Cross-cohort scatter requires a shift in both cohorts for every recipient")
    x, y = paired["scaled_effect_bl"], paired["scaled_effect_cr"]
    match = np.sign(x) == np.sign(y)
    cross.axvline(0, color=GRAY, ls=":", lw=0.65, zorder=0)
    cross.axhline(0, color=GRAY, ls=":", lw=0.65, zorder=0)
    cross.scatter(x[~match], y[~match], s=10, color=LGRAY, lw=0)
    cross.scatter(x[match], y[match], s=10, color=NAVY, alpha=0.7, lw=0,
                  label=f"{match.mean():.1%} matching sign")
    fit_x = np.array([x.min(), x.max()])
    cross.plot(fit_x, np.polyval(np.polyfit(x, y, 1), fit_x), lw=1.1, color=ORANGE, label="OLS fit")
    cross.text(0.035, 0.96, f"Spearman ρ = {x.corr(y, method='spearman'):+.2f}",
               transform=cross.transAxes, va="top")
    cross.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=2, frameon=False,
                 borderaxespad=0, handlelength=1.3, handletextpad=0.4, columnspacing=0.9)
    cross.set(xlabel="Bladder EV shift (Δ, rep. SD)", ylabel="Colorectal EV shift (Δ, rep. SD)")

    leukemia = fig.add_subplot(grid[2, 0])
    _volcano(leukemia, aml, "AML SEC")
    tnk = "T and NK cells"
    tnk_median = aml.loc[aml["lineage"] == tnk, "scaled_effect"].median()
    leukemia.text(0.98, 0.96, f"T/NK median = {tnk_median:+.1f} SD",
                  transform=leukemia.transAxes, ha="right", va="top",
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    # Reserve room for lineage names and sample counts on the right-hand panel.
    bars = fig.add_subplot(grid[2, 1].subgridspec(1, 2, width_ratios=[0.16, 0.84], wspace=0)[1])
    order = bladder.groupby("lineage")["scaled_effect"].median().sort_values().index
    counts = bladder["lineage"].value_counts()
    cohort_summary = pd.read_csv(res / "three_cohort_T_NK.csv").set_index(["panel", "cohort"])
    shared = cohort_summary.loc["three_cohort_intersection"]
    y = np.arange(len(order))
    h = 0.24
    for table, cohort, label, color, offset in [
        (bladder, "bladder", "Bladder dUC", NAVY, h),
        (colorectal, "colorectal", "Colorectal dUC", LBLUE, 0),
        (aml, "AML", "AML SEC", TEAL, -h),
    ]:
        medians = table.groupby("lineage")["scaled_effect"].median().loc[order]
        bars.barh(y + offset, medians, height=h, color=color,
                  label=f"{label}, {cohort_summary.at[('full', cohort), 'slots']} pairs")
        bars.plot(shared.at[cohort, "T_NK_median"], order.get_loc(tnk) + offset,
                  marker="D", ms=4.1, ls="none", mfc="white", mec=color, mew=1.05)
    bars.axvline(0, lw=0.65, color=INK, zorder=0)
    bars.set_yticks(y, [f"{label} ({counts[name]})" for name, label in zip(order, _lineage_labels(order))])
    bars.tick_params(axis="y", length=0, pad=3)
    bars.set_ylim(-0.55, len(order) - 0.45)
    bars.set_xlabel("Median EV − cell shift (Δ, rep. SD)")
    handles, _ = bars.get_legend_handles_labels()
    slots = shared.at["bladder", "slots"]
    handles.append(plt.Line2D([], [], marker="D", ms=4.1, ls="none", mfc="white",
                              mec=INK, label=f"T/NK, {slots} shared pairs"))
    bars.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.025), frameon=False,
                ncol=2, borderaxespad=0, columnspacing=0.85, handlelength=1.1,
                handletextpad=0.45, labelspacing=0.25)
    save_both(fig, fig_dir, "fig2_paired_divergence", full_canvas=True)


@plt.rc_context(RC_STYLE)
def _make_fig3(res: Path, fig_dir: Path) -> None:
    fig = plt.figure(figsize=(7.4, 6.8))
    grid = fig.add_gridspec(2, 2, left=0.087, right=0.976, top=0.915, bottom=0.083,
                            wspace=0.35, hspace=0.56)
    _tag_rows(fig, grid, ("AB", "CD"))
    split = grid[0, 0].subgridspec(1, 2, width_ratios=[1.45, 0.95], wspace=0.22)
    proteins, venn = (fig.add_subplot(spec) for spec in split)
    depth = pd.read_csv(res / "provenance" / "TableS7_depth_per_sample_bladder.csv")
    lines = sorted(depth["line"].unique())
    # Table S7 reports total detected proteins before the bovine-homolog exclusion.
    for i, line in enumerate(lines):
        runs = depth.loc[depth["line"] == line].groupby("compartment")["n_pre_bovine_mask"]
        proteins.plot([i - 0.2, i + 0.2], runs.mean().loc[["EV", "cell"]],
                      color=LGRAY, lw=0.8, zorder=0)
        for group, offset, color, marker, label in [
            ("EV", -0.2, NAVY, "o", "EV"), ("cell", 0.2, ORANGE, "s", "Whole cell"),
        ]:
            values = runs.get_group(group)
            jitter = np.linspace(-0.21, 0.21, len(values))
            proteins.scatter(i + offset + jitter, values, s=13, marker=marker, color=color,
                             lw=0, label=label if i == 0 else None)
    proteins.set_xticks(range(len(lines)), lines, rotation=55, ha="right", rotation_mode="anchor")
    proteins.set(ylim=(0, 5500), ylabel="Detected proteins per sample", xlabel="Bladder cell line")
    proteins.set_yticks([0, 2000, 4000])
    proteins.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=2, frameon=False,
                    handlelength=0.7, handletextpad=0.4, columnspacing=0.8, borderaxespad=0)

    ranks = pd.read_csv(res / "TableS6_ligand_ranks.csv").query("~bovine")
    ev, cell = ranks["mean_rank_EV"] > 0, ranks["mean_rank_cell"] > 0
    venn.set(xlim=(-1.22, 1.22), ylim=(-1.05, 1.05), aspect="equal")
    venn.axis("off")
    for center, color in [(-0.42, NAVY), (0.42, ORANGE)]:
        venn.add_patch(Circle((center, 0), 0.75, facecolor=matplotlib.colors.to_rgba(color, 0.16),
                              edgecolor=color, lw=1))
    for x, value, color in [(-0.78, (ev & ~cell).sum(), NAVY), (0, (ev & cell).sum(), INK),
                            (0.78, (cell & ~ev).sum(), "#984418")]:
        venn.text(x, 0, str(value), ha="center", va="center", weight="bold", color=color)
    for x, name, total, color in [(-0.65, "EV", ev.sum(), NAVY), (0.65, "Cell", cell.sum(), "#984418")]:
        venn.text(x, 0.88, f"{name} ({total})", ha="center", va="bottom", color=color, fontsize=8.1)
    venn.text(0, -0.90, "Non-bovine\nCellChatDB ligands", ha="center", va="top")

    controls = fig.add_subplot(grid[0, 1])
    files = ["bladder_all_proteins_categories.csv", "bladder_exact_z_categories.csv",
             "bladder_complete_cases_categories.csv"]
    measured = [pd.read_csv(res / name)["p_adjusted"] for name in files]
    draws = (pd.read_csv(res / "TableS5_downsampling_runs.csv")
             .query("dataset == 'bladder' and ligand_set == 'all' and score == 'Z'")["n_sig_BH"])
    null = pd.read_csv(res / "mapping_null_summary.csv").query(
        "analysis == 'bladder_own_interactions' and null == 'within_class' and metric == 'n_significant_BH'"
    ).iloc[0]
    vals = [(q < 0.05).sum() for q in measured] + [draws.median(), null.null_median]
    bars = controls.bar(range(5), vals, width=0.62, color=[GRAY, NAVY, TEAL, LBLUE, LGRAY])
    lows = [draws.min(), null.null_q025]
    highs = [draws.max(), null.null_q975]
    controls.errorbar([3, 4], vals[3:], yerr=[np.subtract(vals[3:], lows), np.subtract(highs, vals[3:])],
                      fmt="none", ecolor=INK, lw=0.9, capsize=3)
    for bar, top in zip(bars, [*vals[:3], *highs]):
        controls.annotate(f"{bar.get_height():g}", (bar.get_x() + bar.get_width()/2, top),
                          xytext=(0, 4), textcoords="offset points", ha="center", va="bottom")
    total = len(measured[1])
    controls.axhline(total, color=GRAY, lw=0.8, ls=":")
    controls.set(ylim=(0, total * 1.05), ylabel="BH-significant cell types")
    controls.margins(x=0.018)
    controls.set_yticks([0, 200, 400, 600, total])
    controls.set_xticks(range(5), ["All\nproteins", "Standard\n(EVChat)", "All 36\nruns",
                                  "Depth-\nmatched", "Within-class\nshuffled"], fontsize=8.1)

    topology = pd.read_csv(res / "bladder_ECM_ablation.csv")
    medians = topology.pivot(index="lineage", columns="filter", values="median_delta").sort_values("membrane")
    slots = topology.groupby("filter")["slots"].first()
    strata = fig.add_subplot(grid[1, 0].subgridspec(1, 2, width_ratios=[0.30, 0.70], wspace=0)[1])
    y = np.arange(len(medians))
    for key, label, color, offset in [("all", "All ligands", GRAY, 0.24),
                                      ("omit ECM class", "Omit ECM class", ORANGE, 0),
                                      ("membrane", "Membrane-only", NAVY, -0.24)]:
        strata.barh(y + offset, medians[key], height=0.24, color=color, label=f"{label} ({slots[key]})")
    strata.axvline(0, color=INK, lw=0.65, zorder=0)
    strata.set_ylim(-0.55, len(y) - 0.45)
    strata.set_yticks(y, _lineage_labels(medians.index))
    strata.tick_params(axis="y", length=0, pad=3)
    strata.set_xlabel("Median EV shift (Δ, rep. SD)")
    strata.legend(loc="lower right", bbox_to_anchor=(1, 1.025), ncol=2, frameon=False,
                  columnspacing=0.9, handlelength=1.1, handletextpad=0.4, borderaxespad=0)

    ligands = fig.add_subplot(grid[1, 1])
    shares = pd.read_csv(res / "bladder_ligand_shares.csv").set_index("ligand_subunits")
    top = shares["Max_Share_Pct"].nlargest(10)
    bars = ligands.barh(np.arange(len(top)), top, height=0.66, color=PURPLE)
    ligands.set_yticks(np.arange(len(top)), top.index)
    ligands.set_ylim(len(top) - 0.45, -0.55)
    ligands.tick_params(axis="y", length=0, pad=3)
    ligands.bar_label(bars, labels=[f"{v:.1f}%" for v in top], padding=3)
    ligands.set_xlim(0, top.max() * 1.22)
    ligands.set_xlabel("Maximum absolute ligand share (%)")
    save_both(fig, fig_dir, "fig3_depth_and_topology", full_canvas=True)


# At 0.92 of the manuscript's 6.5-inch text width, 9.8 pt prints at 7.71 pt.
_MANUSCRIPT_STYLE = {
    **RC_STYLE, **dict.fromkeys(
        ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize"), 9.8),
    "legend.frameon": False, "legend.borderaxespad": 0, "legend.handlelength": 1.1,
    "legend.handletextpad": 0.4, "legend.columnspacing": 0.9,
    "xtick.major.size": 3, "ytick.major.size": 3,
}


def _panel_letters(fig, y, positions):
    for x, letter in positions:
        fig.text(x, y, f"{letter}.", ha="left", va="top", weight="bold", fontsize=13)


def _ols_line(ax, x, y, **style):
    endpoints = np.array([x.min(), x.max()])
    ax.plot(endpoints, np.polyval(np.polyfit(x, y, 1), endpoints), zorder=1, **style)


@plt.rc_context(_MANUSCRIPT_STYLE)
def _make_fig4(res: Path, fig_dir: Path) -> None:
    bladder = pd.read_csv(res / "TableS6_ligand_ranks.csv", float_precision="round_trip").set_index("gene")
    explant = pd.read_csv(res / "explant_bovine_ligand_ranks.csv", float_precision="round_trip").set_index("gene")
    fig = plt.figure(figsize=(7.6, 6.4))
    _panel_letters(fig, .986, [(.014, "A"), (.45, "B")])
    _panel_letters(fig, .465, [(.014, "C"), (.346, "D"), (.686, "E")])

    scatter = fig.add_axes([.088, .575, .307, .303])
    scatter.plot([0, 1], [0, 1], ls=":", lw=1.1, color=GRAY, zorder=0)
    for is_homolog, color, label in [(True, ORANGE, "Serum homologs"), (False, GRAY, "Other ligands")]:
        group = bladder.loc[bladder.bovine == is_homolog]
        scatter.scatter(group.mean_rank_cell, group.mean_rank_EV, s=20 if is_homolog else 15,
                        color=color, alpha=.86 if is_homolog else .55, lw=0,
                        zorder=3 if is_homolog else 2, label=f"{label} ({len(group)})")
    serum = bladder.loc[bladder.bovine]
    higher = (serum.mean_rank_EV > serum.mean_rank_cell).sum()
    fig.text(.082, .891, f"{higher}/{len(serum)} higher in EVs", va="bottom", color="#934113")
    scatter.set(xlim=(-.035, 1.035), ylim=(-.035, 1.035), xticks=[0, .5, 1], yticks=[0, .5, 1],
                xlabel="Mean rank in whole cells", ylabel="Mean rank in EVs")
    scatter.legend(loc="upper left", bbox_to_anchor=(.05, .983), bbox_transform=fig.transFigure, labelspacing=.12)

    dots = fig.add_axes([.645, .575, .326, .303])
    detected = explant.loc[explant.bovine & ((explant.tumor_detected + explant.adj_normal_detected) > 0)]
    cols = ["mean_rank_EV", "explant_mean_rank", "explant_adj_normal_mean_rank"]
    overlap = serum[cols[:1]].join(detected[cols[1:]], how="inner", validate="one_to_one")
    genes = ["THBS1", "FN1", "VTN", "C3", "COL6A1", "COL6A3", "COL1A1", "TNC", "COMP", "APOE", "APOA1"]
    mean_label = f"{len(overlap)}-ortholog mean"
    ranks = pd.concat([overlap.mean().to_frame(mean_label).T, overlap.loc[genes]])
    rows = np.r_[0, np.arange(1, len(ranks)) + .6]
    dots.axhspan(-.50, .55, color="#EDF2F4", ec="none")
    dots.hlines(rows[1:], 0, 1, lw=.55, color="#DFE4E6", zorder=0)
    for column, offset, marker, color, fill, label in [
        (cols[0], -.15, "o", ORANGE, ORANGE, "FBS-cultured bladder EV"),
        (cols[1], 0, "D", TEAL, TEAL, "Tumor explant EV (serum-free)"),
        (cols[2], .15, "o", NAVY, "white", "Adj.-normal explant EV (serum-free)"),
    ]:
        dots.scatter(ranks[column], rows + offset, s=23, marker=marker, facecolor=fill,
                     edgecolor=color, linewidth=.95, zorder=3, label=label)
    comp = detected.loc["COMP"]
    dots.text(.43, rows[ranks.index.get_loc("COMP")],
              f"{int(comp.tumor_detected)}/14 T, {int(comp.adj_normal_detected)}/14 N",
              ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
    dots.set(yticks=rows, yticklabels=ranks.index, ylim=(rows[-1]+.55, -.55),
             xlim=(-.035, 1.035), xticks=[0, .25, .5, .75, 1], xlabel="Mean within-sample rank")
    dots.get_yticklabels()[0].set_weight("bold")
    dots.tick_params(axis="y", length=0)
    dots.spines["left"].set_visible(False)
    dots.legend(loc="lower left", bbox_to_anchor=(-.54, 1.035), labelspacing=.12)

    pc = pd.read_csv(res / "TableS14_core_vesicle_pc1.csv", float_precision="round_trip")
    diag = pd.read_csv(res / "TableS14_variance_decomposition.csv", float_precision="round_trip").iloc[0]
    rod = fig.add_axes([.084, .155, .218, .224])
    for group, color in [("parental", GRAY), ("brain", ORANGE), ("lung", NAVY), ("bone", TEAL)]:
        runs = pc.loc[pc.tropism_group == group]
        rod.scatter(runs.detected_proteins, runs.pc1_score, color=color, s=27,
                    edgecolor="white", lw=.4, zorder=2, label=group.capitalize())
    _ols_line(rod, pc.detected_proteins, pc.pc1_score, color=INK, lw=1, ls="--")
    rod.set(xlabel="Detected proteins per run", ylabel=f"Proteome PC1 ({diag.pc1_var_pct:.1f}% var.)",
            xticks=[550, 650, 750], yticks=[-3, 0, 3])
    rod.text(0, 1.08, f"r(depth) = {diag.r_pc1_depth:+.3f}\nr(core-EV) = {diag.r_pc1_core:+.3f}",
             transform=rod.transAxes, va="bottom", linespacing=1.12)
    rod.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.40), labelspacing=.12)

    hoshino = pd.read_csv(res / "hoshino_108_core_depth.csv", float_precision="round_trip")
    depth = fig.add_axes([.422, .155, .218, .224])
    depth.scatter(hoshino.median_depth, hoshino.core_ev_mean_rank, s=13, color=NAVY, lw=0, alpha=.67)
    _ols_line(depth, hoshino.median_depth, hoshino.core_ev_mean_rank, color=ORANGE, lw=1.5)
    r, p = stats.pearsonr(hoshino.median_depth, hoshino.core_ev_mean_rank)
    depth.text(0, 1.08, f"{len(hoshino)} human EV lines\nr = {r:+.2f}, p = {p:.1e}".replace("e-0", "e-"),
               transform=depth.transAxes, va="bottom", linespacing=1.12)
    depth.set(xlabel="Median detected proteins\nper EV line", ylabel="Mean core-EV marker rank",
              xticks=[600, 1400, 2200], yticks=[.3, .5, .7, .9])

    checks = pd.read_csv(res / "rodrigues_organotropism_checks.csv")
    de = checks.loc[checks.outcome == "Gene_rank_differential_abundance"].set_index("unit")
    counts = fig.add_axes([.72, .155, .249, .224])
    for offset, units, color, label in [
        (.15, ["run_level_unadjusted", "subline_means_t_test"], ORANGE, "Unadjusted"),
        (-.15, ["run_level_core_EV_adjusted_OLS", "subline_means_core_EV_adjusted_OLS"], NAVY, "Core-EV adjusted"),
    ]:
        bars = counts.barh(np.array([1, 0]) + offset, de.loc[units, "bh5_discoveries"],
                           height=.24, color=color, label=label)
        counts.bar_label(bars, fmt="%d", padding=3)
    for y, unit, label in [(1, "run_level_unadjusted", "runs"), (0, "subline_means_t_test", "subline means")]:
        counts.text(0, y + .32, f"{de.at[unit, 'n_units']} {label}", va="bottom")
    counts.set(ylim=(-.46, 1.62), xlim=(0, 96), xticks=[0, 40, 80], yticks=[],
               xlabel="Differentially abundant\ngenes (BH q < 0.05)")
    counts.spines["left"].set_visible(False)
    counts.legend(loc="lower left", bbox_to_anchor=(-.03, 1.035), labelspacing=.12)
    save_both(fig, fig_dir, "fig4_two_confounders", full_canvas=True)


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
    sub_gs = outer_spec.subgridspec(1, 3, width_ratios=[1.08, 1.38, 1.77], wspace=0.04)
    ax_bip = fig.add_subplot(sub_gs[0])
    ax_lbl = fig.add_subplot(sub_gs[1])
    ax_dmb = fig.add_subplot(sub_gs[2])

    gains = rows_df[rows_df[diff_col] >= 0].sort_values(diff_col, ascending=False).copy()
    losses = rows_df[rows_df[diff_col] < 0].sort_values(diff_col, ascending=False).copy()
    n_g, n_l = len(gains), len(losses)

    # Vertical spacing with a clean visual gap between gains and losses
    gap = 0.58 if (n_g > 0 and n_l > 0) else 0.0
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

    x_box_l, x_box_r = 0.025, 0.76
    if n_g > 0:
        yA_c = float(np.mean(y_g))
        box_h_a = max(2.1, min(3.4, 0.72 * n_g))
        ax_bip.add_patch(FancyBboxPatch(
            (x_box_l, yA_c - box_h_a / 2), x_box_r - x_box_l, box_h_a,
            boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=col_a, edgecolor="none", zorder=4,
        ))
        center = ((x_box_l + x_box_r) / 2, yA_c)
        ax_bip.annotate(name_a, center, xytext=(0, 6.3), textcoords="offset points",
                        ha="center", va="center", color="white", weight="bold", zorder=5)
        ax_bip.annotate(sub_a, center, xytext=(0, -6.3), textcoords="offset points",
                        ha="center", va="center", color="white", zorder=5)
        anchors_A = np.linspace(yA_c + box_h_a * 0.36, yA_c - box_h_a * 0.36, n_g)
    else:
        anchors_A = np.array([])

    if n_l > 0:
        yB_c = float(np.mean(y_l))
        box_h_b = max(2.25, min(3.0, 0.78 * n_l))
        ax_bip.add_patch(FancyBboxPatch(
            (x_box_l, yB_c - box_h_b / 2), x_box_r - x_box_l, box_h_b,
            boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=col_b, edgecolor="none", zorder=4,
        ))
        center = ((x_box_l + x_box_r) / 2, yB_c)
        ax_bip.annotate(name_b, center, xytext=(0, 6.3), textcoords="offset points",
                        ha="center", va="center", color="white", weight="bold", zorder=5)
        ax_bip.annotate(sub_b, center, xytext=(0, -6.3), textcoords="offset points",
                        ha="center", va="center", color="white", zorder=5)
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
        verts = [(x_start, ys), (x_start + 0.08, ys), (x_end - 0.08, yt), (x_end, yt)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax_bip.add_patch(PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col,
                                   lw=lw, alpha=0.72, capstyle="round", zorder=2))
        ax_bip.scatter([x_end], [yt], s=14, color=col, edgecolor="white", lw=0.5, zorder=4)

    if y_mid is not None:
        ax_bip.axhline(y_mid, xmin=0.52, xmax=0.98, color="#D5D8DC", ls="--", lw=0.7, zorder=1)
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
                    color=INK)
    ax_lbl.text(0.50, y_max - 0.08, "Recipient cell type", ha="center", va="top",
                fontweight="bold", color=INK)

    # ---- RIGHT: ALIGNED DUMBBELL + NUMERIC ΔZ COLUMN ----
    x_lo, x_hi = xlim
    x_span = x_hi - x_lo
    x_div = x_hi + 0.04 * x_span
    x_txt = x_hi + 0.08 * x_span
    x_lim_r = x_hi + 0.45 * x_span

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
        ax_dmb.text(x_txt, yv, f"{d:+.2f}{star}", ha="left", va="center",
                    fontweight="bold" if star else "normal", color=col)

    ax_dmb.text(x_txt, y_max - 0.08, diff_header, ha="left", va="top",
                fontweight="bold", color="#566573")
    ax_dmb.spines["top"].set_visible(False)
    ax_dmb.spines["right"].set_visible(False)
    ax_dmb.spines["left"].set_visible(False)
    ax_dmb.spines["bottom"].set_bounds(x_lo, x_hi)
    ax_dmb.set_yticks([])
    if xticks is not None:
        ax_dmb.set_xticks(xticks)
    ax_dmb.set_xlabel(xlabel, labelpad=3)
    ax_dmb.xaxis.set_label_coords(.5 * x_span / (x_lim_r - x_lo), -.12)

    # Span the diagram so the key and the sender names stay legible at print size.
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
    bounds = outer_spec.get_position(fig)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(bounds.x0 + bounds.width / 2, bounds.y0 - .43 / fig.get_figheight()),
               ncol=len(handles))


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


@plt.rc_context(_MANUSCRIPT_STYLE)
def _make_fig5(res: Path, fig_dir: Path) -> None:
    atlas = pd.read_csv(res / "DataS7_hoshino_tumor_vs_nontumor.csv",
                        float_precision="round_trip").set_index("cell_type")
    luad = pd.read_csv(res / "DataS7b_luad_tme_engagement.csv", float_precision="round_trip")
    paired = pd.read_csv(res / "DataS8_surgical_explant_tme.csv", float_precision="round_trip")

    fig = plt.figure(figsize=(7.6, 8.8))
    _panel_letters(fig, .987, [(.014, "A")])
    _panel_letters(fig, .698, [(.014, "B")])
    _panel_letters(fig, .329, [(.014, "C"), (.567, "D")])

    names = {
        "central nervous system macrophage": "CNS macrophage", "Kupffer cell": "Kupffer cell",
        "microglial cell": "Microglia", "fibroblast": "Fibroblast", "macrophage": "Macrophage",
        "neutrophil": "Neutrophil", "monocyte": "Monocyte", "blood vessel endothelial cell": "Endothelium",
        "endothelial cell of lymphatic vessel": "Lymphatic endothelium",
    }
    bars = fig.add_axes([.229, .762, .318, .153])
    selected = atlas.loc[list(names)]
    y = np.arange(len(selected))
    bars.barh(y, selected.adj_diff_56vs11, height=.61,
              color=np.where(selected.adj_diff_56vs11 > 0, NAVY, ORANGE))
    bars.axvline(0, lw=.7, color=GRAY)
    for yi, row in enumerate(selected.itertuples()):
        stars = "***" if row.bonf_56vs11 < .05 else "**" if row.p_56vs11 < .01 else "*" if row.p_56vs11 < .05 else ""
        dx = 3 if row.adj_diff_56vs11 > 0 else -3
        bars.annotate(stars, (row.adj_diff_56vs11, yi), xytext=(dx, -1.5), textcoords="offset points",
                      va="center", ha="left" if dx > 0 else "right", weight="bold")
    bars.set(yticks=y, yticklabels=list(names.values()), ylim=(y[-1]+.55, -.55), xlim=(-3.2, 4.2),
             xticks=[-2, 0, 2, 4], xlabel="Core-EV-adjusted ΔZ")
    bars.tick_params(axis="y", length=0)
    bars.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, label=l) for c, l in [
        (NAVY, "Tumor (56 lines)"), (ORANGE, "Non-tumor (11 sources)")]]
    fig.legend(handles=handles, bbox_to_anchor=(.052, .985), loc="upper left", ncol=2)
    fig.text(.061, .946, "***Bonferroni p < 0.05   **p < 0.01   *p < 0.05", va="center")

    # Use the same cell-type definitions as the receipt's direct sender-level contrast.
    cell = atlas.index
    macrophage = cell.str.contains("macrophage", case=False) | cell.isin(["microglial cell", "Kupffer cell"])
    endothelial = cell.str.contains("endothelial cell", case=False)
    effects = [atlas.loc[mask, "adj_diff_56vs11"] for mask in (macrophage, endothelial)]
    if tuple(map(len, effects)) != (20, 33):
        raise ValueError("Expected 20 macrophage-related and 33 endothelial labels in Data S7")
    box = fig.add_axes([.665, .762, .309, .156])
    box.axhline(0, color=GRAY, ls=":", lw=.9)
    boxes = box.boxplot(effects, widths=.44, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK), whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY))
    rng = np.random.default_rng(52)
    for x, vals, patch, color in zip([1, 2], effects, boxes["boxes"], [NAVY, ORANGE]):
        patch.set(facecolor=matplotlib.colors.to_rgba(color, .13), edgecolor=color)
        box.scatter(x + rng.uniform(-.15, .15, len(vals)), vals, s=10, color=color, alpha=.68, lw=0, zorder=3)
    box.set(xticks=[1, 2], xticklabels=["Macrophage-\nrelated (20)", "Endothelial\n(33)"],
            ylabel="Adjusted ΔZ (56 vs 11)", yticks=[-2, 0, 2])
    # This annotation describes a separate, 52-solid-line contrast (receipt, Fig. 5).
    # Data S7 supplies the 56-vs-11 per-label effects shown in both sub-axes.
    fig.text(.656, .984, "52 solid-tumor lines:\nΔZ = +2.75 (p = 2.1×10⁻⁵)", va="top", linespacing=1.16)

    middle = fig.add_gridspec(1, 1, left=.028, right=.982, top=.681, bottom=.421)
    extremes = pd.concat([luad.nlargest(6, "diff"), luad.nsmallest(6, "diff")]).copy()
    extremes["label"] = extremes.cell_type.map(et.clean_ct_label).replace({
        "Tracheobronchial smooth muscle cell": "Tracheobronchial smooth muscle",
        "Pulmonary alveolar type 1 cell": "Alveolar type 1 cell",
    })
    extremes["star"] = np.select([extremes.p_bh < .01, extremes.p_bh < .05], ["**", "*"], default="")
    draw_bipartite_shift(
        fig, middle[0], extremes, label_col="label", za_col="luad7_mean", zb_col="nontum11_mean",
        diff_col="diff", star_col="star", name_a="NSCLC EVs", sub_a="7 lung lines",
        name_b="Non-tumor EVs", sub_b="11 sources", col_a=TEAL, col_b=ORANGE, panel_letter="",
        xlabel="Unadjusted compatibility (Z)", diff_header="ΔZ",
        xlim=(-3., 5.6), xticks=[-2, 0, 2, 4], legend_note="47 LUAD types   **q < 0.01   *q < 0.05",
    )

    immune = ["natural killer cell", "CD8-positive, alpha-beta T cell"]
    top = pd.concat([paired.nlargest(5, "cohen_dz"), paired.loc[paired.cell_type.isin(immune)],
                     paired.nsmallest(5, "cohen_dz")]).drop_duplicates("cell_type").sort_values("cohen_dz", ascending=False)
    short = {"conventional dendritic cell": "Conventional DC", "natural killer cell": "NK cell",
             "tracheobronchial smooth muscle cell": "Tracheobronchial smooth m.",
             "pulmonary artery endothelial cell": "Pulm. artery endothelium",
             "vein endothelial cell": "Vein endothelium", "alveolar type 1 fibroblast cell": "Alveolar type 1 fibroblast"}
    expl = fig.add_axes([.267, .101, .277, .202])
    y = np.arange(len(top))
    patches = expl.barh(y, top.cohen_dz, height=.62, color=np.where(top.cohen_dz > 0, NAVY, ORANGE))
    expl.bar_label(patches, labels=[f"{n}/14" for n in top.n_pos_of_14], padding=2)
    expl.axvline(0, lw=.7, color=GRAY)
    expl.set(yticks=y, yticklabels=[short.get(s, et.clean_ct_label(s)) for s in top.cell_type],
             xlim=(-1.0, 1.06), xticks=[-.5, 0, .5], ylim=(y[-1]+.6, -.6), xlabel="Paired Cohen’s dz (log-specificity S)")
    expl.tick_params(axis="y", length=0)
    expl.spines["left"].set_visible(False)
    # Direct paired contrast in the receipt: dz=0.533142965152914, p=0.067460791669954.
    # Retain the requested manuscript display precision for this annotation.
    fig.text(.024, .030, f"{(paired.p_bh < .05).sum()}/{len(paired)} BH hits\nMac vs. endo: dz = +0.53 (p = 0.068)",
             va="center", linespacing=1.12)

    heat = fig.add_axes([.566, .070, .427, .209])
    contributions = pd.read_csv(res / "lung_checkpoint_contributions.csv", float_precision="round_trip")
    pairs = ["HLA-E_CD94:NKG2A", "PVR_TIGIT", "NECTIN2_TIGIT"]
    columns = pd.MultiIndex.from_product([["LUAD lung", "healthy lung"], immune])
    matrix = contributions.pivot(index="pair", columns=["reference", "cell_type"], values="contribution_Z")
    values = matrix.loc[pairs, columns].to_numpy()
    det = pd.read_csv(res / "explant_detection.csv").set_index(["gene", "group"])
    hla = pd.read_csv(res / "explant_bovine_ligand_ranks.csv").set_index("gene").loc["HLA-E"]
    totals = det.loc["PVR", "preparations"]
    detections = [(hla.tumor_detected, hla.adj_normal_detected)] + [
        (det.at[(g, "tumor"), "detected"], det.at[(g, "adjacent normal"), "detected"]) for g in ["PVR", "NECTIN2"]]
    heat.imshow(values, cmap="Blues", vmin=0, vmax=values.max(), aspect="auto", interpolation="nearest")
    heat.set(xlim=(-2.12, 5.02), ylim=(2.58, -.55))
    heat.set_axis_off()
    for i, (name, (t, n)) in enumerate(zip(["HLA-E–\nCD94/\nNKG2A", "PVR–\nTIGIT", "NECTIN2–\nTIGIT"], detections)):
        heat.text(-.61, i, name, ha="right", va="center", linespacing=1.02)
        for j, v in enumerate(values[i]):
            heat.text(j, i, f"{v:+.2f}", ha="center", va="center",
                      color="white" if v > values.max() * .68 else "#101A22")
        heat.text(4.23, i, f"{int(t)}/{totals['tumor']} T,\n{int(n)}/{totals['adjacent normal']} N",
                  ha="center", va="center", color=INK if t or n else "#AC4A13",
                  weight="normal" if t or n else "bold", linespacing=1.13)
    heat.vlines([.5, 1.5, 2.5], -.5, 2.5, color="white", lw=[.75, 2., .75])
    heat.hlines([.5, 1.5], -.5, 3.5, color="white", lw=.9)
    for j, label in enumerate(["NK", "CD8+ T", "NK", "CD8+ T"]):
        heat.text(j, -.59, label, va="bottom", ha="center", clip_on=False)
    for x, label in [(.5, "LUAD"), (2.5, "Healthy")]:
        heat.text(x, -.91, label, ha="center", va="bottom", weight="bold", clip_on=False)
    heat.text(4.23, -.59, "Explant\ncounts", ha="center", va="bottom", clip_on=False)
    heat.text(1.5, 2.68, "Contribution to ΔZ", ha="center", va="top", clip_on=False)
    save_both(fig, fig_dir, "fig5_tumor_myeloid_tme", full_canvas=True)


@plt.rc_context(_MANUSCRIPT_STYLE)
def _make_fig6(res: Path, fig_dir: Path) -> None:
    tc = pd.read_csv(res / "DataS9_primary_human_tcell_ev.csv", float_precision="round_trip")
    activation = pd.read_csv(res / "tcell_dc_activation.csv", float_precision="round_trip").iloc[0]
    fig = plt.figure(figsize=(7.6, 8.4))
    _panel_letters(fig, .987, [(.014, "A")])
    _panel_letters(fig, .580, [(.014, "B"), (.505, "C")])
    _panel_letters(fig, .219, [(.014, "D")])

    flow = fig.add_gridspec(1, 1, left=.028, right=.982, top=.970, bottom=.692)
    focus = [
        "conventional dendritic cell", "dendritic cell", "plasmacytoid dendritic cell",
        "B cell", "macrophage", "classical monocyte", "natural killer cell",
        "CD8-positive, alpha-beta T cell", "endothelial cell of lymphatic vessel", "fibroblast",
    ]
    dock = tc.loc[tc["mode"] == "dock"].set_index("cell_type").loc[focus].reset_index()
    dock["label"] = dock.cell_type.map(et.clean_ct_label)
    dock["diff"] = dock.TcellEV7_Z - dock.SolidTumEV52_Z
    dock["star"] = np.select([dock.p_Z7_vs_tum52 < .01, dock.p_Z7_vs_tum52 < .05], ["**", "*"], default="")
    draw_bipartite_shift(
        fig, flow[0], dock, label_col="label", za_col="TcellEV7_Z", zb_col="SolidTumEV52_Z",
        diff_col="diff", star_col="star", name_a="T-cell EVs", sub_a="7 Hu runs",
        name_b="Solid-tumor EVs", sub_b="52 Hoshino lines", col_a=TEAL, col_b=ORANGE, panel_letter="",
        xlabel="Receptor-docking compatibility (Z)", diff_header="ΔZ",
        xlim=(-2.6, 11.4), xticks=[-2, 0, 2, 4, 6, 8, 10],
        extra_col="AT_Z_markerpos3", extra_label="Activated T-cell EVs", extra_col_color=PURPLE,
        legend_note="Welch   **p < 0.01   *p < 0.05",
    )

    cargo = pd.read_csv(res / "pxd075986_tcell_ev_cargo_ranks.csv", float_precision="round_trip").set_index("gene")
    proteins = ["GZMB", "CD2", "ITGAL", "ICAM1", "B2M", "ITGB2", "MIF", "CD3E", "ADAM10", "LGALS1"]
    ranks = cargo.loc[proteins]
    y = np.arange(len(ranks))
    bars = fig.add_axes([.105, .308, .345, .222])
    bars.barh(y - .19, ranks.AT_markerpos3_mean_rank, height=.36, color=TEAL,
              label=f"Activated (n={int(activation.activated_n)})")
    bars.barh(y + .19, ranks.NT_4_mean_rank, height=.36, color=NAVY,
              label=f"Non-activated (n={int(activation.resting_n)})")
    bars.set(yticks=y, yticklabels=["ITGB2†" if g == "ITGB2" else g for g in ranks.index],
             ylim=(y[-1]+.55, -.55), xlim=(0, 1), xticks=[0, .5, 1], xlabel="Mean within-sample cargo rank")
    bars.tick_params(axis="y", length=0)
    bars.legend(loc="lower left", bbox_to_anchor=(-.15, 1.03), ncol=2, columnspacing=.6, handlelength=.9)
    fig.text(.034, .242, "†In 642-gene serum-homolog filter", va="center")

    sensitivity = pd.read_csv(res / "tcell_dc_docking_sensitivity.csv", float_precision="round_trip").set_index("model")
    labels = {
        "all eligible slots": "All eligible LR pairs ({eligible_slots})",
        "omit ITGAL to ICAM1": "Omit ITGAL–ICAM1 (−{removed_slots})",
        "omit CD4 docking slots": "Omit CD4 docking pairs (−{removed_slots})",
        "adjust for detected genes": "Adjust for detected genes",
        "all eight runs": "Include all 8 runs",
    }
    changes = sensitivity.loc[list(labels)]
    sens = fig.add_axes([.528, .308, .449, .228])
    y = np.arange(len(changes))[::-1]
    patches = sens.barh(y, changes.delta_Z, height=.28, color=[NAVY, TEAL, TEAL, ORANGE, GRAY])
    for yi, (key, row) in zip(y, changes.iterrows()):
        sens.text(0, yi + .24, labels[key].format(eligible_slots=int(row.eligible_slots),
                                                 removed_slots=int(row.removed_slots)), va="bottom")
    sens.bar_label(patches, labels=[f"{v:+.2f} (p={p:.3f})" for v, p in zip(changes.delta_Z, changes.p_raw)], padding=3)
    sens.set(xlim=(0, 12.6), ylim=(-.42, 4.70), xticks=[0, 2, 4, 6, 8], yticks=[],
             xlabel="Activated − resting cDC docking (ΔZ)")
    sens.spines["left"].set_visible(False)
    sens.spines["bottom"].set_bounds(0, 8)

    ledger = pd.read_csv(res / "provenance" / "sample_ledger.csv")
    passed = ledger.loc[(ledger.cohort == "PXD075986") & ~ledger.excluded_in_primary]
    groups = [
        ("anti_CD3_CD28_IL2_activated", "Activated", TEAL, activation.activated_n,
         activation.activated_mean_detected, activation.activated_Z),
        ("non_activated", "Resting", NAVY, activation.resting_n, activation.resting_mean_detected, activation.resting_Z),
    ]
    strip = fig.add_axes([.198, .086, .501, .105])
    strip.set(xlim=(220, 1220), ylim=(-.48, 1.48), xticks=[250, 500, 750, 1000, 1200],
              xlabel="Detected genes per run")
    strip.spines["left"].set_visible(False)
    strip.tick_params(axis="y", length=0, pad=8)
    row_labels = []
    for yi, (condition, label, color, n, expected_mean, z) in zip([1, 0], groups):
        depths = passed.loc[passed.condition == condition, "retained_features"].sort_values().to_numpy()
        if len(depths) != n or not np.isclose(depths.mean(), expected_mean, rtol=0, atol=1e-10):
            raise ValueError(f"{label} detection depths disagree with the activation summary")
        strip.axhline(yi, lw=.65, color="#DCE2E4", zorder=0)
        # Offset the individual points vertically so the 285- and 286-gene runs remain visible.
        offsets = np.resize([-.15, .15], len(depths))
        strip.scatter(depths, yi + offsets, s=32, color=color, ec="white", lw=.45, zorder=3)
        strip.scatter(depths.mean(), yi, s=53, marker="D", fc="white", ec=INK, lw=1.15, zorder=4)
        strip.annotate(f"{depths.mean():.0f}", (depths.mean(), yi), xytext=(0, 7), textcoords="offset points",
                       ha="center", va="bottom", weight="bold")
        strip.text(1.31, yi, f"{z:+.2f}", transform=strip.get_yaxis_transform(), ha="center", va="center", weight="bold")
        row_labels.append(f"{label} (n={len(depths)})")
    strip.set_yticks([1, 0], row_labels)
    strip.text(1.31, 1.12, "Mean cDC docking Z", transform=strip.transAxes, ha="center", va="bottom")
    handles = [plt.Line2D([], [], ls="none", marker="o", color=GRAY, label="Individual run"),
               plt.Line2D([], [], ls="none", marker="D", mfc="white", mec=INK, label="Group mean")]
    strip.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.19, 1.09), ncol=2)
    save_both(fig, fig_dir, "fig6_primary_human_tcell_ev", full_canvas=True)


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
