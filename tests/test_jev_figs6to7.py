"""Offline checks for the JEV v8 tables and mirrored Figure 5–7 plates.

The width-mode tests render fresh plates in temporary directories. No test
requires the raw cache or regenerates analysis results.
"""

import hashlib
from itertools import combinations
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys

import fitz
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures/wave1"
FIVE = "fig5_confounders_and_bovine"
STEMS = ["fig5_tumor_myeloid_tme", "fig6_primary_human_tcell_ev"]
CDC = "conventional dendritic cell"
STROMA = "Fibroblast, stromal and muscle"
ME = "Mac_minus_Endo"


def read(name, index=None):
    return pd.read_csv(
        ROOT / "results" / (name + ".csv"),
        index_col=index,
        float_precision="round_trip",
    )


def table(name, index=None):
    return read("jev_v8_fig" + name, index)


def close(actual, expected, tol=2e-12):
    np.testing.assert_allclose(
        np.asarray(actual, float), np.asarray(expected, float), rtol=0, atol=tol
    )


def native():
    return read("tiered_bovine_native_Z_sensitivity", "policy")


def bh(frame):
    close(frame.q, stats.false_discovery_control(frame.p.to_numpy(), method="bh"))


def check_welch(row, one, zero):
    """SciPy independently supplies the Welch-Satterthwaite interval and df."""
    a, b = np.asarray(one), np.asarray(zero)
    t = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = t.confidence_interval()
    assert (row.n1, row.n0) == (len(a), len(b))
    close(
        [row.mean1, row.mean0, row.delta, row.lo, row.hi, row.df, row.p],
        [a.mean(), b.mean(), a.mean() - b.mean(), lo, hi, t.df, t.pvalue],
    )


def check_adjusted(row, values, indicator, covariate):
    """Independent partial regression on the group residual after adjustment."""
    x = np.column_stack([np.ones(len(values)), covariate])
    group = np.asarray(indicator, float)
    y = np.asarray(values, float)
    g = group - x @ np.linalg.lstsq(x, group, rcond=None)[0]
    beta = g @ y / (g @ g)
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0] - beta * g
    df = len(g) - 3
    se = np.sqrt(residual @ residual / (g @ g) / df)
    low, high = stats.t.interval(0.95, df, loc=beta, scale=se)
    close(
        [row.delta, row.se, row.df, row.lo, row.hi, row.p],
        [beta, se, df, low, high, 2 * stats.t.sf(abs(beta / se), df)],
    )


def test_healthy_atlas_and_sender_inference():
    gold = read("DataS7_hoshino_tumor_vs_nontumor", "cell_type")
    d = table("6A_types", "cell_type").loc[gold.index]
    assert len(d) == d.index.nunique() == 656 and d.n_pairs.eq(800).all()
    assert d.lineage.equals(gold.lineage)
    close(
        d[["mean1", "mean0", "delta", "t", "p", "q"]],
        gold[
            [
                "tum56_raw_mean",
                "nontum11_raw_mean",
                "adj_diff_56vs11",
                "t_56vs11",
                "p_56vs11",
                "bh_56vs11",
            ]
        ],
    )
    units = table("6B_senders", "sender")
    assert units.index.nunique() == len(units) == 67
    assert units.group.value_counts().to_dict() == dict(solid=52, blood=4, control=11)
    close(units[ME], units.Mac - units.Endo)
    close(units.loc[units.group == "control", ME].mean(), -1.790898, 5e-7)
    broad = table("6A_lineages", "lineage")
    focus = table("6A_focused", "group")
    assert len(broad) == 8 and broad.n_types.sum() == 656 and not (broad.q < 0.05).any()
    close(
        broad.loc[["Endothelial cells", "Myeloid cells"], "q"], [0.050257214646937] * 2
    )
    assert focus.n_types.to_dict() == dict(Mac=20, Endo=33, DC=14, Mono=8, Fibro=20)
    assert set(focus.index[focus.q < 0.05]) == {"Mac", "Endo"}
    close(focus.loc[["Mac", "Endo"], "delta"].round(2), [1.38, -1.31])
    for family in (broad, focus):
        bh(family)
        for key, row in family.iterrows():
            subset = gold.lineage.eq(key) if family is broad else d[key]
            assert row.n_types == subset.sum()
            close(row.delta, gold.loc[subset, "adj_diff_56vs11"].mean())
            check_adjusted(row, units[key], units.group != "control", units.core10)


def test_solid_contrast_and_signed_pair_partition():
    d = table("6B_senders").query("group != 'blood'")
    r = table("6C_contrast").iloc[0]
    check_adjusted(r, d[ME], d.group == "solid", d.core10)
    orig = native().loc["full_642_excluded"]
    close(
        [r.n1, r.n0, r.delta, r.p],
        orig[
            [
                "hoshino_solid_lines",
                "hoshino_controls",
                "hoshino_core10_adj_delta_Z",
                "hoshino_core10_adj_p",
            ]
        ],
    )
    solid = d[d.group == "solid"]
    means = (
        (solid[ME] - r.slope * (solid.core10 - r.cov_center))
        .groupby(solid.origin)
        .mean()
    )
    assert (
        len(means) == 14
        and means.sort_values(ascending=False).index.tolist()
        == solid.origin.unique().tolist()
    )

    all_pairs = table("6C_all_pairs")
    assert len(all_pairs) == orig.hoshino_pairs == 800
    assert all_pairs.c_p.abs().is_monotonic_decreasing
    close(
        all_pairs.c_p,
        np.sqrt(799) * all_pairs.sender_contrast * all_pairs.recipient_contrast,
    )
    close(all_pairs.c_p.sum(), r.delta)
    close(all_pairs.net_pct, 100 * all_pairs.c_p / r.delta)
    close(all_pairs.signed_gross_pct, 100 * all_pairs.c_p / all_pairs.c_p.abs().sum())
    summary = table("6C_top8_pairs")
    pd.testing.assert_frame_equal(
        summary.iloc[:8], all_pairs.iloc[:8], check_dtype=False
    )
    assert len(summary) == 9 and summary.pair.iloc[-1] == "Remaining 792"
    for key in ["net_pct", "signed_gross_pct", "c_p"]:
        close(summary[key].iloc[-1], all_pairs[key].iloc[8:].sum())
    close(summary.net_pct.sum(), 100)
    close(summary.iloc[-1][["signed_gross_pct", "net_pct"]], [17.90, 75.04], 0.005)
    top = summary.iloc[:8]
    assert (top.c_p < 0).sum() == 1 and top.signed_gross_pct.abs().max() < 1.2
    assert "ITGA1+ITGB1" in top.receptor_subunits.values
    close(top.sender_contrast_sign, np.sign(top.sender_contrast))
    close(top.receptor_mac_minus_endo_sign, np.sign(top.recipient_contrast))
    term = top.iloc[0]
    assert (term.sender_subunits, term.receptor_subunits) == ("LAMB2", "ITGA6+ITGB1")
    assert (term.solid52, term.control11) == (5, 8)
    assert term.sender_contrast_sign == term.receptor_mac_minus_endo_sign == -1
    close([term.c_p, term.net_pct], [0.12581879853208164, 4.569405197125659])
    assert top.loc[top.pair == "LAMB2_CD44", "receptor_mac_minus_endo_sign"].item() == 1


def test_luad_models_and_checkpoints():
    gold = read("DataS7b_luad_tme_engagement", "cell_type")
    d = table("6D_luad47", "cell_type").loc[gold.index]
    assert len(d) == 47 and d.raw_n1.eq(7).all() and d.raw_n0.eq(11).all()
    close(
        d[["raw_delta", "raw_p", "raw_q", "adj_delta", "adj_p", "adj_q"]],
        gold[["diff", "p_raw", "p_bh", "adj_diff", "p_adj_raw", "p_adj_bh"]],
    )
    assert ((d.raw_q < 0.05).sum(), (d.adj_q < 0.05).sum(), d.same_sign.sum()) == (
        26,
        2,
        42,
    )
    assert set(d.index[d.adj_q < 0.05]) == {
        "tracheobronchial smooth muscle cell",
        "endothelial cell of lymphatic vessel",
    }
    close(stats.spearmanr(d.raw_delta, d.adj_delta).statistic, 0.953, 0.0005)
    checkpoint = table("6F_checkpoints", "pair")
    source = read("lung_checkpoint_contributions").query("reference=='LUAD lung'")
    assert checkpoint.gene.tolist() == ["HLA-E", "PVR", "NECTIN2"]
    for label, name, total in [
        ("NK", "natural killer cell", 6.9),
        ("CD8", "CD8-positive, alpha-beta T cell", 9.4),
    ]:
        assert d.at[name, "raw_q"] < 0.05 < d.at[name, "adj_q"]
        source_z = (
            source[source.cell_type == name]
            .set_index("pair")
            .loc[checkpoint.index, "contribution_Z"]
        )
        close(checkpoint[label + "_Z"], source_z)
        pct = checkpoint[label + "_net_pct"]
        close(pct, 100 * source_z / gold.at[name, "diff"])
        close(pct.sum(), total, 0.05)
    patients = table("6E_patients")
    close(checkpoint[["T_detected", "AN_detected"]], [[13, 11], [0, 0], [0, 0]])
    for r in checkpoint.itertuples():
        for arm in ["T", "AN"]:
            ranks = patients[r.gene + "_" + arm]
            assert (ranks > 0).sum() == getattr(r, arm + "_detected")
            close(ranks.mean(), getattr(r, arm + "_mean_rank"))


def test_paired_explant_units_and_noncentral_intervals():
    gold = read("DataS8_surgical_explant_tme", "cell_type")
    types = table("6E_paired47")
    s = types[types.score == "S"].set_index("cell_type").loc[gold.index]
    close(
        s[["mean_diff", "dz", "n_positive", "p", "q"]],
        gold[["mean_diff_S", "cohen_dz", "n_pos_of_14", "p_raw", "p_bh"]],
    )
    patients = table("6E_patients", "patient")
    assert patients.index.nunique() == len(patients) == 14
    for r in table("6E_effects").itertuples():
        family = types[types.score == r.score]
        assert len(family) == 47 and r.n_pairs == 331
        bh(family)
        assert (family.q < 0.05).sum() == r.BH_hits == {"S": 0, "Z": 3}[r.score]
        diff = patients[r.score + "_ME_T"] - patients[r.score + "_ME_AN"]
        close(r.dz, diff.mean() / diff.std())
        assert (diff > 0).sum() == r.n_positive == {"S": 9, "Z": 7}[r.score]
        assert r.dz_lo < 0 < r.dz_hi
        t = stats.ttest_1samp(diff, 0)
        close(r.p, t.pvalue)
        close(
            stats.nct.cdf(t.statistic, 13, np.sqrt(14) * np.array([r.dz_lo, r.dz_hi])),
            [0.975, 0.025],
        )


def test_docking_types_and_sender_level_lineage_intervals():
    gold = (
        read("DataS9_primary_human_tcell_ev")
        .query("mode=='dock'")
        .set_index("cell_type")
    )
    d = table("7A_types", "cell_type").loc[gold.index]
    assert len(d) == 656 and d.n_pairs.eq(750).all() and (d.q < 0.05).sum() == 512
    assert d.lineage.equals(gold.lineage)
    close(
        d[["mean1", "mean0", "p", "q"]],
        gold[["TcellEV7_Z", "SolidTumEV52_Z", "p_Z7_vs_tum52", "bh_Z7_vs_tum52"]],
    )
    scores = table("7A_sender_scores", "sender")
    assert len(scores) == scores.index.nunique() == 71
    hu = scores[scores.group.isin(["activated", "resting"]) & scores.qc_pass]
    solid = scores[scores.group == "solid"]
    assert (len(hu), len(solid)) == (7, 52)
    close(hu[gold.index].mean(), gold.TcellEV7_Z)
    close(solid[gold.index].mean(), gold.SolidTumEV52_Z)
    for group, key in [("activated", "AT_Z_markerpos3"), ("resting", "NT_Z_4")]:
        close(hu[hu.group == group][gold.index].mean(), gold[key])
    d = table("7A_lineages", "lineage")
    assert len(d) == 8 and (d.q < 0.05).all() and d.n_types.sum() == 656
    bh(d)
    for key, row in d.iterrows():
        labels = gold.index[gold.lineage == key]
        assert len(labels) == row.n_types
        check_welch(row, hu[labels].mean(axis=1), solid[labels].mean(axis=1))
    close(d.delta.round(2), [-0.63, -1.90, -1.61, -3.44, 2.12, 4.79, 3.14, -1.48])


def test_sender_matrix_and_three_cdc_comparisons():
    scores = table("7A_sender_scores", "sender")
    types = table("7A_types", "cell_type")
    d = table("7B_sender_scores")
    expected = {"Hu7": 7, "solid52": 52, "in_range31": 31, "control11": 11}
    assert len(d) == 505 and not d.duplicated(["sender", "arm", "recipient"]).any()
    assert set(d.recipient) == {
        CDC,
        "plasmacytoid dendritic cell",
        "B cell",
        "macrophage",
        STROMA,
    }
    stroma = types.index[types.lineage == STROMA]
    assert len(stroma) == 65
    scores[STROMA] = scores[stroma].mean(axis=1)
    arms = {}
    for arm, rows in d.groupby("arm"):
        assert rows.recipient.nunique() == 5 and rows.sender.nunique() == expected[arm]
        assert rows.groupby("recipient").size().eq(expected[arm]).all()
        arms[arm] = rows.sender.unique()
        for key, g in rows.groupby("recipient"):
            close(g.Z, scores.loc[g.sender, key])
            close(g.depth, scores.loc[g.sender, "depth"])
    assert set(arms["in_range31"]) == set(
        scores.index[(scores.group == "solid") & scores.depth.between(280, 1150)]
    )
    assert set(arms["Hu7"]) == set(table("7D_runs").query("qc_pass").run_id)
    assert set(arms["control11"]) == set(scores.index[scores.group == "control"])
    assert set(arms["solid52"]) == set(scores.index[scores.group == "solid"])
    for row in table("7C_contrasts").itertuples():
        check_welch(
            row, scores.loc[arms["Hu7"], CDC], scores.loc[arms[row.comparator], CDC]
        )
    sets = table("6A_types", "cell_type")
    axis = scores[sets.index[sets.DC]].mean(axis=1) - scores[sets.index[sets.Mac]].mean(
        axis=1
    )
    row = table("7B_DC_minus_Mac").iloc[0]
    check_welch(row, axis.loc[arms["Hu7"]], axis.loc[arms["solid52"]])
    close([row.delta, row.lo, row.hi], [3.64, 1.39, 5.89], 0.005)


def test_cd4_shares_keep_the_two_denominators_separate():
    parts = table("7CE_pairs")
    base = native().loc["full_642_excluded"]
    for label, delta, percent in [
        ("cross_study", base.hu_seven_minus_solid52_Z, 84.1),
        ("activation", base.hu_delta_Z, 75.6),
    ]:
        family = parts[parts.contrast == label]
        assert len(family) == 750
        close(
            family.c_p,
            np.sqrt(749) * family.sender_contrast * family.recipient_contrast,
        )
        close(family.c_p.sum(), delta)
        close(family.net_pct, 100 * family.c_p / delta)
        cd4 = family[family.CD4].set_index("recipient_side")
        assert len(cd4) == 13 and cd4.ev_side.eq("CD4").all()
        assert cd4.index.str.startswith("HLA-").sum() == 12 and "IL16" in cd4.index
        assert (cd4[["Hu7", "solid52", "act3", "rest4"]] == [4, 1, 3, 1]).all().all()
        close(cd4.net_pct.sum(), percent, 0.05)
        if label == "activation":
            close(cd4.c_p.sum(), base.hu_additive_cd4_delta_Z)
            assert not np.isclose(delta - cd4.c_p.sum(), base.hu_omit_cd4_delta_Z)
        else:
            close(cd4.c_p.sum(), 5.67, 0.005)
            close(cd4.loc[["HLA-DQB1", "HLA-DPB1"], "net_pct"], [7.83, 7.80], 0.005)


def test_hu_depth_and_passing_run_ranks():
    runs = table("7D_runs", "label")
    assert runs.index.tolist() == ["A1", "A2", "A3", "A4", "R1", "R2", "R3", "R4"]
    assert runs.index[~runs.qc_pass].tolist() == ["A1"]
    assert runs.index[runs.CD4_rank > 0].tolist() == ["A2", "A3", "A4", "R1"]
    close(runs.detected_genes, [249, 833, 898, 1154, 727, 286, 285, 590])
    close(runs.dock_Z, [1.42, 11.79, 11.38, 8.98, 10.55, 1.52, 1.47, 0.50], 0.005)
    scores = table("7A_sender_scores", "sender")
    close(runs.dock_Z, scores.loc[runs.run_id, CDC])
    fit = stats.linregress(runs.detected_genes, runs.dock_Z)
    close([fit.slope * 100, fit.rvalue**2], [1.2406767114621742, 0.6538049099178788])
    cargo = table("7E_cargo")
    matrix = cargo.pivot(index="gene", columns="label", values="rank")
    assert matrix.shape == (6, 7) and matrix.columns.tolist() == runs.index[1:].tolist()
    assert set(matrix.index) == {"CD4", "ITGB2", "ITGAL", "GZMB", "CD3E", "PDCD6IP"}
    assert matrix.notna().all().all() and set(cargo.loc[cargo.masked, "gene"]) == {
        "ITGB2"
    }
    close(matrix.loc["CD4"], runs.CD4_rank.iloc[1:])
    old = read("pxd075986_tcell_ev_cargo_ranks", "gene").loc[matrix.index.drop("CD4")]
    close(
        matrix.loc[old.index, ["A2", "A3", "A4"]].mean(axis=1),
        old.AT_markerpos3_mean_rank,
    )
    close(
        matrix.loc[old.index, ["R1", "R2", "R3", "R4"]].mean(axis=1), old.NT_4_mean_rank
    )


def test_all_activation_intervals_and_bh_families():
    runs = table("7D_runs", "label")
    d = table("7F_sensitivity", "model")
    families = table("7F_families")
    assert d.n_pairs.tolist() == [750, 757, 951, 749, 737, 750, 750, 750, 750, 750]
    assert d.index[(d.lo > 0) | (d.hi < 0)].tolist() == [
        "standard",
        "omit_ITGAL_ICAM1",
        "omit_CD4",
    ]
    assert len(families) == 6560 and set(families.model) == set(d.index)
    gold = (
        read("DataS9_primary_human_tcell_ev")
        .query("mode=='dock'")
        .set_index("cell_type")
    )
    for key, row in d.iterrows():
        family = families[families.model == key].set_index("cell_type").loc[gold.index]
        assert (
            len(family) == row.n_types == 656
            and (family.q < 0.05).sum() == row.BH_hits == 0
        )
        bh(family)
        close(family.loc[CDC, ["delta", "p", "q"]], row[["delta", "p", "q"]])
        if key == "standard":
            close(family.delta, gold.AT_Z_markerpos3 - gold.NT_Z_4)
            close(family[["p", "q"]], gold[["p_AT_vs_NT_7", "bh_AT_vs_NT_7"]])
        if key == "all8":
            close(family.p, gold.p_AT_vs_NT_8)
        s = runs if key == "all8" else runs[runs.qc_pass]
        act = s.group == "activated"
        if key.startswith("adjust_"):
            cov = {"adjust_depth": "detected_genes", "adjust_QC9": "qc9_rank"}.get(
                key, key.removeprefix("adjust_")
            )
            check_adjusted(row, s.dock_Z, act, s[cov])
        else:
            value = s["dock_Z" if key in ("standard", "all8") else key + "_Z"]
            check_welch(row, value[act], value[~act])
            close(row.sd0, value[~act].std())
    ref = native()
    for key, policy in [
        ("standard", "full_642_excluded"),
        ("donor_aware", "donor_aware"),
        ("restore_ITGB2", "restore_ITGB2"),
    ]:
        close(
            d.loc[key, ["n_pairs", "delta", "p", "q"]],
            ref.loc[
                policy,
                ["hu_dock_pairs", "hu_delta_Z", "hu_activation_p", "hu_activation_q"],
            ],
        )
    old = read("tcell_dc_docking_sensitivity", "model")
    for key, archived in [
        ("omit_CD4", "omit CD4 docking slots"),
        ("omit_ITGAL_ICAM1", "omit ITGAL to ICAM1"),
        ("adjust_depth", "adjust for detected genes"),
        ("all8", "all eight runs"),
    ]:
        close(d.loc[key, ["delta", "p"]], old.loc[archived, ["delta_Z", "p_raw"]])


def test_original_104_results_are_byte_identical():
    manifest = json.loads(
        Path(__file__).with_name("baseline_results_sha256.json").read_text()
    )
    assert len(manifest) == 104
    for name, digest in manifest.items():
        relative = Path(name).relative_to("code-deposit/results")
        assert (
            hashlib.sha256((ROOT / "results" / relative).read_bytes()).hexdigest()
            == digest
        ), name


def test_checkpoint_shares_use_four_matching_unadjusted_contrasts():
    keys = ["reference", "cell_type", "pair"]
    terms = read("lung_checkpoint_contributions").set_index(keys)
    shares = table("6E_checkpoints").set_index(keys).sort_index()
    assert len(shares) == len(terms) == 12 and shares.index.is_unique
    close(shares.loc[terms.index, "contribution_Z"], terms.contribution_Z)
    detection = table("6F_checkpoints", "pair")
    for atlas, filename in [
        ("LUAD lung", "DataS7b_luad_tme_engagement"),
        ("healthy lung", "healthy_lung_nsclc"),
    ]:
        gold = read(filename, "cell_type")
        for target in ["natural killer cell", "CD8-positive, alpha-beta T cell"]:
            subset = shares.xs((atlas, target)).loc[detection.index]
            denom = gold.at[target, "diff"]
            close(subset.delta_Z, denom)
            close(subset.net_pct, 100 * subset.contribution_Z / denom)
            assert subset.gene.equals(detection.gene)
            close(
                subset[["T_detected", "AN_detected"]],
                detection[["T_detected", "AN_detected"]],
            )


def test_nine_marker_ranks_and_means():
    d = table("7B_cargo9", "gene")
    assert d.index.tolist() == "CD4 GZMB CD2 ITGAL ICAM1 B2M ITGB2 CD3E PDCD6IP".split()
    runs = table("7D_runs", "label").query("qc_pass")
    labels = runs.index
    assert d.columns[:7].tolist() == labels.tolist()
    assert d[labels].ge(0).all().all() and d[labels].le(1).all().all()
    close(d.loc["CD4", labels], runs.CD4_rank)
    old = table("7E_cargo").pivot(index="gene", columns="label", values="rank")
    close(d.loc[old.index, labels], old)
    atlas = read("pxd075986_tcell_ev_cargo_ranks", "gene").loc[d.index.drop("CD4")]
    for group, column, archived in [
        ("activated", "act_mean", "AT_markerpos3_mean_rank"),
        ("resting", "rest_mean", "NT_4_mean_rank"),
    ]:
        close(d[column], d.loc[:, labels[runs.group == group]].mean(axis=1))
        close(d.loc[atlas.index, column], atlas[archived])
    mask = read("tiered_bovine_partition").gene_symbol
    assert d.masked.tolist() == d.index.isin(mask).tolist()
    assert set(d.index[d.masked]) == {"B2M", "ITGB2"}


TITLES = {
    FIVE: [
        "Bladder Ligand Ranks",
        "Two-Species Assignments",
        "Bovine Mask Policies",
        "Rodrigues Breast EVs",
        "Hoshino Cell-Line EVs",
        "Brain-Tropism Gene Hits",
    ],
    STEMS[0]: [
        "Pan-Cancer EV Targets",
        "Solid-Tumor Lines by Origin",
        "NSCLC EVs to Lung TME Targets",
        "Paired Surgical Lung Explants",
        "Candidate Checkpoint Pairs",
    ],
    STEMS[1]: [
        "T-Cell EV Receptor Docking Across Recipients",
        "T-Cell EV Cargo Ranks",
        "Docking vs. Detection Depth",
        "CD4 Pair Share of cDC Docking",
        "Activation Sensitivity (cDC Docking)",
    ],
}


PANEL_BOUNDS = {
    FIVE: [
        (0, 0, 177, 215),
        (177, 0, 354, 215),
        (354, 0, 534, 215),
        (0, 215, 179, 431),
        (179, 215, 356, 431),
        (356, 215, 534, 431),
    ],
    STEMS[0]: [
        (4, 4, 260, 182),
        (276, 4, 530, 182),
        (4, 192, 530, 358),
        (4, 368, 292, 534),
        (306, 368, 530, 534),
    ],
    STEMS[1]: [
        (4, 4, 530, 186),
        (4, 196, 262, 364),
        (278, 196, 530, 364),
        (4, 374, 254, 534),
        (268, 374, 530, 534),
    ],
}


def spans_on(page):
    # The normal extraction clip silently discards text beyond the media box.
    return [
        s
        for b in page.get_text("dict", clip=fitz.INFINITE_RECT())["blocks"]
        for line in b["lines"]
        for s in line["spans"]
    ]


@pytest.mark.parametrize("stem", TITLES)
def test_print_geometry_fonts_and_300dpi_mirrors(stem):
    check_print_geometry_and_mirrors(stem, FIG, ROOT.parent / "figures/wave1")


def check_print_geometry_and_mirrors(stem, directory, mirror):
    pdf = directory / (stem + ".pdf")
    png = pdf.with_suffix(".png")
    for path in (pdf, png):
        assert path.read_bytes() == (mirror / path.name).read_bytes()
    with fitz.open(pdf) as doc:
        assert len(doc) == 1
        page = doc[0]
        assert page.rect.width == 534
        if stem == FIVE:
            assert 0 < page.rect.height <= 435
        else:
            assert page.rect.height == 536
        assert not page.get_images(full=True) and not page.get_image_info()
        spans = spans_on(page)
        letters = "ABCDEF" if stem == FIVE else "ABCDE"
        assert [s["text"].strip() for s in spans if s["size"] == 11] == [
            k + "." for k in letters
        ]
        assert [s["text"].strip() for s in spans if 9.4 <= s["size"] < 11] == TITLES[
            stem
        ]
        text = " ".join(page.get_text().split())
        assert not re.search(
            r"0/\d+ BH|ranges do not overlap|Permutation floor|Min\. BH|\[−?\d+\.\d+,|\*",
            text,
            re.I,
        )
        assert all(token not in text for token in ("core17", "core10", "QC9"))
        assert all(
            s["font"].startswith("Lato-") and "\ufffd" not in s["text"] for s in spans
        )
        minimum = min(s["size"] for s in spans)
        # The manuscript's 6.12-inch height limit binds for Figures 6 and 7.
        print_scale = min(6.175 * 72 / page.rect.width, 6.12 * 72 / page.rect.height)
        assert minimum >= 8.3 and minimum * print_scale >= 6.9
        boxes = [fitz.Rect(s["bbox"]) for s in spans]
        assert all(page.rect.contains(box) for box in boxes)
        for i, j in combinations(range(len(boxes)), 2):
            assert not boxes[i].intersects(boxes[j]), (
                spans[i]["text"],
                spans[j]["text"],
                boxes[i],
                boxes[j],
            )
        # Text footprint is an upper bound on label density. Separate
        # mark-level tests below check what actually occupies the plot areas.
        for panel in map(fitz.Rect, PANEL_BOUNDS[stem]):
            text_area = sum((panel & box).get_area() for box in boxes)
            assert text_area <= 0.35 * panel.get_area()
        with Image.open(png) as im:
            close(im.info["dpi"], [300, 300], 0.01)
            assert im.size == tuple(
                int(np.ceil(v * 300 / 72)) for v in (page.rect.width, page.rect.height)
            )
            im.verify()


def marks(drawings, area):
    """Filled paths wholly inside a panel's plotting window."""
    bounds = fitz.Rect(area)
    return [p for p in drawings if p.get("fill") and bounds.contains(p["rect"])]


NAVY, ORANGE, TEAL, PURPLE = 0x1D4E89, 0xC85A17, 0x0F766E, 0x6B46C1


def color(rgb):
    r, g, b = (round(v * 255) for v in rgb)
    return r << 16 | g << 8 | b


def centers(paths):
    return np.array([(p["rect"].x0 + p["rect"].x1) / 2 for p in paths])


def check_numbers(page, area, strings, colors):
    region = fitz.Rect(area)
    anchors = [s for s in spans_on(page) if region.contains(fitz.Rect(s["bbox"]))]
    assert [s["text"].strip() for s in anchors] == strings
    assert [s["color"] for s in anchors] == colors


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def test_confounder_geometry_and_policies():
    with fitz.open(FIG / (FIVE + ".pdf")) as doc:
        page = doc[0]
        paths = page.get_drawings()
        text = page.get_text()
        assert "33/37 EV-higher · 4.0× bovine rows" in text
        assert "r = +0.99" in text and "r = +0.47" in text
        assert len(marks(paths, (29, 48, 166, 165))) == 149
        assert len(marks(paths, (211, 255, 345, 402))) == 108
        d = read("jev_v7_fig5_bovine_evidence_and_policies")
        bars = marks(paths, (416, 32, 515, 206))
        assert len(bars) == 12
        values = np.r_[
            d.bladder_BH_hits / 656,
            d.bladder_heck_scaled_rho,
            d.hoshino_core10_adj_delta_Z / 3.5,
        ]
        close([p["rect"].width for p in bars], values * 98, 0.0002)
        hues = [NAVY] * 4 + [TEAL] * 4 + [0x334155] * 4
        assert [color(p["fill"]) for p in bars] == hues
        check_numbers(
            page,
            (477, 32, 534, 206),
            [f"{v:.1%}" for v in values[:4]]
            + [signed(v) for v in values[4:8]]
            + [signed(v) for v in d.hoshino_core10_adj_delta_Z],
            hues,
        )
        hits = marks(paths, (388, 255, 526, 402))
        close([p["rect"].height for p in hits], np.array([81, 8]) * 145 / 94, 0.0002)
        assert [
            s["text"].strip() for s in spans_on(page) if 9.25 < s["size"] < 9.4
        ] == ["81", "8", "0", "0"]


def test_named_healthy_and_explant_bars():
    healthy = read("DataS7_hoshino_tumor_vs_nontumor", "cell_type")
    keys = [
        "central nervous system macrophage",
        "Kupffer cell",
        "microglial cell",
        "fibroblast",
        "macrophage",
        "neutrophil",
        "monocyte",
        "endothelial cell",
        "endothelial cell of lymphatic vessel",
    ]
    a = healthy.loc[keys].adj_diff_56vs11
    s = read("DataS8_surgical_explant_tme", "cell_type").sort_values(
        "cohen_dz", ascending=False
    )
    lung = pd.concat(
        [
            s.head(5),
            s.loc[["natural killer cell", "CD8-positive, alpha-beta T cell"]],
            s.tail(5),
        ]
    )
    with fitz.open(FIG / (STEMS[0] + ".pdf")) as doc:
        page = doc[0]
        paths = page.get_drawings()
        for values, zero, unit, area, column, labels in [
            (
                a,
                99 + 2.5 * 133 / 5.9,
                133 / 5.9,
                (98, 20, 233, 156),
                (233, 20, 262, 156),
                [signed(v) for v in a],
            ),
            (
                lung.cohen_dz,
                188.5,
                141 / 1.4,
                (117, 385, 260, 513),
                (262, 385, 293, 513),
                [f"{n}/14" for n in lung.n_pos_of_14],
            ),
        ]:
            bars = marks(paths, area)
            assert len(bars) == len(values)
            ends = np.array([[b["rect"].x0, b["rect"].x1] for b in bars])
            close(
                ends,
                zero
                + unit
                * np.sort(np.column_stack([values, np.zeros(len(values))]), axis=1),
                0.0002,
            )
            hues = [NAVY if v > 0 else ORANGE for v in values]
            assert [color(b["fill"]) for b in bars] == hues
            check_numbers(page, column, labels, hues)
        for label in [
            "CNS macrophage",
            "Kupffer cell",
            "Microglia",
            "Elicited macrophage",
            "Alveolar macrophage",
            "Pericyte",
            "Pulm. artery endothelium",
        ]:
            assert label in page.get_text()


def test_sender_rows_preserve_all_raw_observations():
    d = table("6B_senders")
    small = d.origin.value_counts().loc[lambda n: n <= 2].index
    assert len(small) == 5
    rows = d.origin.replace(dict.fromkeys(small, "other solid"))
    with fitz.open(FIG / (STEMS[0] + ".pdf")) as doc:
        page = doc[0]
        paths = page.get_drawings()
        dots = marks(paths, (337, 20, 529, 157))
        assert len(dots) == 67
        order = [
            "pancreas",
            "melanoma",
            "stomach",
            "lung",
            "pleura",
            "breast",
            "colon",
            "bone",
            "prostate",
            "other solid",
            "blood",
            "controls",
        ]
        ys = []
        for name in order:
            (label,) = page.search_for(f"{name.capitalize()} ({(rows == name).sum()})")
            ys.append((label.y0 + label.y1) / 2)
        assert np.all(np.diff(ys) > 0)
        for i, name in enumerate(order):
            v = d.loc[rows == name, ME]
            group = [
                p
                for p in dots
                if np.argmin(abs(np.asarray(ys) - (p["rect"].y0 + p["rect"].y1) / 2))
                == i
            ]
            assert len(group) == len(v)
            close(sorted(centers(group)), sorted(338 + (v + 5) * 187 / 12), 0.0002)
            hue = {"blood": 0x64748B, "controls": ORANGE}.get(name, NAVY)
            assert all(color(p["fill"]) == hue for p in group)
            assert all(
                p["items"][0][0] == ("re" if name == "blood" else "c") for p in group
            )
        (ref,) = [
            p
            for p in paths
            if p["type"] == "s"
            and p["rect"].height > 130
            and color(p["color"]) == ORANGE
        ]
        close(
            ref["rect"].x0,
            338 + (d.loc[rows == "controls", ME].mean() + 5) * 187 / 12,
            0.0002,
        )
        assert ref["dashes"] != "[] 0"


@pytest.mark.parametrize("dock", [False, True])
def test_bipartite_links_means_and_signed_differences(dock):
    check_bipartite(FIG / (STEMS[int(dock)] + ".pdf"), "binary")


@pytest.mark.parametrize("width_mode", ["binary", "scaled"])
def test_bipartite_width_modes(tmp_path, width_mode):
    # Exercise the real CLI and both output paths without overwriting the plates.
    deposit = tmp_path / "code-deposit"
    script = deposit / "scripts/10_build_jev_figs6to7.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts" / script.name, script)
    (deposit / "results").symlink_to(ROOT / "results", target_is_directory=True)
    args = [] if width_mode == "binary" else ["--width-mode", width_mode]
    subprocess.run([sys.executable, str(script), *args], check=True)
    directory = deposit / "figures/wave1"
    for stem in STEMS:
        check_print_geometry_and_mirrors(stem, directory, tmp_path / "figures/wave1")
        check_bipartite(directory / (stem + ".pdf"), width_mode)


def check_bipartite(pdf, width_mode):
    dock = pdf.stem == STEMS[1]
    if dock:
        d = (
            read("DataS9_primary_human_tcell_ev")
            .query("mode == 'dock'")
            .set_index("cell_type")
        )
        d = d.loc[
            [
                CDC,
                "dendritic cell",
                "B cell",
                "plasmacytoid dendritic cell",
                "macrophage",
                "natural killer cell",
                "CD8-positive, alpha-beta T cell",
                "classical monocyte",
                "endothelial cell of lymphatic vessel",
                "fibroblast",
            ]
        ]
        one, zero = d.TcellEV7_Z, d.SolidTumEV52_Z
        x0, unit, top, bottom = 282, 213 / 14, 20, 167
    else:
        d = read("DataS7b_luad_tme_engagement").sort_values("diff", ascending=False)
        d = pd.concat([d.head(6), d.tail(6)])
        one, zero = d.luad7_mean, d.nontum11_mean
        x0, unit, top, bottom = 298, 196 / 8.3, 208, 338
    with fitz.open(pdf) as doc:
        page = doc[0]
        paths = page.get_drawings()
        links = [
            p
            for p in paths
            if p["type"] == "s"
            and p["items"][0][0] == "c"
            and p["rect"].x0 == 98
            and p["rect"].width > 50
        ]
        assert len(links) == 2 * len(d)
        hues = [TEAL if v > 0 else ORANGE for v in one - zero]
        assert [color(p["color"]) for p in links if p["stroke_opacity"] > 0.5] == hues
        if width_mode == "binary":
            expected = [0.6] * len(d) + [1.15] * len(d)
            assert "Higher mean Z" in page.get_text() and "|ΔZ|" not in page.get_text()
        else:
            mag = np.abs(one - zero)
            limits = [mag.min(), mag.max()]
            expected = np.tile(np.interp(mag, limits, [0.55, 2.6]), 2)
            key_y = 173 if dock else 346
            key = page.get_text(clip=fitz.Rect(4, key_y - 7, 102, key_y + 7))
            assert key.split() == ["|ΔZ|", *(f"{v:.2f}" for v in limits)]
            samples = [p for p in paths if p["rect"].x1 < 102 and p["rect"].y0 == key_y]
            close([p["width"] for p in samples], [0.55, 2.6], 0.0002)
            for sample in samples:
                r = sample["width"] / 2
                stroke = sample["rect"] + (-r, -r, r, r)
                assert not any(stroke.intersects(s["bbox"]) for s in spans_on(page))
        close([p["width"] for p in links], expected, 0.0002)
        assert all(
            len([p for p in links if color(p["color"]) == hue]) == len(d)
            for hue in [TEAL, ORANGE]
        )
        points = marks(paths, (x0 - 1, top, 500, bottom))
        series = {TEAL: one, ORANGE: zero}
        if dock:
            series[NAVY] = d.AT_Z_markerpos3
            check_docking_rows(paths, points)
        assert len(points) == len(series) * len(d)
        for hue, values in series.items():
            group = [p for p in points if color(p["fill"]) == hue]
            close(centers(group), x0 + unit * (values + 3), 0.0002)
        check_numbers(
            page, (501, top, 533, bottom), [signed(v) for v in one - zero], hues
        )
        assert (
            "CD8+ αβ T cell" in page.get_text()
            and "Natural killer cell" in page.get_text()
        )


def check_docking_rows(paths, points):
    ys = np.linspace(26, 161, 10)
    for hue in (0x8FA3B3, NAVY):
        connectors = [
            p
            for p in paths
            if p["type"] == "s"
            and p["rect"].x0 >= 282
            and p["rect"].y1 < 167
            and color(p["color"]) == hue
        ]
        assert len(connectors) == len(ys)
        assert all(p["rect"].height == 0 for p in connectors)
        close([p["rect"].y0 for p in connectors], ys, 0.0002)
    # The triangle's base lies 0.86 radii below its data coordinate.
    for i, y in enumerate(ys):
        diamond, circle, triangle = points[3 * i : 3 * i + 3]
        assert [color(p["fill"]) for p in (diamond, circle, triangle)] == [
            ORANGE,
            TEAL,
            NAVY,
        ]
        assert circle["items"][0][0] == "c" and len(triangle["items"]) == 3
        assert triangle["color"] == (1, 1, 1) and triangle["width"] > 0
        for p in (diamond, circle):
            close((p["rect"].y0 + p["rect"].y1) / 2, y, 0.0002)
        close(triangle["rect"].y1 - 0.86 * 2.7, y, 0.0002)


def test_four_shares_per_pair_and_hatched_explant_pills():
    d = table("6E_checkpoints").set_index(["gene", "cell_type", "reference"])
    with fitz.open(FIG / (STEMS[0] + ".pdf")) as doc:
        page = doc[0]
        bars = marks(page.get_drawings(), (334, 398, 438, 514))
        assert len(bars) == 12
        assert [color(p["fill"]) for p in bars] == [TEAL, 0x89C7BD] * 6
        pct = [
            d.at[(gene, target, reference), "net_pct"]
            for gene in ["HLA-E", "PVR", "NECTIN2"]
            for target in ["natural killer cell", "CD8-positive, alpha-beta T cell"]
            for reference in ["LUAD lung", "healthy lung"]
        ]
        close([p["rect"].width for p in bars], np.array(pct) * 102 / 6, 0.0002)
        text = page.get_text()
        assert "13/14 T · 11/14 N" in text and text.count("0/14 T · 0/14 N") == 2
        paths = page.get_drawings(extended=True)
        clips = [i for i, p in enumerate(paths) if p["type"] == "clip"]
        assert len(clips) == 2
        for i in clips:
            box = paths[i]["scissor"]
            assert any(box.contains(r) for r in page.search_for("0/14 T · 0/14 N"))
            j = i + 1
            while j < len(paths) and paths[j]["level"] > paths[i]["level"]:
                hatch = paths[j]
                assert (
                    color(hatch["color"]) == 0xB83232 and hatch["stroke_opacity"] < 0.3
                )
                _, a, b = hatch["items"][0]
                assert a.x < b.x and a.y > b.y
                j += 1
            assert j - i > 10


def test_cargo_run_positions_and_detection_scatter():
    with fitz.open(FIG / (STEMS[1] + ".pdf")) as doc:
        page = doc[0]
        paths = page.get_drawings()
        cargo = table("7B_cargo9", "gene")
        observed = marks(paths, (45, 210, 260, 344))
        bars = [p for p in observed if p["items"][0][0] == "re"]
        runs = [p for p in observed if p["items"][0][0] != "re"]
        assert len(bars) == 18 and len(runs) == 63
        close(
            [p["rect"].width for p in bars],
            207 * cargo[["act_mean", "rest_mean"]].values.ravel(),
            0.0002,
        )
        coords = cargo.iloc[:, :7].to_numpy().ravel()
        close(centers(runs), 49 + 207 * coords, 0.0002)
        assert [p["fill"] == (1, 1, 1) for p in runs] == (coords == 0).tolist()
        assert [p["items"][0][0] for p in runs] == (["l"] * 3 + ["c"] * 4) * 9
        assert "ITGB2†" in page.get_text() and "B2M†" in page.get_text()
        d = table("7D_runs")
        obs = marks(paths, (305, 214, 527, 338))
        (gap,) = [p for p in obs if p["items"][0][0] == "re"]
        close(
            [gap["rect"].x0, gap["rect"].x1],
            305 + (np.array([727, 833]) - 200) * 221 / 1000,
            0.0002,
        )
        rings = [p for p in obs if 10 < p["rect"].width < 11]
        assert len(rings) == 4 and all(color(p["color"]) == PURPLE for p in rings)
        close(
            centers(rings),
            305 + (d.loc[d.CD4_rank > 0, "detected_genes"] - 200) * 221 / 1000,
            0.0002,
        )
        points = [p for p in obs if p["rect"].width < 8]
        assert len(points) == 8 and points[0]["fill"] == (1, 1, 1)
        close(centers(points), 305 + (d.detected_genes - 200) * 221 / 1000, 0.0002)
        # For triangles, the vertical center of the plotted datum is the
        # midpoint of the base shifted up by 0.86 radii.
        ys = [
            p["rect"].y1 - 0.86 * 2.95 if i < 4 else (p["rect"].y0 + p["rect"].y1) / 2
            for i, p in enumerate(points)
        ]
        close(ys, 337 - (d.dock_Z + 1) * 122 / 15, 0.0002)
        assert "R2/R3" in page.get_text() and "A1 · QC excluded" in page.get_text()


def test_cd4_bars_and_seven_graphical_intervals():
    with fitz.open(FIG / (STEMS[1] + ".pdf")) as doc:
        page = doc[0]
        paths = page.get_drawings()
        parts = table("7CE_pairs")
        cd4 = parts[parts.CD4 & parts.contrast.eq("cross_study")]
        top = cd4.nlargest(6, "net_pct")
        bars = marks(paths, (58, 392, 225, 478))
        assert len(bars) == 6 and all(color(b["fill"]) == PURPLE for b in bars)
        close([p["rect"].width for p in bars], top.net_pct * 163 / 8, 0.0002)
        check_numbers(
            page, (215, 392, 255, 478), [f"{v:.2f}%" for v in top.net_pct], [PURPLE] * 6
        )
        summary = marks(paths, (4, 506, 254, 520))
        pct = cd4.net_pct.sum()
        close(
            [p["rect"].width for p in summary],
            2.48 * np.array([pct, 100 - pct]),
            0.0002,
        )
        assert (
            "13 CD4 pairs · 84%" in page.get_text()
            and "76% in activation" in page.get_text()
        )
        d = table("7F_sensitivity", "model").loc[
            [
                "standard",
                "restore_ITGB2",
                "donor_aware",
                "omit_ITGAL_ICAM1",
                "omit_CD4",
                "adjust_depth",
                "all8",
            ]
        ]
        dots = marks(paths, (355, 402, 501, 512))
        assert len(dots) == 7
        assert [p["fill"] != (1, 1, 1) for p in dots] == (
            (d.lo > 0) | (d.hi < 0)
        ).tolist()
        close(centers(dots), 356 + (d.delta + 12) * 143 / 32, 0.0002)
        whiskers = [
            p["rect"]
            for p in paths
            if p["type"] == "s"
            and p["rect"].x0 >= 355
            and 402 < p["rect"].y0 < 512
            and p["rect"].width > 10
            and p["rect"].height == 0
        ]
        close(
            [[r.x0, r.x1] for r in whiskers],
            356 + (d[["lo", "hi"]] + 12) * 143 / 32,
            0.0002,
        )
        check_numbers(
            page, (502, 402, 533, 512), [signed(v) for v in d.delta], [NAVY] * 7
        )
