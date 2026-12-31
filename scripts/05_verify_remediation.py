#!/usr/bin/env python3
"""Check the December audit endpoints and BH families in a full release build."""
import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evtropism as et
from src.paths import ProjectPaths
from src.report_utils import bh_preserve_family, checked_ols_group_contrast


def verify(res):
    def read(stem):
        return pd.read_csv(res / (stem + ".csv"), keep_default_na=False)

    def close(actual, expected, tolerance):
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)

    def check_bh(rows, raw, adjusted):
        close(bh_preserve_family(pd.to_numeric(rows[raw], errors="coerce")),
              pd.to_numeric(rows[adjusted], errors="coerce"), 1e-12)

    pc = read("TableS14_variance_decomposition").iloc[0]
    close(pc[["pc1_var_pct", "rank_variance_marker_pct", "rank_variance_depth_pct",
              "pc1_nonmarker_var_pct"]].astype(float), [41.99449, 35.27648, 41.06493, 41.49981], .00001)
    close(pc[["unique_depth_pct", "unique_marker_pct", "shared_depth_marker_pct", "residual_pct"]].astype(float),
          [13.79452, 8.00607, 27.27041, 50.92900], .00001)
    table = read("TableS14_core_vesicle_pc1")
    close([table.pc1_score.corr(table.detected_proteins), table.pc1_score.corr(table.core_ev_marker_mean_rank)],
          [pc.r_pc1_depth, pc.r_pc1_core], 1e-12)
    assert (pc.random_panel_hits, pc.random_panels, pc.n_core_markers) == (2230, 5000, 16)
    org = read("rodrigues_organotropism_checks").query("outcome == 'Gene_rank_differential_abundance'")
    assert org.bh5_discoveries.tolist() == [81, 8, 0, 0]
    close(org.loc[org.n_units.eq(6), "min_bh_q"], [.232586, .553722], 1e-6)
    close(org.loc[org.n_units.eq(6), "exact_label_p_floor"].astype(float), 1/15, 1e-15)

    tme = read("DataS7b_luad_tme_engagement").set_index("cell_type")
    exp = read("DataS8_surgical_explant_tme").set_index("cell_type")
    healthy = read("healthy_lung_nsclc").set_index("cell_type")
    for t, p, q in [(tme, "p_raw", "p_bh"), (tme, "p_adj_raw", "p_adj_bh"),
                     (exp, "p_raw", "p_bh"), (healthy, "p_raw", "p_bh")]:
        check_bh(t, p, q)
    names = ["natural killer cell", "CD8-positive, alpha-beta T cell"]
    assert len(tme) == len(exp) == 47 and len(healthy) == 191
    sig = tme.p_bh < .05
    assert (sig.sum(), (sig & (tme["diff"] > 0)).sum(), (tme.p_adj_bh < .05).sum()) == (26, 13, 2)
    assert np.array_equal(tme.same_sign_after_adjustment, np.sign(tme["diff"]) == np.sign(tme.adj_diff))
    assert tme.same_sign_after_adjustment.sum() == 42
    close(tme.loc[names, "p_adj_bh"], [.125, .194], .0005)
    close(exp.loc[names, "p_bh"], [.477, .554], .0005)
    close(healthy.loc[names, "diff"], [7.733, 7.224], .0005)
    assert (healthy.loc[names, "p_bh"] < .05).all()
    assert read("lung_checkpoint_contributions").contribution_Z.gt(0).all()
    detection = read("explant_detection").groupby("gene").agg({"detected": "sum", "preparations": "sum"})
    assert detection.loc[["PVR","NECTIN2"]].values.tolist() == [[0,28],[0,28]]
    comp = read("explant_bovine_ligand_ranks").set_index("gene").loc["COMP"]
    close([comp.explant_mean_rank, comp.explant_adj_normal_mean_rank], [.03530824, 0], 1e-8)
    for _, group in read("plasma_flip_mesothelioma_vs_control").groupby(["test", "filter"]):
        assert len(group) == 656
        check_bh(group, "p", "p_bh")
    plasma = read("plasma_test_sensitivity").set_index(["test","filter"])
    assert list(plasma.loc[[(test, mask) for test in ["equal_variance","Welch"]
                            for mask in ["all proteins","minus bovine"]], "BH_hits"]) == [9,0,7,4]

    dock = read("dock_vs_signal_exact").query("restriction == 'None' and mode == 'dock'").set_index("score")
    assert dock.loc[["Z","S"], ["interactions","categories_tested","categories_bh5"]].values.tolist() == [[390,656,0],[390,656,332]]
    close(dock.loc["S","median_T_NK_delta"], -6.27, .005)
    sensitivity = read("dock_vs_signal_without_high").query("score == 'Z'")
    assert list(sensitivity.categories_bh5) == [498, 82, 232, 91]
    assert list(sensitivity.interactions) == [474, 432, 149, 419]
    cohorts = read("three_cohort_T_NK").set_index(["panel", "cohort"])
    for panel, medians in [("full", [-8.41,-5.12,11.04]), ("three_cohort_intersection", [-2.96,5.59,14.83])]:
        close(cohorts.loc[[(panel,c) for c in ["bladder","colorectal","AML"]], "T_NK_median"], medians, .005)
    common = read("common_three_cohort_slots")
    assert len(common) == common.pair.nunique() == 27

    strict = read("bladder_complete_cases_categories")
    check_bh(strict, "p_raw", "p_adjusted")
    assert len(strict) == 656 and (strict.p_adjusted < .05).sum() == 454
    filt = read("bladder_detection_and_psm").set_index("control")
    assert filt.loc["all_36_runs", ["proteins","zero_entries","slots","sender_ligands","BH_hits"]].tolist() == [383,0,16,4,454]
    assert filt.loc["line_compartment_any_replicate", ["proteins","zero_entries","BH_hits"]].tolist() == [820,1400,418]
    assert filt.loc["omit_PSM_bound_ligands","BH_hits"] == 472
    bound = read("provenance/bladder_psm_bound")
    assert len(bound) == 195 and (bound.total_psms < 2*bound.positive_high_runs).all()
    assert bound.set_index("gene").loc["SHROOM3", ["total_psms","positive_high_runs"]].tolist() == [32,22]
    primary = read("bladder_exact_z_categories")
    hit = primary.p_adjusted < .05
    assert (hit.sum(), (hit & (primary.scaled_effect > 0)).sum(), (primary.p_adjusted_BY < .05).sum()) == (478,294,260)
    sign = json.loads((res / "wave1_verified_summary.json").read_text())["bladder_sign_flip"]
    assert (sign["n_sig_exact_bh5"], sign["min_exact_p"]) == (420, 2/64)
    cross = read("cross_cohort_detection_controls").set_index("control")
    close(cross.loc[["full","shared","nonshared","detection_only"],"rho"], [.76931,.82954,-.15873,.75218], .00001)
    assert cross.loc["detection_only", "bladder_BH"] == 497
    draws = read("cross_cohort_depth_draws")
    uniform = draws[draws.sampling == "uniform"]
    close([uniform.bladder_BH.min(),uniform.bladder_BH.median(),uniform.bladder_BH.max()], [306,390.5,435], 0)
    close(draws.groupby("sampling").rho.median().loc[["uniform","rank_weighted"]], [.717,.503], .0005)
    frozen = read("bladder_fixed_slot_calibration")
    assert frozen.slots.eq(375).all()
    close(frozen.groupby("calibration").EV_cell_rho.median().loc[["cohort","Hoshino frozen"]], [-.476,.139], .0005)

    null = read("Table3_mapping_null").set_index(["null","analysis","metric"])
    permutations = pd.read_csv(res / "mapping_null_draws.csv.gz")
    for (mode, analysis, metric), row in null.iterrows():
        v = permutations[(permutations["null"] == mode) & (permutations.analysis == analysis)]
        assert len(v) == v.draw.nunique() == 499
        close(((v[metric] >= row.observed).sum()+1)/500, row.upper_tail, 1e-12)
    for mode, expected in [("within_class",[.016,.020,.016,.008,.002]), ("within_class_receptor_bundles",[.006,.072,.014,.034,.002])]:
        ids = [(mode, "bladder_own_interactions", m) for m in ["n_significant_BH","median_abs_effect","same_direction_all_lines"]]
        ids += [(mode, "common_interactions", m) for m in ["effect_rho","same_sign"]]
        close(null.loc[ids,"upper_tail"], expected, 1e-12)
    by_lig = read("bladder_ligand_shares").set_index("ligand_subunits")
    assert by_lig.Max_Share_Pct.idxmax() == "HLA-E" and by_lig.Max_Single_Slot_Pct.idxmax() == "TGFB1"
    close([by_lig.Max_Share_Pct.max(),by_lig.Max_Single_Slot_Pct.max(),by_lig.loc["HLA-E","Max_Single_Slot_Pct"]], [11.03,4.40,2.29], .005)
    ecm = read("bladder_ECM_ablation").pivot(index="filter",columns="lineage",values="median_delta")
    close(ecm.loc[["all","omit ECM class","membrane"],"Endothelial cells"], [6.23,5.04,3.31], .005)
    close(ecm.loc[["all","omit ECM class"],"Epithelial cells"], [5.96,1.87], .005)
    activation = read("tcell_dc_activation").iloc[0]
    assert activation.ITGB2_in_serum_mask and activation.eligible_complete_LFA1_slots == 0
    assert (activation.label_extreme,activation.label_allocations,activation.seven_run_rank) == (3,35,17)
    ab = read("tcell_dc_docking_sensitivity").set_index("model")
    assert ab.loc["omit CD4 docking slots","removed_slots"] == 13
    close(ab.delta_Z, [7.2094,7.2094,7.2604,2.7900,3.2253,4.8844], .0001)
    close(ab.loc["adjust for detected genes","p_raw"], .555388, 1e-6)
    d9 = read("DataS9_primary_human_tcell_ev")
    for _, family in d9.groupby("mode"):
        check_bh(family,"p_AT_vs_NT_7","bh_AT_vs_NT_7")
    print("PASS: PC1, organotropism, four lung comparisons, serum, docking, matched cohorts, "
          "complete cases, PSM evidence, both nulls, calibration, thinning, attribution and activation.")


def verify_raw(paths):
    """Cross-check surviving results from local raw inputs, independently of figure code."""
    res = paths.results_dir
    q, meta, log = et.load_lourenco_bladder(paths)
    assert log["positive_values_zeroed_non_high"] == 66718
    ref, gm = et.reference(paths)
    lr = et.load_pairs(paths)
    s, _ = et.score_groups(q, ref, lr, "S")
    example = pd.read_csv(res / "figure1B_data.csv").set_index("sample_id")
    actual = s[gm.index[gm.cell_type == example.recipient_category.iloc[0]]].mean(axis=1)
    fig_error = np.max(np.abs(actual - example.score_specificity.loc[actual.index]))
    assert fig_error < 1e-14
    L, R, _ = et.build(q, ref, lr)
    _, sampled, Lz, Rz = et.engagement(L, R, n_perm=2000)
    closed, _ = et.exact_z(Lz, Rz)
    correlation = np.corrcoef(closed.ravel(), sampled.ravel())[0, 1]
    np.testing.assert_allclose(correlation, .999846, rtol=0, atol=.000001)

    h, _ = et.load_hoshino_cell_lines(paths)
    exp, patients = et.load_hoshino_explants(paths, exclude_bovine=False)
    mask = et.bovine_set(paths)
    found = exp.index[exp.gt(0).any(axis=1)]
    assert len(mask) == 642 and len(mask.intersection(found)) == 455
    ligands = pd.read_csv(res / "TableS6_ligand_ranks.csv")
    masked = ligands[ligands.bovine]
    assert (len(ligands), len(masked), int((masked.mean_rank_EV > masked.mean_rank_cell).sum()),
            len(set(masked.gene).intersection(found))) == (149, 37, 33, 32)
    print("Serum-list ligand mean ranks EV and cell:", masked[["mean_rank_EV","mean_rank_cell"]].mean().to_list())
    ann = pd.read_csv(paths.hoshino_sender_annotation()).set_index("deposit_label")
    solid = ann.index[(ann["class"] == "tumor") & ann.confidence.isin(["high", "medium"])
                      & (ann.tissue_of_origin != "blood")].intersection(h.columns)
    ctrl = runpy.run_path(str(Path(__file__).with_name("02_analyze.py")))["NOR11"]
    h = h.drop(index=h.index.intersection(mask))
    core = h.loc[h.index.intersection(et.CORE_EV_MARKERS)].mean()
    y = et.to_categories(et.score_groups(h, ref, lr, "Z")[0], gm)
    def contrast(y):
        macrophages = [c for c in y if "macrophage" in c.lower() or c in ["microglial cell","Kupffer cell"]]
        endothelium = [c for c in y if "endothelial cell" in c.lower()]
        return (y[macrophages].mean(axis=1) - y[endothelium].mean(axis=1)).to_frame("contrast"), len(macrophages), len(endothelium)
    v, nm, ne = contrast(y)
    groups = ann.loc[solid].cell_line
    tumor = v.loc[solid].groupby(groups).mean()
    beta, _, p = checked_ols_group_contrast(tumor,core[solid].groupby(groups).mean(),v.loc[ctrl],core[ctrl])
    assert (len(tumor), nm, ne) == (52,20,33)
    np.testing.assert_allclose(beta, 2.754, rtol=0, atol=.0005)
    allref, gm_all = et.reference(paths, healthy=False)
    lung = gm_all[(gm_all.disease == "lung adenocarcinoma") & (gm_all.tissue == "lung")]
    e = exp.drop(index=exp.index.intersection(mask))
    y = et.to_categories(et.score_groups(e,allref[lung.index],lr,"S")[0],lung)
    v, nm, ne = contrast(y)
    d = (v.loc[patients.patient + "_T"].to_numpy() - v.loc[patients.patient + "_AN"].to_numpy()).ravel()
    dz = d.mean()/d.std(ddof=1)
    assert (nm, ne, (d > 0).sum()) == (3,6,9)
    np.testing.assert_allclose(dz, .533, rtol=0, atol=.0005)
    print("Figure 1B max error and exact/Monte Carlo correlation:", fig_error, correlation)
    print("Macrophage minus endothelial contrasts: cell-line adjusted beta and p,", beta[0], p[0],
          "explant dz and p,", dz, stats.ttest_1samp(d,0).pvalue)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir")
    parser.add_argument("--raw", action="store_true", help="also verify raw cohort and Monte Carlo results")
    args = parser.parse_args()
    paths = ProjectPaths.from_env(results_dir=args.results_dir)
    verify(paths.results_dir)
    if args.raw:
        verify_raw(paths)
