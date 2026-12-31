#!/usr/bin/env python3
"""Run the full statistical analysis suite for EV proteome compatibility, confounders,
frozen-reference portability, degree-balanced ligand baselines, and model reconciliations.

Usage:
  python3 scripts/02_analyze.py --data-dir ./data --results-dir ./results
  python3 scripts/02_analyze.py --data-dir ./data --results-dir ./results --fast
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import controls as ctl  # noqa: E402
from src import audit_controls as audit
from src import paired_controls
from src import evtropism as et  # noqa: E402
from src.paths import ProjectPaths  # noqa: E402
from src.report_utils import bh_preserve_family, checked_ols_group_contrast, tcell_conditions  # noqa: E402


TUM16 = [
    "H1975", "H358", "H2228", "H1650", "H292", "Pc9", "BXPC3pacreatic", "HPAF2pacreatic",
    "AsPc1", "MiaPaca2", "PANC1", "HT29", "SW620", "MDA_parental", "MDA-MB-468", "SKBr-3",
]
NOR11 = [
    "WI38", "LP9", "HEK_WT", "N253_MEP", "N255_MEP", "N274_MEP", "N253_LEP",
    "N253_fibroblast", "N274_fibroblast", "HLIEC", "LEP",
]


def _save_fig1b_data(S_grp: pd.DataFrame, gm_h: pd.DataFrame, meta_b: pd.DataFrame, out_csv: Path) -> None:
    target_ct = "epithelial cell of lower respiratory tract"
    grp_cols = gm_h.index[gm_h["cell_type"] == target_ct]
    s_ct = S_grp[grp_cols].mean(axis=1)
    df = pd.DataFrame({
        "recipient_category": target_ct,
        "sample_id": s_ct.index,
        "cell_line": meta_b.loc[s_ct.index, "line"].values,
        "sample_type": np.where(meta_b.loc[s_ct.index, "compartment"].values == "EV", "EV preparation", "whole-cell"),
        "score_specificity": s_ct.values,
    })
    df.to_csv(out_csv, index=False)


def _compute_bladder_ligand_contributions(
    q: pd.DataFrame, meta: pd.DataFrame, ref: pd.DataFrame, gm: pd.DataFrame, lr: pd.DataFrame, out_csv: Path
) -> None:
    """Exact additive decomposition of Z across the 14 healthy urinary bladder groups (Data S5)."""
    L, R, pairs = et.build(q, ref, lr, "signal")
    Lz, Rz = et.zs(L), et.zs(R)
    qfun = et.z_contributions(Lz, Rz)
    bl_groups = gm.index[gm["tissue"] == "urinary bladder"].tolist()
    bl_idx = [ref.columns.get_loc(g) for g in bl_groups]
    lines = sorted(set(meta["line"]))

    rows = []
    for gid, h_ix in zip(bl_groups, bl_idx):
        ct = gm.loc[gid, "cell_type"]
        line_diffs = []
        for l in lines:
            ev_ix = [q.columns.get_loc(c) for c in meta.index[(meta["line"] == l) & (meta["compartment"] == "EV")]]
            ce_ix = [q.columns.get_loc(c) for c in meta.index[(meta["line"] == l) & (meta["compartment"] == "cell")]]
            c_ev = qfun(ev_ix, [h_ix]).mean(axis=0)[0]
            c_ce = qfun(ce_ix, [h_ix]).mean(axis=0)[0]
            line_diffs.append(c_ev - c_ce)
        mean_contrib = np.mean(line_diffs, axis=0)
        for p_ix, r_pair in pairs.iterrows():
            rows.append({
                "group_id": gid,
                "cell_type": ct,
                "pair": r_pair["pair"],
                "class": r_pair["class"],
                "pathway": r_pair["pathway"],
                "ligand_subunits": r_pair["ev_side"],
                "receptor_subunits": r_pair["recipient_side"],
                "contribution_Z": float(mean_contrib[p_ix]),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--n-perm", type=int, default=499)
    ap.add_argument("--n-thin", type=int, default=20)
    ap.add_argument("--fast", action="store_true", help="Smoke-test mode (49 permutations, 5 thinnings)")
    args = ap.parse_args()
    if args.fast:
        args.n_perm = 49
        args.n_thin = 5

    paths = ProjectPaths.from_env(data_dir=args.data_dir, results_dir=args.results_dir)
    res = paths.results_dir
    res.mkdir(parents=True, exist_ok=True)
    (res / "provenance").mkdir(parents=True, exist_ok=True)

    ref_all, gm_all = et.reference(paths, healthy=False)
    gm_h = gm_all[gm_all["disease"] == "normal"]
    ref_h = ref_all[gm_h.index]
    gm_tme = gm_all[gm_all["disease"] != "normal"]
    ref_tme = ref_all[gm_tme.index]
    lr_all = et.load_pairs(paths, "all")
    lr_memb = et.load_pairs(paths, "membrane")
    lr_memb_rec = et.load_pairs(paths, "membrane_receptor")
    bovine = et.bovine_set(paths)

    # 1. Lourenco bladder & Heck colorectal paired comparisons (Data S1 & Data S2)
    print("[1/8] Scoring Lourenco bladder and Heck colorectal paired panels...")
    qb_allp, mb, _ = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=False)
    qb, _, log_bladder = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=True)
    qb_unfiltered_all, _, _ = et.load_lourenco_bladder(paths, source_rule=False, completeness=False, exclude_bovine=False)
    qb_unfilt = qb_unfiltered_all.drop(index=qb_unfiltered_all.index.intersection(bovine))
    qb_comm = ctl.common_gene_ranks(qb, mb)
    qh, mh, _ = et.load_heck_colorectal(paths, qc=True, exclude_bovine=True)

    qb_strict = et._ranks(qb.loc[qb.gt(0).all(axis=1)])
    configs = [
        ("bladder", "complete_cases", "Z", qb_strict, mb, lr_all, "bladder_complete_cases_categories.csv"),
        ("bladder", "all_proteins", "Z", qb_allp, mb, lr_all, "bladder_all_proteins_categories.csv"),
        ("bladder", "bovine_excluded", "Z", qb, mb, lr_all, "bladder_exact_z_categories.csv"),
        ("bladder", "common_genes", "Z", qb_comm, mb, lr_all, "bladder_common_genes_categories.csv"),
        ("bladder", "membrane", "Z", qb, mb, lr_memb, "bladder_membrane_categories.csv"),
        ("bladder", "bovine_excluded", "S", qb, mb, lr_all, "bladder_specificity_categories.csv"),
        ("bladder", "membrane", "S", qb, mb, lr_memb, "bladder_membrane_specificity_categories.csv"),
        ("bladder", "unfiltered_psm", "Z", qb_unfilt, mb, lr_all, "bladder_unfiltered_categories.csv"),
        ("colorectal", "bovine_excluded", "Z", qh, mh, lr_all, "colorectal_exact_z_categories.csv"),
        ("colorectal", "membrane", "Z", qh, mh, lr_memb, "colorectal_membrane_categories.csv"),
        ("colorectal", "bovine_excluded", "S", qh, mh, lr_all, "colorectal_specificity_categories.csv"),
        ("colorectal", "membrane", "S", qh, mh, lr_memb, "colorectal_membrane_specificity_categories.csv"),
    ]
    sens_frames = []
    bladder_z_cat_mat = None
    bladder_z_primary_tests = None
    colorectal_z_primary_tests = None
    for ds, lset, sc, q_in, m_in, lrs, fname in configs:
        M_grp, pairs = et.score_groups(q_in, ref_h, lrs, sc)
        if ds == "bladder" and lset == "bovine_excluded" and sc == "S":
            _save_fig1b_data(M_grp, gm_h, m_in, res / "figure1B_data.csv")
        M_cat = et.to_categories(M_grp, gm_h)
        t = et.line_tests(M_cat, m_in, f"{ds}_{lset}_{sc}")
        t["dataset"], t["ligand_set"], t["score"], t["n_interactions"] = ds, lset, sc, int(len(pairs))
        t.to_csv(res / fname, index=False)
        sens_frames.append(t)
        pairs.to_csv(res / f"DataS2_interactions_{ds}_{lset}_{sc}.csv", index=False)
        if ds == "bladder" and lset == "bovine_excluded" and sc == "Z":
            bladder_z_cat_mat = M_cat
            bladder_z_primary_tests = t
        if ds == "colorectal" and lset == "bovine_excluded" and sc == "Z":
            colorectal_z_primary_tests = t

    sens_all = pd.concat(sens_frames, ignore_index=True)
    sens_all.to_csv(res / "source_qc_sensitivity_primary.csv", index=False)

    # Also include first depth-matched draw in DataS1_per_label_effects.csv
    qt_draw0 = ctl.thin_to_ev_depth(qb, mb, np.random.default_rng(et.SEED))
    M_d0, pairs_d0 = et.score_groups(qt_draw0, ref_h, lr_all, "Z")
    t_d0 = et.line_tests(et.to_categories(M_d0, gm_h), mb, "bladder_depth_thinning_draw0_Z")
    t_d0["dataset"], t_d0["ligand_set"], t_d0["score"], t_d0["n_interactions"] = "bladder", "depth_thinning_draw0", "Z", int(len(pairs_d0))
    pd.concat([sens_all, t_d0], ignore_index=True).to_csv(res / "DataS1_per_label_effects.csv", index=False)

    _compute_bladder_ligand_contributions(qb, mb, ref_h, gm_h, lr_all, res / "DataS5_ligand_contributions.csv")

    # 2. Depth thinning, exact sign-flip, reverse-docking, and mapping permutation null
    print("[2/8] Running depth thinning, sign-flip, docking control, and mapping null...")
    dn_df = ctl.run_depth_thinning_suite(qb, mb, ref_h, gm_h, lr_all, n_draws=args.n_thin)
    dn_df.to_csv(res / "TableS5_downsampling_runs.csv", index=False)
    sign_flip_summary = ctl.run_sign_flip_exact(bladder_z_cat_mat, mb)

    for sender, filename in [(qb, "dock_vs_signal_exact.csv"),
                             (qb_unfilt, "dock_vs_signal_without_high.csv")]:
        docking = paired_controls.docking_summary(sender, mb, ref_h, gm_h, lr_all, lr_memb, lr_memb_rec)
        docking.to_csv(res / filename, index=False)

    mnull_summ, mnull_draws = ctl.run_mapping_null(paths, ref_h, gm_h, n_draws=args.n_perm)
    mnull_summ.to_csv(res / "mapping_null_summary.csv", index=False)
    mnull_draws.to_csv(res / "mapping_null_draws.csv.gz", index=False)

    # 3. Blochl AML SEC-purified EVs vs cells and CM (Data S6)
    print("[3/8] Scoring Blochl SEC-purified AML panel (PXD061404)...")
    bq, _ = et.load_blochl_aml(paths, exclude_bovine=True)
    Z_blochl, _ = et.score_groups(bq, ref_h, lr_all, "Z")
    S_blochl, _ = et.score_groups(bq, ref_h, lr_all, "S")
    Zb_cat = et.to_categories(Z_blochl, gm_h)
    Sb_cat = et.to_categories(S_blochl, gm_h)
    blochl_rows = []
    for sc_nm, Mcat in [("Z", Zb_cat), ("S", Sb_cat)]:
        for comp_nm, ca, cb in [
            ("EV_minus_Cell", ["G3_EV_1", "G3_EV_2", "G3_EV_3"], ["G2_Cells_1", "G2_Cells_2", "G2_Cells_3"]),
            ("EV_minus_CM", ["G3_EV_1", "G3_EV_2", "G3_EV_3"], ["G1_CM_1", "G1_CM_2", "G1_CM_3"]),
        ]:
            sub_r = []
            for c in Mcat.columns:
                va, vb = Mcat.loc[ca, c].values, Mcat.loc[cb, c].values
                pooled = np.sqrt((np.var(va, ddof=1) + np.var(vb, ddof=1)) / 2)
                diff = va.mean() - vb.mean()
                _, p = stats.ttest_rel(va, vb)
                sub_r.append({
                    "comparison": comp_nm, "score": sc_nm, "cell_type": c,
                    "mean_diff": diff, "pooled_SD": pooled,
                    "scaled_effect": diff / pooled if pooled > 0 else np.nan, "p_raw": float(p),
                })
            sdf = pd.DataFrame(sub_r)
            sdf["p_bh"] = bh_preserve_family(sdf["p_raw"].values)
            sdf["lineage"] = sdf["cell_type"].map(et.lineage)
            blochl_rows.append(sdf)
    blochl_df = pd.concat(blochl_rows, ignore_index=True)
    blochl_df.to_csv(res / "DataS6_blochl_sec_hematopoietic.csv", index=False)

    # 4. Serum-homolog sensitivity & Rodrigues core-EV PC1 + subline vs run checks
    print("[4/8] Evaluating bovine-serum homolog sensitivity and Rodrigues subline vs run checks...")
    lig = {s for col in lr_all["ligand_symbols"].astype(str) for s in col.split(";")}
    ev_cols = [c for c in qb_allp.columns if mb.loc[c, "compartment"] == "EV"]
    ce_cols = [c for c in qb_allp.columns if mb.loc[c, "compartment"] == "cell"]
    det_lig = sorted(g for g in lig if g in qb_allp.index and (qb_allp.loc[g] > 0).any())
    lq = pd.DataFrame({
        "gene": det_lig,
        "mean_rank_EV": qb_allp.loc[det_lig, ev_cols].mean(axis=1).values,
        "mean_rank_cell": qb_allp.loc[det_lig, ce_cols].mean(axis=1).values,
        "bovine": [g in bovine for g in det_lig],
    }).sort_values("mean_rank_EV", ascending=False)
    lq.to_csv(res / "TableS6_ligand_ranks.csv", index=False)

    qh_exp_all, exp_meta = et.load_hoshino_explants(paths, exclude_bovine=False)
    ex_tum_cols = [f"{p}_T" for p in exp_meta["patient"]]
    ex_nrm_cols = [f"{p}_AN" for p in exp_meta["patient"]]
    ex_rows = []
    for g in det_lig:
        if g in qh_exp_all.index and (qh_exp_all.loc[g] > 0).any():
            ex_rows.append({
                "gene": g,
                "bovine": g in bovine,
                "tumor_detected": int(qh_exp_all.loc[g, ex_tum_cols].gt(0).sum()),
                "adj_normal_detected": int(qh_exp_all.loc[g, ex_nrm_cols].gt(0).sum()),
                "explant_mean_rank": float(qh_exp_all.loc[g, ex_tum_cols].mean()),
                "explant_adj_normal_mean_rank": float(qh_exp_all.loc[g, ex_nrm_cols].mean()),
            })
    pd.DataFrame(ex_rows).to_csv(res / "explant_bovine_ligand_ranks.csv", index=False)

    q_pla, pla_meta = et.load_hoshino_plasma(paths)
    pla_rows = []
    for label, drop in [("all proteins", set()), ("minus bovine", bovine)]:
        Ep = q_pla.drop(index=[g for g in drop if g in q_pla.index])
        Zp, _ = et.score_groups(Ep, ref_h, lr_all, "Z")
        bc_p = et.to_categories(Zp, gm_h)
        case = bc_p.index[pla_meta.loc[bc_p.index, "group"].isin(["epithelioid", "biphasic", "sarcomatoid"])]
        ctrl = bc_p.index[pla_meta.loc[bc_p.index, "group"] == "healthy control"]
        for test, equal_var in [("equal_variance", True), ("Welch", False)]:
            t, p = stats.ttest_ind(bc_p.loc[case], bc_p.loc[ctrl], axis=0, equal_var=equal_var)
            pla_rows.append(pd.DataFrame({
                "filter": label, "test": test, "cell_type": bc_p.columns,
                "n_cases": len(case), "n_controls": len(ctrl),
                "mesothelioma": bc_p.loc[case].mean().to_numpy(),
                "control": bc_p.loc[ctrl].mean().to_numpy(), "t": t, "p": p,
                "status": np.where(np.isfinite(p), "estimated", "undefined"),
                "p_bh": bh_preserve_family(p),
            }))
    plasma = pd.concat(pla_rows, ignore_index=True)
    plasma.to_csv(res / "plasma_flip_mesothelioma_vs_control.csv", index=False)
    plasma.assign(hit=plasma.p_bh < .05).groupby(
        ["test", "filter", "n_cases", "n_controls"], as_index=False
    ).agg(labels=("p_bh", "size"), BH_hits=("hit", "sum"), min_q=("p_bh", "min")).to_csv(
        res / "plasma_test_sensitivity.csv", index=False)


    q_sub_raw, sub_grp = et.load_rodrigues_sublines(paths, resid=False)
    pc1_df, pc1_stats = ctl.compute_rodrigues_pc1_diagnostic(q_sub_raw, sub_grp)
    pc1_df.to_csv(res / "TableS14_core_vesicle_pc1.csv", index=False)

    pd.DataFrame([{
        k: v for k, v in pc1_stats.items() if not k.startswith(("brain_de", "min_q", "subline_allocations"))
    }]).to_csv(res / "TableS14_variance_decomposition.csv", index=False)

    # Subline-level (n=6) alongside run-level (n=18) organotropic EVChat Z checks
    q_sub_bov = q_sub_raw.drop(index=[g for g in bovine if g in q_sub_raw.index])
    Z_rod, pairs_rod = et.score_groups(q_sub_bov, ref_h, lr_all, "Z")
    Zr_cat = et.to_categories(Z_rod, gm_h)
    Zr_sub6 = Zr_cat.groupby(sub_grp.values).mean()
    core_rod = q_sub_bov.loc[[c for c in et.CORE_EV_MARKERS if c in q_sub_bov.index]].mean(axis=0)
    rod_check_rows = [
        {"outcome": "Gene_rank_differential_abundance", "contrast": "Brain-tropic (831, 231BR) vs other sublines", "unit": "run_level_unadjusted", "n_units": 18, "n_features_or_categories": int(len(q_sub_raw)), "bh5_discoveries": pc1_stats["brain_de_raw18"], "min_bh_q": pc1_stats["min_q_raw18"]},
        {"outcome": "Gene_rank_differential_abundance", "contrast": "Brain-tropic (831, 231BR) vs other sublines", "unit": "run_level_core_EV_adjusted_OLS", "n_units": 18, "n_features_or_categories": int(len(q_sub_raw)), "bh5_discoveries": pc1_stats["brain_de_joint18"], "min_bh_q": pc1_stats["min_q_adjusted18"]},
        {"outcome": "Gene_rank_differential_abundance", "contrast": "Brain-tropic (831, 231BR) vs other sublines", "unit": "subline_means_t_test", "n_units": 6, "n_features_or_categories": int(len(q_sub_raw)), "bh5_discoveries": pc1_stats["brain_de_subline6"], "min_bh_q": pc1_stats["min_q_subline6"]},
    ]
    rod_check_rows.append(dict(rod_check_rows[-1], unit="subline_means_core_EV_adjusted_OLS",
                               bh5_discoveries=pc1_stats["brain_de_subline6_adjusted"],
                               min_bh_q=pc1_stats["min_q_subline6_adjusted"]))
    for row in rod_check_rows:
        if row["n_units"] == 6:
            row["label_allocations"] = pc1_stats["subline_allocations"]
            row["exact_label_p_floor"] = 1 / pc1_stats["subline_allocations"]
    for trop_lbl, grp_set in [
        ("Brain-tropic (831, 231BR) vs other sublines", {"831_brain_tropic", "Yoneda_brain_tropic"}),
        ("Lung-tropic (4173, 4175) vs other sublines", {"4173_lung_tropic", "4175_lung_tropic"}),
    ]:
        m18 = sub_grp.isin(grp_set).values
        m6 = np.array([g in grp_set for g in Zr_sub6.index])
        p18 = np.array([stats.ttest_ind(Zr_cat.iloc[m18, j], Zr_cat.iloc[~m18, j]).pvalue for j in range(Zr_cat.shape[1])])
        _, _, p18_adj = checked_ols_group_contrast(Zr_cat.iloc[m18], core_rod.iloc[m18], Zr_cat.iloc[~m18], core_rod.iloc[~m18])
        p6 = np.array([stats.ttest_ind(Zr_sub6.iloc[m6, j], Zr_sub6.iloc[~m6, j]).pvalue for j in range(Zr_sub6.shape[1])])
        q18, q18_adj, q6 = bh_preserve_family(p18), bh_preserve_family(p18_adj), bh_preserve_family(p6)
        rod_check_rows.extend([
            {"outcome": f"EVChat_Z_compatibility (P={len(pairs_rod)})", "contrast": trop_lbl, "unit": "run_level_unadjusted", "n_units": 18, "n_features_or_categories": 656, "bh5_discoveries": int((q18 < 0.05).sum()), "min_bh_q": float(np.nanmin(q18))},
            {"outcome": f"EVChat_Z_compatibility (P={len(pairs_rod)})", "contrast": trop_lbl, "unit": "run_level_core_EV_adjusted_OLS", "n_units": 18, "n_features_or_categories": 656, "bh5_discoveries": int((q18_adj < 0.05).sum()), "min_bh_q": float(np.nanmin(q18_adj))},
            {"outcome": f"EVChat_Z_compatibility (P={len(pairs_rod)})", "contrast": trop_lbl, "unit": "subline_means_t_test", "n_units": 6, "n_features_or_categories": 656, "bh5_discoveries": int((q6 < 0.05).sum()), "min_bh_q": float(np.nanmin(q6))},
        ])
    pd.DataFrame(rod_check_rows).to_csv(res / "rodrigues_organotropism_checks.csv", index=False)

    # 5. Hoshino multi-tumor (DataS7), aligned LUAD TME (DataS7b), and paired surgical explants (DataS8)
    print("[5/8] Scoring Hoshino multi-tumor lines, aligned LUAD TME models, and surgical explants...")
    ev_hosh, hosh_meta = et.load_hoshino_cell_lines(paths)
    ann_hosh = pd.read_csv(paths.hoshino_sender_annotation()).set_index("deposit_label")
    core_hosh = [c for c in et.CORE_EV_MARKERS if c in ev_hosh.index]
    core_score_hosh = ev_hosh.loc[core_hosh].mean(axis=0)
    r_hosh_depth, p_hosh_depth = stats.pearsonr(core_score_hosh.loc[hosh_meta.index], hosh_meta["median_depth"])
    pd.DataFrame({
        "cell_line": hosh_meta.index,
        "n_runs": hosh_meta["n_runs"].values,
        "median_depth": hosh_meta["median_depth"].values,
        "core_ev_mean_rank": core_score_hosh.loc[hosh_meta.index].values,
    }).to_csv(res / "hoshino_108_core_depth.csv", index=False)

    TUM59 = [s for s in ev_hosh.columns if s in ann_hosh.index and ann_hosh.loc[s, "class"] == "tumor" and ann_hosh.loc[s, "confidence"] in ("high", "medium")]
    LUAD7 = [s for s in ev_hosh.columns if s in ann_hosh.index and "lung" in str(ann_hosh.loc[s, "tumor_type"]).lower() and ann_hosh.loc[s, "class"] == "tumor" and ann_hosh.loc[s, "confidence"] == "high"]

    q_hosh_bov = ev_hosh.drop(index=[g for g in bovine if g in ev_hosh.index])
    core_10 = [c for c in et.CORE_EV_MARKERS if c in q_hosh_bov.index]
    core_s10 = q_hosh_bov.loc[core_10].mean(axis=0)
    Z_h, _ = et.score_groups(q_hosh_bov, ref_h, lr_all, "Z")
    Zh_cat = et.to_categories(Z_h, gm_h)
    tum56_df = Zh_cat.loc[TUM59].groupby(ann_hosh.loc[TUM59, "cell_line"]).mean()
    core_tum56 = core_s10.loc[TUM59].groupby(ann_hosh.loc[TUM59, "cell_line"]).mean()

    # Also collapse repeated non-tumor donor prefixes (N253_*, N274_*) into 8 distinct non-tumor sources
    nor_donor_ids = pd.Series({s: (s.split("_")[0] if s.startswith(("N253_", "N255_", "N274_")) else s) for s in NOR11})
    nor8_df = Zh_cat.loc[NOR11].groupby(nor_donor_ids.values).mean()
    core_nor8 = core_s10.loc[NOR11].groupby(nor_donor_ids.values).mean()

    adj56, t56_arr, p56_arr = checked_ols_group_contrast(tum56_df, core_tum56, Zh_cat.loc[NOR11], core_s10.loc[NOR11])
    adj16, t16_arr, p16_arr = checked_ols_group_contrast(Zh_cat.loc[TUM16], core_s10.loc[TUM16], Zh_cat.loc[NOR11], core_s10.loc[NOR11])
    adj56_n8, t56_n8, p56_n8 = checked_ols_group_contrast(tum56_df, core_tum56, nor8_df, core_nor8)
    d1_df = pd.DataFrame([{
        "cell_type": ct, "lineage": et.lineage(ct),
        "tum56_raw_mean": float(tum56_df[ct].mean()),
        "tum16_raw_mean": float(Zh_cat.loc[TUM16, ct].mean()),
        "nontum11_raw_mean": float(Zh_cat.loc[NOR11, ct].mean()),
        "adj_diff_56vs11": float(adj56[i]), "t_56vs11": float(t56_arr[i]), "p_56vs11": float(p56_arr[i]),
        "adj_diff_16vs11": float(adj16[i]), "t_16vs11": float(t16_arr[i]), "p_16vs11": float(p16_arr[i]),
        "adj_diff_56vs8_donors": float(adj56_n8[i]), "t_56vs8_donors": float(t56_n8[i]), "p_56vs8_donors": float(p56_n8[i]),
    } for i, ct in enumerate(Zh_cat.columns)])
    d1_df["bh_56vs11"] = bh_preserve_family(d1_df["p_56vs11"].values)
    d1_df["bonf_56vs11"] = np.minimum(1.0, d1_df["p_56vs11"].values * len(d1_df))
    d1_df["bh_16vs11"] = bh_preserve_family(d1_df["p_16vs11"].values)
    d1_df["bh_56vs8_donors"] = bh_preserve_family(d1_df["p_56vs8_donors"].values)
    d1_df.to_csv(res / "DataS7_hoshino_tumor_vs_nontumor.csv", index=False)

    # Aligned LUAD TME model: both unadjusted two-sample t-test AND core-EV-marker-adjusted OLS
    luad_g = gm_tme[(gm_tme["disease"] == "lung adenocarcinoma") & (gm_tme["tissue"] == "lung")]
    Ztme_df, _ = et.score_groups(q_hosh_bov, ref_tme, lr_all, "Z")
    Ztme_luad = Ztme_df[luad_g.index].T.groupby(luad_g["cell_type"]).mean().T
    adj_luad, t_luad_adj, p_luad_adj = checked_ols_group_contrast(
        Ztme_luad.loc[LUAD7], core_s10.loc[LUAD7], Ztme_luad.loc[NOR11], core_s10.loc[NOR11]
    )
    d2_rows = []
    for i, ct in enumerate(Ztme_luad.columns):
        t_v, p_v = stats.ttest_ind(Ztme_luad.loc[LUAD7, ct], Ztme_luad.loc[NOR11, ct], equal_var=True)
        d2_rows.append({
            "cell_type": ct, "lineage": et.lineage(ct),
            "luad7_mean": float(Ztme_luad.loc[LUAD7, ct].mean()),
            "nontum11_mean": float(Ztme_luad.loc[NOR11, ct].mean()),
            "diff": float(Ztme_luad.loc[LUAD7, ct].mean() - Ztme_luad.loc[NOR11, ct].mean()),
            "t": float(t_v), "p_raw": float(p_v),
            "adj_diff": float(adj_luad[i]), "t_adj": float(t_luad_adj[i]), "p_adj_raw": float(p_luad_adj[i]),
        })
    d2_df = pd.DataFrame(d2_rows)
    d2_df["p_bh"] = bh_preserve_family(d2_df["p_raw"].values)
    d2_df["p_adj_bh"] = bh_preserve_family(d2_df["p_adj_raw"].values)
    d2_df["same_sign_after_adjustment"] = np.sign(d2_df["diff"]) == np.sign(d2_df["adj_diff"])
    d2_df.to_csv(res / "DataS7b_luad_tme_engagement.csv", index=False)

    qh_luca, _ = et.load_hoshino_explants(paths, exclude_bovine=True)
    ref_luad = ref_tme[luad_g.index]
    S_ex, _ = et.score_groups(qh_luca, ref_luad, lr_all, "S")
    S_ex_cat = S_ex.T.groupby(luad_g["cell_type"]).mean().T
    ex_tme_rows = []
    for ct in S_ex_cat.columns:
        vt = np.array([S_ex_cat.loc[f"{p}_T", ct] for p in exp_meta["patient"]])
        vn = np.array([S_ex_cat.loc[f"{p}_AN", ct] for p in exp_meta["patient"]])
        d = vt - vn
        sd_d = float(d.std(ddof=1))
        p_v = float(stats.ttest_1samp(d, 0.0).pvalue) if sd_d > 0 else np.nan
        ex_tme_rows.append({
            "cell_type": ct, "lineage": et.lineage(ct),
            "mean_diff_S": float(d.mean()),
            "cohen_dz": float(d.mean() / sd_d) if sd_d > 0 else np.nan,
            "p_raw": p_v, "n_pos_of_14": int((d > 0).sum()),
            "status": "estimated" if sd_d > 0 else "zero_variance",
        })
    ex_tme_df = pd.DataFrame(ex_tme_rows)
    ex_tme_df["p_bh"] = bh_preserve_family(ex_tme_df["p_raw"].values)
    ex_tme_df.to_csv(res / "DataS8_surgical_explant_tme.csv", index=False)

    audit.lung_checks(res, q_hosh_bov, qh_exp_all, exp_meta, LUAD7, NOR11, lr_all,
                      ref_h, gm_h, ref_tme, luad_g, Z_h, d2_df, ex_tme_df)
    # 6. Hu primary human T-cell EVs: fixed-calibration 7-run, complete 7-run refit (115 profiles), and all-8-run
    print("[6/8] Scoring Hu primary human T-cell EVs (8-run, fixed-7-run, and complete 7-run refit)...")
    qt8, tcell_info = et.load_hu_tcell_ev(paths)
    cols8, cols7 = tcell_info["cols8"], tcell_info["cols7"]
    at4_ids, nt4_all_ids = tcell_conditions(cols8, expected_at=4, expected_nt=4)
    at3_ids, nt4_ids = tcell_conditions(cols7, expected_at=3, expected_nt=4)
    qt7 = qt8[cols7]
    qt7_pos = qt7[(qt7 > 0).any(axis=1)]

    cargo_genes = ["GZMB", "CD2", "ITGAL", "ITGB2", "ICAM1", "HLA-A", "HLA-B", "HLA-C", "HLA-E", "B2M", "CD3E", "LCK", "MIF", "ADAM10", "LGALS1", "CD81", "SDCBP", "PDCD6IP"]
    pd.DataFrame([{
        "gene": g,
        "AT_markerpos3_mean_rank": float(qt7.loc[g, at3_ids].mean()),
        "AT_all4_mean_rank": float(qt8.loc[g, at4_ids].mean()),
        "NT_4_mean_rank": float(qt7.loc[g, nt4_ids].mean()),
    } for g in cargo_genes if g in qt8.index]).to_csv(res / "pxd075986_tcell_ev_cargo_ranks.csv", index=False)

    solid_tum55 = [
        s for s in ev_hosh.columns
        if s in ann_hosh.index and ann_hosh.loc[s, "class"] == "tumor"
        and ann_hosh.loc[s, "confidence"] in ("high", "medium")
        and ann_hosh.loc[s, "tissue_of_origin"] != "blood"
    ]
    all_genes8 = sorted((set(ev_hosh.index) | set(qt8.index)) - bovine)
    comb8 = pd.DataFrame(0.0, index=all_genes8, columns=list(ev_hosh.columns) + cols8)
    comb8.loc[ev_hosh.index.intersection(all_genes8), ev_hosh.columns] = ev_hosh.loc[ev_hosh.index.intersection(all_genes8)]
    comb8.loc[qt8.index.intersection(all_genes8), cols8] = qt8.loc[qt8.index.intersection(all_genes8)]

    # Complete 7-run refit panel (115 profiles: 108 Hoshino + 7 marker-positive Hu; hATexo1 excluded prior to eligibility & standardization)
    all_genes7 = sorted((set(ev_hosh.index) | set(qt7_pos.index)) - bovine)
    comb7 = pd.DataFrame(0.0, index=all_genes7, columns=list(ev_hosh.columns) + cols7)
    comb7.loc[ev_hosh.index.intersection(all_genes7), ev_hosh.columns] = ev_hosh.loc[ev_hosh.index.intersection(all_genes7)]
    comb7.loc[qt7_pos.index.intersection(all_genes7), cols7] = qt7_pos.loc[qt7_pos.index.intersection(all_genes7)]

    tcell_results, tcell_drivers = {}, {}
    apc_groups = gm_h[gm_h["cell_type"].isin(["conventional dendritic cell", "dendritic cell", "macrophage", "B cell"])].index
    at_ix = [comb8.columns.get_loc(c) for c in at3_ids]
    nt_ix = [comb8.columns.get_loc(c) for c in nt4_ids]
    apc_ix = [ref_h.columns.get_loc(g) for g in apc_groups]

    for mode in ("signal", "dock"):
        L_c, R_c, pairs_c = et.build(comb8, ref_h, lr_all, mode)
        Lz_c, Rz_c = et.zs(L_c), et.zs(R_c)
        Z_c, _ = et.exact_z(Lz_c, Rz_c)
        Zc_cat = et.to_categories(pd.DataFrame(Z_c, index=comb8.columns, columns=ref_h.columns), gm_h)

        L_nn, R_nn, _ = et.build_nonneg(comb8, ref_h, lr_all, mode)
        A_c, S_c = et.engagement_nonneg(L_nn, R_nn)
        Ac_cat = et.to_categories(pd.DataFrame(A_c, index=comb8.columns, columns=ref_h.columns), gm_h)
        Sc_cat = et.to_categories(pd.DataFrame(S_c, index=comb8.columns, columns=ref_h.columns), gm_h)

        # Complete 7-run refit without hATexo1
        L_r7, R_r7, pairs_r7 = et.build(comb7, ref_h, lr_all, mode)
        Z_r7, _ = et.exact_z(et.zs(L_r7), et.zs(R_r7))
        Zr7_cat = et.to_categories(pd.DataFrame(Z_r7, index=comb7.columns, columns=ref_h.columns), gm_h)
        L_r7_nn, R_r7_nn, _ = et.build_nonneg(comb7, ref_h, lr_all, mode)
        A_r7, _ = et.engagement_nonneg(L_r7_nn, R_r7_nn)
        Ar7_cat = et.to_categories(pd.DataFrame(A_r7, index=comb7.columns, columns=ref_h.columns), gm_h)

        Z_sol52 = Zc_cat.loc[solid_tum55].groupby(ann_hosh.loc[solid_tum55, "cell_line"]).mean()
        Zr7_sol52 = Zr7_cat.loc[solid_tum55].groupby(ann_hosh.loc[solid_tum55, "cell_line"]).mean()
        S_sol52 = Sc_cat.loc[solid_tum55].groupby(ann_hosh.loc[solid_tum55, "cell_line"]).mean()
        A_sol52 = Ac_cat.loc[solid_tum55].groupby(ann_hosh.loc[solid_tum55, "cell_line"]).mean()

        rows_tc = []
        for ct in Zc_cat.columns:
            vt7_z, vt8_z, vs_z = Zc_cat.loc[cols7, ct].values, Zc_cat.loc[cols8, ct].values, Z_sol52[ct].values
            vr7_z, vs_r7_z = Zr7_cat.loc[cols7, ct].values, Zr7_sol52[ct].values
            _, p_z7 = stats.ttest_ind(vt7_z, vs_z, equal_var=False)
            _, p_z7_refit = stats.ttest_ind(vr7_z, vs_r7_z, equal_var=False)
            _, p_z8 = stats.ttest_ind(vt8_z, vs_z, equal_var=False)
            _, p_at_nt7 = stats.ttest_ind(Zc_cat.loc[at3_ids, ct].values, Zc_cat.loc[nt4_ids, ct].values, equal_var=False)
            _, p_at_nt7_refit = stats.ttest_ind(Zr7_cat.loc[at3_ids, ct].values, Zr7_cat.loc[nt4_ids, ct].values, equal_var=False)
            _, p_at_nt8 = stats.ttest_ind(Zc_cat.loc[at4_ids, ct].values, Zc_cat.loc[nt4_all_ids, ct].values, equal_var=False)
            _, p_a7 = stats.ttest_ind(Ac_cat.loc[at3_ids, ct].values, Ac_cat.loc[nt4_ids, ct].values, equal_var=False)
            _, p_a7_refit = stats.ttest_ind(Ar7_cat.loc[at3_ids, ct].values, Ar7_cat.loc[nt4_ids, ct].values, equal_var=False)
            _, p_a8 = stats.ttest_ind(Ac_cat.loc[at4_ids, ct].values, Ac_cat.loc[nt4_all_ids, ct].values, equal_var=False)
            vt7_s, vs_s = Sc_cat.loc[cols7, ct].values, S_sol52[ct].values
            _, p_s7 = stats.ttest_ind(vt7_s, vs_s, equal_var=False)
            rows_tc.append({
                "mode": mode, "cell_type": ct, "lineage": et.lineage(ct),
                "n_pairs_116": int(len(pairs_c)), "n_pairs_115_refit": int(len(pairs_r7)),
                "TcellEV7_Z": float(vt7_z.mean()), "TcellEV7_refit_Z": float(vr7_z.mean()), "TcellEV8_Z": float(vt8_z.mean()),
                "AT_Z_markerpos3": float(Zc_cat.loc[at3_ids, ct].mean()),
                "AT_Z_refit3": float(Zr7_cat.loc[at3_ids, ct].mean()),
                "AT_Z_all4": float(Zc_cat.loc[at4_ids, ct].mean()),
                "NT_Z_4": float(Zc_cat.loc[nt4_ids, ct].mean()),
                "NT_Z_refit4": float(Zr7_cat.loc[nt4_ids, ct].mean()),
                "SolidTumEV52_Z": float(vs_z.mean()),
                "p_Z7_vs_tum52": float(p_z7), "p_Z7_refit_vs_tum52": float(p_z7_refit), "p_Z8_vs_tum52": float(p_z8),
                "p_AT_vs_NT_7": float(p_at_nt7), "p_AT_vs_NT_7_refit": float(p_at_nt7_refit), "p_AT_vs_NT_8": float(p_at_nt8),
                "TcellEV7_S": float(vt7_s.mean()), "AT_S_markerpos3": float(Sc_cat.loc[at3_ids, ct].mean()),
                "NT_S_4": float(Sc_cat.loc[nt4_ids, ct].mean()), "SolidTumEV52_S": float(vs_s.mean()), "p_S7_vs_tum52": float(p_s7),
                "AT_A_markerpos3": float(Ac_cat.loc[at3_ids, ct].mean()),
                "AT_A_all4": float(Ac_cat.loc[at4_ids, ct].mean()),
                "NT_A_4": float(Ac_cat.loc[nt4_ids, ct].mean()),
                "SolidTumEV52_A": float(A_sol52[ct].mean()),
                "p_A_AT_vs_NT_7": float(p_a7), "p_A_AT_vs_NT_7_refit": float(p_a7_refit), "p_A_AT_vs_NT_8": float(p_a8),
            })
        tc_df = pd.DataFrame(rows_tc)
        tc_df["bh_Z7_vs_tum52"] = bh_preserve_family(tc_df["p_Z7_vs_tum52"].values)
        tc_df["bh_Z7_refit_vs_tum52"] = bh_preserve_family(tc_df["p_Z7_refit_vs_tum52"].values)
        tc_df["bh_Z8_vs_tum52"] = bh_preserve_family(tc_df["p_Z8_vs_tum52"].values)
        tc_df["bh_S7_vs_tum52"] = bh_preserve_family(tc_df["p_S7_vs_tum52"].values)
        tc_df["bh_AT_vs_NT_7"] = bh_preserve_family(tc_df["p_AT_vs_NT_7"].values)
        if mode == "dock":
            audit.activation_checks(res, comb8, qt8, ref_h, gm_h, lr_all, bovine, pairs_c,
                                    Zc_cat, Ac_cat, tc_df, at3_ids, nt4_ids, at4_ids)
        tcell_results[mode] = tc_df

        drv = pairs_c.copy()
        drv["ev_avail_AT"] = L_c[at_ix].mean(0)
        drv["rec_avail_APC"] = R_c[apc_ix].mean(0)
        drv["contrib_AT"] = Lz_c[at_ix].mean(0) * Rz_c[apc_ix].mean(0)
        drv["contrib_NT"] = Lz_c[nt_ix].mean(0) * Rz_c[apc_ix].mean(0)
        drv = drv[(drv["ev_avail_AT"] > 0) & (drv["rec_avail_APC"] > 0)].sort_values("contrib_AT", ascending=False)
        tcell_drivers[mode] = drv

    pd.concat(tcell_results.values(), ignore_index=True).to_csv(res / "DataS9_primary_human_tcell_ev.csv", index=False)
    tcell_drivers["signal"].head(30).to_csv(res / "pxd075986_drivers_signal.csv", index=False)
    tcell_drivers["dock"].head(30).to_csv(res / "pxd075986_drivers_dock.csv", index=False)

    # 7. Export frozen reference calibration + evaluate single-sample portability & ligand-balanced baseline
    print("[7/8] Exporting frozen reference calibration and evaluating ligand-balanced baseline...")
    frozen_ref = et.fit_frozen_reference(
        q_hosh_bov, ref_h, gm_h, lr_all,
        mode="signal", bovine_genes=bovine,
        reference_name="hoshino108_x_census_healthy_signal",
    )
    et.save_frozen_reference(
        frozen_ref,
        out_npz=res / "frozen_reference_calibration.npz",
        out_json=res / "frozen_reference_manifest.json",
        out_tsv=res / "frozen_reference_interactions.tsv",
    )
    # Save a compact single-sample example TSV (253J_EV_0 ranks) for out-of-the-box CLI verification
    qb[["253J_EV_0"]].rename_axis("gene_symbol").reset_index().to_csv(
        res / "example_single_ev_proteome.tsv", sep="\t", index=False
    )

    fres_bl_batch = et.evchat_score_new_sample(qb, frozen_ref, apply_bovine_mask=False, input_is_ranks=True)
    fres_bl_one = et.evchat_score_new_sample(qb["253J_EV_0"], frozen_ref, apply_bovine_mask=False, input_is_ranks=True)
    invariance_max_diff = float(np.max(np.abs(
        fres_bl_batch["Z_category"].loc["253J_EV_0"].values - fres_bl_one["Z_category"].loc["253J_EV_0"].values
    )))
    tf_bl = et.line_tests(fres_bl_batch["Z_category"], mb, "bladder_frozen_hoshino108_Z")
    fres_hk_batch = et.evchat_score_new_sample(qh, frozen_ref, apply_bovine_mask=False, input_is_ranks=True)
    tf_hk = et.line_tests(fres_hk_batch["Z_category"], mh, "colorectal_frozen_hoshino108_Z")

    B_bl, Zbal_bl, lig_bl = et.score_ligand_balanced(qb, ref_h, lr_all, mode="signal")
    A_bl_grp, _ = et.score_groups(qb, ref_h, lr_all, "A")
    C_bl_B = et.to_categories(B_bl, gm_h)
    C_bl_A = et.to_categories(A_bl_grp, gm_h)
    C_bl_Zbal = et.to_categories(Zbal_bl, gm_h)
    t_bl_B = et.line_tests(C_bl_B, mb, "bladder_ligand_balanced_B")
    t_bl_A = et.line_tests(C_bl_A, mb, "bladder_uncentered_A")
    t_bl_Zbal = et.line_tests(C_bl_Zbal, mb, "bladder_ligand_balanced_Z")

    rho_froz_bl = float(stats.spearmanr(tf_bl["scaled_effect"], bladder_z_primary_tests["scaled_effect"]).statistic)
    sign_froz_bl = float(100.0 * np.mean(np.sign(tf_bl["scaled_effect"]) == np.sign(bladder_z_primary_tests["scaled_effect"])))
    rho_froz_hk = float(stats.spearmanr(tf_hk["scaled_effect"], colorectal_z_primary_tests["scaled_effect"]).statistic)
    rho_sample_BA = float(np.median([stats.spearmanr(C_bl_B.iloc[i], C_bl_A.iloc[i]).statistic for i in range(len(C_bl_B))]))
    rho_sample_ZZ = float(np.median([stats.spearmanr(C_bl_Zbal.iloc[i], bladder_z_cat_mat.iloc[i]).statistic for i in range(len(C_bl_Zbal))]))
    rho_diff_BA = float(stats.spearmanr(t_bl_B["scaled_effect"], t_bl_A["scaled_effect"]).statistic)
    rho_diff_ZZ = float(stats.spearmanr(t_bl_Zbal["scaled_effect"], bladder_z_primary_tests["scaled_effect"]).statistic)
    sign_diff_ZZ = float(100.0 * np.mean(np.sign(t_bl_Zbal["scaled_effect"]) == np.sign(bladder_z_primary_tests["scaled_effect"])))

    port_df = pd.DataFrame([
        {
            "check": "Single-sample vs 36-sample batch invariance (evchat_score_new_sample)",
            "dataset": "Lourenco bladder (253J_EV_0)",
            "features_or_pairs": int(frozen_ref["n_interactions"]),
            "spearman_rho": 1.0,
            "same_sign_pct": 100.0,
            "bh5_discoveries_of_656": np.nan,
            "max_abs_diff": invariance_max_diff,
        },
        {
            "check": "Frozen Hoshino-108 EV reference Z vs within-cohort Z (EV - cell contrasts)",
            "dataset": "Lourenco bladder (6 lines)",
            "features_or_pairs": int(frozen_ref["n_interactions"]),
            "spearman_rho": round(rho_froz_bl, 4),
            "same_sign_pct": round(sign_froz_bl, 1),
            "bh5_discoveries_of_656": int((tf_bl["p_adjusted"] < 0.05).sum()),
            "max_abs_diff": np.nan,
        },
        {
            "check": "Frozen Hoshino-108 EV reference Z vs within-cohort Z (EV - cell contrasts)",
            "dataset": "Heck colorectal (3 lines)",
            "features_or_pairs": int(frozen_ref["n_interactions"]),
            "spearman_rho": round(rho_froz_hk, 4),
            "same_sign_pct": round(float(100.0 * np.mean(np.sign(tf_hk["scaled_effect"]) == np.sign(colorectal_z_primary_tests["scaled_effect"]))), 1),
            "bh5_discoveries_of_656": int((tf_hk["p_adjusted"] < 0.05).sum()),
            "max_abs_diff": np.nan,
        },
        {
            "check": "Degree-balanced ligand baseline B(s,h) vs EVChat A(s,h) (median per-sample ranking)",
            "dataset": "Lourenco bladder (36 samples)",
            "features_or_pairs": int(len(lig_bl)),
            "spearman_rho": round(rho_sample_BA, 4),
            "same_sign_pct": np.nan,
            "bh5_discoveries_of_656": int((t_bl_B["p_adjusted"] < 0.05).sum()),
            "max_abs_diff": np.nan,
        },
        {
            "check": "Degree-balanced ligand baseline B(s,h) vs EVChat A(s,h) (EV - cell contrasts)",
            "dataset": "Lourenco bladder (6 lines)",
            "features_or_pairs": int(len(lig_bl)),
            "spearman_rho": round(rho_diff_BA, 4),
            "same_sign_pct": round(float(100.0 * np.mean(np.sign(t_bl_B["scaled_effect"]) == np.sign(t_bl_A["scaled_effect"]))), 1),
            "bh5_discoveries_of_656": int((t_bl_B["p_adjusted"] < 0.05).sum()),
            "max_abs_diff": np.nan,
        },
        {
            "check": "Standardized degree-balanced Z_bal(s,h) vs EVChat Z(s,h) (EV - cell contrasts)",
            "dataset": "Lourenco bladder (6 lines)",
            "features_or_pairs": int(lig_bl["used_in_Z_bal"].sum()),
            "spearman_rho": round(rho_diff_ZZ, 4),
            "same_sign_pct": round(sign_diff_ZZ, 1),
            "bh5_discoveries_of_656": int((t_bl_Zbal["p_adjusted"] < 0.05).sum()),
            "max_abs_diff": np.nan,
        },
    ])
    port_df.to_csv(res / "TableS17_portability_and_baseline.csv", index=False)

    paired_controls.paired_checks(log_bladder["psm_bound_genes"], res, qb, mb, qh, mh, bq, ref_h, gm_h, lr_all, lr_memb,
                        frozen_ref, qb_comm, qb_strict, args.n_thin)
    paired_controls.omitted_flag_controls(res, qb_unfiltered_all, mb, ref_h, gm_h, lr_all, lr_memb, bovine, args.n_thin)
    # 8. Save master summary JSON
    print("[8/8] Writing verified summary JSON...")
    summary_json = {
        "blochl_sec_ev_vs_cell_Z_bh": int((blochl_df.query("comparison=='EV_minus_Cell' and score=='Z'")["p_bh"] < 0.05).sum()),
        "blochl_sec_ev_vs_cell_Z_med": round(float(blochl_df.query("comparison=='EV_minus_Cell' and score=='Z'")["scaled_effect"].abs().median()), 2),
        "blochl_sec_ev_vs_cm_Z_bh": int((blochl_df.query("comparison=='EV_minus_CM' and score=='Z'")["p_bh"] < 0.05).sum()),
        "blochl_sec_ev_vs_cm_Z_med": round(float(blochl_df.query("comparison=='EV_minus_CM' and score=='Z'")["scaled_effect"].abs().median()), 2),
        "pxd015210_pc1_var_pct": pc1_stats["pc1_var_pct"],
        "pxd015210_pc1_core_r": round(pc1_stats["r_pc1_core"], 4),
        "pxd015210_pc1_core_p": pc1_stats["p_pc1_core"],
        "pxd015210_pc1_subline_r": round(pc1_stats["r_pc1_subline"], 4),
        "pxd015210_pc1_subline_p": pc1_stats["p_pc1_subline"],
        "pxd015210_pc1_nonmarker_var_pct": round(pc1_stats["pc1_nonmarker_var_pct"], 2),
        "pxd015210_pc1_nonmarker_core_r": round(pc1_stats["r_pc1_nonmarker_core"], 4),
        "pxd015210_pc1_nonmarker_core_p": pc1_stats["p_pc1_nonmarker_core"],
        "pxd015210_brain_de_raw18": pc1_stats["brain_de_raw18"],
        "pxd015210_brain_de_joint18": pc1_stats["brain_de_joint18"],
        "pxd015210_brain_de_subline6": pc1_stats["brain_de_subline6"],
        "hoshino_core_depth_r": round(float(r_hosh_depth), 4),
        "hoshino_core_depth_p": float(p_hosh_depth),
        "luad_tme_unadj_bh5": int((d2_df["p_bh"] < 0.05).sum()),
        "luad_tme_core_adj_bh5": int((d2_df["p_adj_bh"] < 0.05).sum()),
        "luad_tme_sign_agreement_n": int(d2_df["same_sign_after_adjustment"].sum()),
        "luad_tme_sign_agreement_denominator": len(d2_df),
        "luad_tme_unadj_vs_adj_rho": round(float(stats.spearmanr(d2_df["diff"], d2_df["adj_diff"]).statistic), 4),
        "frozen_ref_bladder_rho": round(rho_froz_bl, 4),
        "frozen_ref_single_sample_max_diff": invariance_max_diff,
        "ligand_balanced_B_vs_A_sample_rho": round(rho_sample_BA, 4),
        "ligand_balanced_Zbal_vs_Z_sample_rho": round(rho_sample_ZZ, 4),
        "ligand_balanced_Zbal_vs_Z_diff_rho": round(rho_diff_ZZ, 4),
        "bladder_sign_flip": sign_flip_summary,
        "surgical_luca_explant_patients": int(len(exp_meta)),
        "surgical_luca_depth_tumor_mean": round(float(np.mean([(qh_exp_all[f"{p}_T"] > 0).sum() for p in exp_meta["patient"]])), 1),
        "surgical_luca_depth_normal_mean": round(float(np.mean([(qh_exp_all[f"{p}_AN"] > 0).sum() for p in exp_meta["patient"]])), 1),
    }
    (res / "wave1_verified_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")
    print("Analysis complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
