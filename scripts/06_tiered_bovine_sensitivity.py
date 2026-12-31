#!/usr/bin/env python3
"""Compute the supplemental serum-mask sensitivity from the deposited cohort definitions.

Run from code-deposit with the same EV_DATA_DIR, EV_REFERENCE_DIR and EV_TCELL_DIR
as scripts/02_analyze.py. Data S3 and the permutation draws are read from results/.
Only the five supplemental CSVs and the supplemental PDF/PNG are written.
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    for library in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ[f"{library}_NUM_THREADS"] = "1"
    os.environ["MPLCONFIGDIR"] = "/tmp/ev-mpl"

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evtropism as et
from src.paths import ProjectPaths
from src.report_utils import bh_preserve_family, checked_ols_group_contrast, tcell_conditions

CDC = "conventional dendritic cell"
T_NK = "T and NK cells"


def without_genes(sender, excluded):
    return sender.drop(index=sender.index.intersection(excluded))


def docking_targets(pairs):
    subunits = pairs.ev_side.str.split("+", regex=False).map(set)
    lfa = subunits.map(lambda s: s == {"ITGAL", "ITGB2"}) & pairs.recipient_side.eq("ICAM1")
    cd4 = subunits.map(lambda s: "CD4" in s)
    return lfa.to_numpy(), cd4.to_numpy()


def availability_inputs(sender, ref, groups, lr, mode, partition):
    """Max-scale before any atlas reduction. Check both endpoints against rebuilt group scores."""
    left, raw, pairs = et.build_nonneg(sender, ref, lr, mode)
    right = raw / np.maximum(raw.max(axis=0), 1e-12)
    tiers = et.bovine_sender_pair_tiers(pairs, partition)
    genes = set(partition.gene_symbol)
    tier1 = set(partition.loc[partition.tier.eq("Tier1_soluble"), "gene_symbol"])
    for g1, g2, excluded in [(0, 0, set()), (1, 0, tier1), (1, 1, genes)]:
        actual = et.compute_tiered_gamma_availability(left, right, tiers, g1, g2)
        expected, retained = et.score_groups(without_genes(sender, excluded), ref, lr, "A", mode)
        keep = et.tiered_pair_weights(tiers, g1, g2) > 0
        pd.testing.assert_frame_equal(pairs[keep].reset_index(drop=True), retained)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)
    # A is linear in recipient availability, so group averaging commutes with scoring.
    by_type = pd.DataFrame(right, index=ref.columns).groupby(groups.cell_type).mean()
    return pd.DataFrame(left, index=sender.columns), by_type, pairs, tiers


def gamma_sweep(bladder, meta, joint, activated, resting, ref, groups, lr, partition):
    left, right, _, bt = availability_inputs(bladder, ref, groups, lr, "signal", partition)
    by_line = left.groupby([meta.line, meta.compartment]).mean()
    delta = (by_line.xs("EV", level="compartment") - by_line.xs("cell", level="compartment")).mean()
    tnk = right.index.map(et.lineage) == T_NK
    assert len(right) == 656 and tnk.sum() == 77
    bl = delta.to_numpy()[None, :]
    br = right.to_numpy()
    baseline = et.compute_tiered_gamma_availability(bl, br, bt, 0, 0).ravel()

    hl, hr, pairs, ht = availability_inputs(joint, ref, groups, lr, "dock", partition)
    sender = np.stack([hl.loc[activated].mean(), hl.loc[resting].mean()])
    recipient = hr.loc[[CDC]].to_numpy()
    lfa, cd4 = docking_targets(pairs)
    assert lfa.sum() == 1 and cd4.sum() == 13
    slot_delta = (sender[0] - sender[1]) * recipient[0]

    rows = []
    for gamma in np.linspace(0, 1, 101):
        for label, g1, g2 in [
            ("joint", gamma, gamma), ("tier1_masked_tier2_swept", 1., gamma),
            ("tier2_preserved_tier1_swept", gamma, 0.),
            ("tier1_preserved_tier2_swept", 0., gamma),  # True Tier-2-only curve for panel A.
        ]:
            shift = et.compute_tiered_gamma_availability(bl, br, bt, g1, g2).ravel()
            at, nt = et.compute_tiered_gamma_availability(sender, recipient, ht, g1, g2).ravel()
            weights = et.tiered_pair_weights(ht, g1, g2)
            parts = slot_delta * weights / weights.sum()
            np.testing.assert_allclose(parts.sum(), at - nt, rtol=0, atol=1e-14)
            rows.append(dict(
                slice=label, gamma=gamma, gamma_t1=g1, gamma_t2=g2,
                bladder_weight_sum=et.tiered_pair_weights(bt, g1, g2).sum(),
                bladder_recipients=len(shift), bladder_rho_vs_unmasked=stats.spearmanr(shift, baseline).statistic,
                bladder_sign_flips=int((np.sign(shift) != np.sign(baseline)).sum()),
                bladder_T_NK_median_delta_A=np.median(shift[tnk]), hu_weight_sum=weights.sum(),
                hu_activated_A=at, hu_resting_A=nt, hu_activated_resting_A_ratio=at / nt,
                hu_delta_A_x1000=1000 * (at - nt), hu_lfa1_icam1_delta_A_x1000=1000 * parts[lfa].sum(),
                hu_cd4_delta_A_x1000=1000 * parts[cd4].sum(),
            ))
    return pd.DataFrame(rows)


def hu_native(joint, raw_depth, ref, groups, lr, solid_lines, activated, resting):
    left, right, pairs = et.build(joint, ref, lr, "dock")
    lz, rz = et.zs(left), et.zs(right)
    z, _ = et.exact_z(lz, rz)
    scores = et.to_categories(pd.DataFrame(z, index=joint.columns, columns=ref.columns), groups)
    seven = scores.loc[activated + resting]
    solid = scores.loc[solid_lines.index].groupby(solid_lines).mean()
    assert len(solid) == 52 and len(scores.columns) == 656
    between_p = stats.ttest_ind(seven, solid, equal_var=False).pvalue
    activation_p = stats.ttest_ind(scores.loc[activated], scores.loc[resting], equal_var=False).pvalue
    ct = scores.columns.get_loc(CDC)
    at, nt = scores.loc[activated, CDC], scores.loc[resting, CDC]
    delta = at.mean() - nt.mean()
    beta, _, p = checked_ols_group_contrast(at.to_frame(), raw_depth[activated], nt.to_frame(), raw_depth[resting])

    # Z standardizes each column over all senders or all atlas groups. Each
    # omission then re-centers rows over its own retained pairs in exact_z.
    ia = joint.columns.get_indexer(activated)
    ir = joint.columns.get_indexer(resting)
    ic = np.flatnonzero(groups.loc[ref.columns, "cell_type"].eq(CDC))
    parts = et.z_contributions(lz, rz)
    contribution = parts(ia, ic).mean(axis=(0, 1)) - parts(ir, ic).mean(axis=(0, 1))
    np.testing.assert_allclose(contribution.sum(), delta, rtol=0, atol=2e-13)
    row = dict(hu_dock_pairs=len(pairs), hu_seven_Z=seven[CDC].mean(), hu_solid52_Z=solid[CDC].mean(),
               hu_seven_minus_solid52_Z=seven[CDC].mean() - solid[CDC].mean(),
               hu_seven_vs_solid52_p=between_p[ct], hu_seven_vs_solid52_q=bh_preserve_family(between_p)[ct],
               hu_activated_Z=at.mean(), hu_resting_Z=nt.mean(), hu_delta_Z=delta,
               hu_activation_p=activation_p[ct], hu_activation_q=bh_preserve_family(activation_p)[ct],
               hu_depth_adj_delta_Z=beta[0], hu_depth_adj_p=p[0])
    for target, cut in zip(("lfa1_icam1", "cd4"), docking_targets(pairs)):
        omitted, _ = et.exact_z(lz[:, ~cut], rz[ic][:, ~cut])
        row[f"hu_{target}_slots"] = int(cut.sum())
        row[f"hu_omit_{target}_delta_Z"] = omitted[ia].mean() - omitted[ir].mean()
        row[f"hu_additive_{target}_delta_Z"] = contribution[cut].sum()
    return row


def paired_native(bladder, mb, heck, mh, ref, groups, lr):
    def test(sender, meta):
        score, pairs = et.score_groups(sender, ref, lr, "Z")
        results = et.line_tests(et.to_categories(score, groups), meta).set_index("recipient_id")
        assert len(results) == 656 and results.status.eq("ok").all()
        return results, len(pairs)

    b, nb = test(bladder, mb)
    h, nh = test(heck, mh)
    pd.testing.assert_index_equal(b.index, h.index)
    tnk = b[b.lineage.eq(T_NK)]
    return dict(bladder_pairs=nb, heck_pairs=nh, bladder_BH_hits=int(b.p_adjusted.lt(.05).sum()),
                bladder_recipients=len(b), bladder_T_NK_median_scaled=tnk.scaled_effect.median(),
                bladder_T_NK_median_delta_Z=tnk.mean_EV_minus_cell.median(),
                bladder_heck_scaled_rho=stats.spearmanr(b.scaled_effect, h.scaled_effect).statistic)


def hoshino_native(sender, ref, groups, lr, solid_lines, controls, marker_scores):
    z, pairs = et.score_groups(sender, ref, lr, "Z")
    y = et.to_categories(z, groups)
    macrophages = [c for c in y if "macrophage" in c.lower() or c in ("microglial cell", "Kupffer cell")]
    endothelium = [c for c in y if "endothelial cell" in c.lower()]
    assert (len(macrophages), len(endothelium)) == (20, 33)
    contrast = (y[macrophages].mean(axis=1) - y[endothelium].mean(axis=1)).to_frame("contrast")
    tumor = contrast.loc[solid_lines.index].groupby(solid_lines).mean()
    row = dict(hoshino_pairs=len(pairs), hoshino_solid_lines=len(tumor), hoshino_controls=len(controls),
               hoshino_profiles=len(marker_scores), hoshino_core17_core10_r=marker_scores.corr().iat[0, 1])
    for name, score in marker_scores.items():
        cov = score.loc[solid_lines.index].groupby(solid_lines).mean()
        delta, _, p = checked_ols_group_contrast(tumor, cov, contrast.loc[controls], score.loc[controls])
        row[f"hoshino_{name}_adj_delta_Z"], row[f"hoshino_{name}_adj_p"] = delta[0], p[0]
    return row


def peptide_provenance(paths, info):
    """Count distinct workbook sequences and positive peptide areas against two fixed orthologs."""
    fasta = (paths.metadata_dir / "itgb2_orthologs.fasta").read_text()
    refs = {}
    for record in fasta.split(">")[1:]:
        header, *seq = record.splitlines()
        refs[header.split()[0]] = "".join(seq).replace("I", "L")
    # Protein and peptide rows use different column orders in the Unfiltered sheet.
    sheet = pd.read_excel(paths.hu_tcell_xlsx(), sheet_name="Unfiltered", header=None)
    proteins = sheet[0].notna()
    human_itgb2 = proteins & sheet[1].str.contains(r"OS=Homo sapiens .*\bGN=ITGB2\b", na=False)
    start, = sheet.index[human_itgb2]
    stop = sheet.index[(sheet.index > start) & proteins].min()
    table = sheet.iloc[start + 2:stop].copy()
    table.columns = sheet.iloc[start + 1]
    run_areas = {sheet.iloc[0, col]: sheet.iloc[1, col] for col in range(sheet.shape[1])
                 if sheet.iloc[0, col] in info["cols8"]}
    assert set(run_areas) == set(info["cols8"])
    peptides = pd.DataFrame({"sequence": table.Sequence.str.upper(), "PEP": pd.to_numeric(table.PEP)})
    for run, area in run_areas.items():
        peptides[run] = pd.to_numeric(table[area].replace("-", np.nan), errors="raise").fillna(0).gt(0)
    seq = peptides.sequence.str.replace("I", "L")
    assert seq.map(lambda s: s in refs["human"]).all()
    peptides["ortholog_match"] = np.where(seq.map(lambda s: s in refs["bovine"]), "bovine_shared", "human_specific")
    assert peptides.sequence.nunique() == 34
    rows = []
    for label, subset in [("all", peptides), *peptides.groupby("ortholog_match")]:
        for criterion, sample in [("all", subset), ("PEP_le_0.01", subset[subset.PEP.le(.01)])]:
            detected = sample.groupby("sequence")[info["cols8"]].any()
            counts = detected.sum()
            positive = counts[counts > 0].index
            rows.append(dict(ortholog_match=label, filter=criterion, distinct_peptides=len(detected),
                             n_positive_runs_8=len(positive), positive_runs_8="|".join(positive),
                             n_positive_runs_7=len(set(positive) & set(info["cols7"])),
                             **counts.to_dict(), peptide_sequences="|".join(detected.index)))
    return pd.DataFrame(rows)


def report_shuffle(paths, ref, groups):
    def unrestricted(draws):
        return draws[(draws["null"] == "unrestricted") & (draws.analysis == "bladder_own_interactions")]

    file = paths.results_dir / "mapping_null_draws.csv.gz"
    full = unrestricted(pd.read_csv(file)) if file.exists() else pd.DataFrame()
    if len(full) != 499:
        from src.controls import run_mapping_null
        _, draws = run_mapping_null(paths, ref, groups, n_draws=499)
        full = unrestricted(draws)
    assert len(full) == 499 and set(full.draw) == set(range(499))
    n_types = groups.cell_type.nunique()
    hits = full.n_significant_BH
    assert hits.between(0, n_types).all() and hits.mod(1).eq(0).all()
    median = int(hits.median())
    print(f"C223: {median}/{n_types} = {100 * median / n_types}% shifted (BH < 0.05), {len(full)} unrestricted shuffles.")


def verify_endpoints(result_dir, sweep, native):
    hard = native.set_index("policy").loc["full_642_excluded"]
    hu = pd.read_csv(result_dir / "tcell_dc_activation.csv").iloc[0]
    ab = pd.read_csv(result_dir / "tcell_dc_docking_sensitivity.csv").set_index("model")
    cross = pd.read_csv(result_dir / "cross_cohort_detection_controls.csv").set_index("control").loc["full"]
    joint = sweep[sweep.slice.eq("joint")].set_index("gamma")
    np.testing.assert_allclose(
        [hard.hu_seven_Z, hard.hu_solid52_Z, hard.hu_seven_vs_solid52_q, hard.hu_activation_q,
         joint.loc[1, "hu_activated_resting_A_ratio"], hard.hu_omit_cd4_delta_Z,
         hard.hu_depth_adj_delta_Z, hard.hu_depth_adj_p, hard.bladder_heck_scaled_rho],
        [hu.seven_run_Z, hu.solid_tumor_Z, hu.between_study_q, hu.q_BH_activation,
         hu.availability_ratio, ab.loc["omit CD4 docking slots", "delta_Z"],
         ab.loc["adjust for detected genes", "delta_Z"], ab.loc["adjust for detected genes", "p_raw"], cross.rho],
        rtol=0, atol=1e-12)
    assert (hard.bladder_pairs, hard.bladder_BH_hits) == (cross.bladder_slots, cross.bladder_BH)
    for policy, stem in [("full_642_excluded", "bladder_exact_z"), ("unmasked", "bladder_all_proteins")]:
        saved = pd.read_csv(result_dir / f"{stem}_categories.csv")
        row = native.set_index("policy").loc[policy]
        assert row.bladder_BH_hits == saved.p_adjusted.lt(.05).sum()
        np.testing.assert_allclose(row.bladder_T_NK_median_scaled,
                                   saved.loc[saved.lineage.eq(T_NK), "scaled_effect"].median(), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(native.hu_lfa1_icam1_slots, [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(native.hu_cd4_slots, [13] * 5)
    assert tuple(native.hu_dock_pairs.iloc[[0, 1, 3]]) == (750, 757, 1033)
    assert joint.loc[0, "bladder_sign_flips"] == 0 and joint.loc[1, "bladder_sign_flips"] == 11
    assert joint.loc[1, "hu_lfa1_icam1_delta_A_x1000"] == 0


def make_figure(curves, native, figure_dir):
    from src.figures_results import RC_STYLE, panel_tag
    import matplotlib.pyplot as plt

    with plt.rc_context({**RC_STYLE, "font.size": 9, "legend.fontsize": 9,
                         "axes.labelsize": 9.2, "xtick.labelsize": 9, "ytick.labelsize": 9}):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.14]})
        fig.subplots_adjust(left=.084, right=.976, bottom=.20, top=.71, wspace=.68)
        a, b, c = axes
        for ax, letter in zip(axes, "ABC"):
            panel_tag(ax, letter, x=-.25, y=1.43)
            ax.grid(axis="y", color="#DFE4E7", linewidth=.55)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, width=.6)
        for ax in (a, b):
            ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_xlim(-.035, 1.035)
        for key, label, color, style, marker, layer in [
            ("tier2_preserved_tier1_swept", "Tier 1 only", et.ORANGE, "--", "s", 3),
            ("tier1_preserved_tier2_swept", "Tier 2 only", et.TEAL, ":", "^", 2),
            ("joint", "Joint", et.NAVY, "-", "o", 2),
        ]:
            part = curves[curves.slice.eq(key)]
            a.plot(part.gamma, part.bladder_rho_vs_unmasked, style, label=label, color=color,
                   lw=1.3, marker=marker, ms=3.6, markevery=(12 if key == "joint" else 0, 25),
                   markerfacecolor="white", zorder=layer)
        a.set_xlabel("Mask strength (γ)")
        a.set_ylabel("Bladder ΔA rank correlation")
        part = curves[curves.slice.eq("tier1_masked_tier2_swept")]
        for key, label, color, style, marker in [
            ("hu_cd4_delta_A_x1000", "13 CD4 pairs", et.NAVY, "-", "o"),
            ("hu_lfa1_icam1_delta_A_x1000", "LFA-1–ICAM1", et.ORANGE, "--", "s"),
        ]:
            b.plot(part.gamma, part[key], style, label=label, color=color, marker=marker, ms=3.6,
                   markevery=25, lw=1.3, markerfacecolor="white")
        b.set_xlabel("Tier 2 mask strength (γ₂)")
        b.set_ylabel("Hu cDC contribution to 10³ ΔA")
        labels = {"full_642_excluded": "Full 642", "restore_ITGB2": "Restore\nITGB2",
                  "donor_aware": "Donor-aware", "tier1_only_excluded": "Tier 1 only",
                  "unmasked": "Unmasked"}
        plotted = native.set_index("policy").loc[list(labels)]
        policy_positions = np.arange(len(plotted))
        for offset, field, label, color, marker in [
            (-.18, "hu_delta_Z", "Full", et.NAVY, "o"),
            (0, "hu_omit_lfa1_icam1_delta_Z", "Omit LFA-1–ICAM1", et.ORANGE, "s"),
            (.18, "hu_omit_cd4_delta_Z", "Omit 13 CD4 pairs", et.TEAL, "^"),
        ]:
            c.plot(plotted[field], policy_positions + offset, linestyle="none", marker=marker, ms=4.7,
                   color=color, label=label)
        c.set_yticks(policy_positions, list(labels.values()))
        c.set_ylim(len(plotted) - .5, -.5)
        c.set_xlim(0, 8)
        c.set_xticks([0, 2, 4, 6, 8])
        c.grid(axis="y", visible=False)
        c.grid(axis="x", color="#DFE4E7", linewidth=.55)
        c.set_xlabel("Hu cDC activation ΔZ")
        for ax in axes:
            ax.legend(loc="upper left", bbox_to_anchor=(-.02, 1.38), borderaxespad=0,
                      frameon=False, handlelength=1.9, handletextpad=.55, labelspacing=.25)
        out = figure_dir / "wave1"
        (out / "png").mkdir(parents=True, exist_ok=True)
        stem = "figS_tiered_bovine_sensitivity"
        fig.savefig(out / (stem + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / "png" / (stem + ".png"), dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    paths = ProjectPaths.from_env(data_dir=args.data_dir)
    ref, groups = et.reference(paths)
    lr = et.load_pairs(paths)
    partition = et.partition_bovine_reference(paths, lr)
    full = set(partition.gene_symbol)
    tier1 = set(partition.loc[partition.tier.eq("Tier1_soluble"), "gene_symbol"])
    overlap = set(partition.loc[partition.is_core_ev_17, "gene_symbol"])
    assert len(full) == 642 and full == et.bovine_set(paths)
    assert overlap == {"CD9", "CD63", "SDCBP", "FLOT1", "FLOT2", "HSP90AB1", "MSN"}
    assert "ITGB2" in full - tier1
    report_shuffle(paths, ref, groups)

    bladder, mb, _ = et.load_lourenco_bladder(paths, exclude_bovine=False)
    heck, mh, _ = et.load_heck_colorectal(paths, exclude_bovine=False)
    hoshino, _ = et.load_hoshino_cell_lines(paths)
    hu, info = et.load_hu_tcell_ev(paths)
    joint = pd.concat([hoshino, hu], axis=1).fillna(0)
    activated, resting = tcell_conditions(info["cols7"], expected_at=3, expected_nt=4)
    depth = hu.gt(0).sum()
    ann = pd.read_csv(paths.hoshino_sender_annotation()).set_index("deposit_label")
    solid = ann.loc[ann["class"].eq("tumor") & ann.confidence.isin(["high", "medium"])
                    & ann.tissue_of_origin.ne("blood")]
    solid_lines = solid.loc[solid.index.intersection(hoshino.columns), "cell_line"]
    controls = runpy.run_path(str(Path(__file__).with_name("02_analyze.py")))["NOR11"]
    assert (len(solid_lines), solid_lines.nunique(), len(controls), joint.shape[1]) == (55, 52, 11, 116)
    core = hoshino.loc[et.CORE_EV_MARKERS]
    markers = pd.DataFrame({"core17": core.mean(), "core10": core.drop(index=list(overlap)).mean()})
    assert markers.shape == (108, 2)
    primary_core = pd.read_csv(paths.results_dir / "hoshino_108_core_depth.csv").set_index("cell_line")
    np.testing.assert_allclose(markers.core17.loc[primary_core.index], primary_core.core_ev_mean_rank,
                               rtol=0, atol=1e-14)

    curves = gamma_sweep(bladder, mb, joint, activated, resting, ref, groups, lr, partition)
    sweep = curves[curves.gamma.isin([0, .25, .5, .75, 1])].sort_values(["slice", "gamma"])
    assert sweep.groupby("slice").size().tolist() == [5] * 4
    rows = []
    for policy, mask in [("full_642_excluded", full), ("restore_ITGB2", full - {"ITGB2"}),
                         ("tier1_only_excluded", tier1), ("unmasked", set())]:
        print(f"Scoring {policy}", flush=True)
        rows.append(dict(policy=policy, excluded_symbols=len(mask),
                         **hu_native(without_genes(joint, mask), depth, ref, groups, lr, solid_lines, activated, resting),
                         **paired_native(without_genes(bladder, mask), mb, without_genes(heck, mask), mh, ref, groups, lr),
                         **hoshino_native(without_genes(hoshino, mask), ref, groups, lr, solid_lines, controls, markers)))
    masks, decisions = {}, []
    for donor in ("T cell", "urothelial cell", "hepatocyte"):
        masks[donor], audit = et.donor_aware_bovine_mask(donor, ref, partition)
        all_tiers, _ = et.donor_aware_bovine_mask(donor, ref, partition, rescue_tiers=None)
        audit["all_tiers_decision"] = np.where(audit.gene_symbol.isin(all_tiers), "masked", "rescued")
        decisions.append(audit)
    assert "ITGB2" not in masks["T cell"]
    assert {"F2", "C3", "VTN", "COMP", "THBS1", "FN1"} <= masks["T cell"]
    # Hold the feature-selection rule common to both sides of each comparison:
    # Hu and its joint solid reference, or bladder and its Heck comparator.
    # Hoshino alone has mixed donors and no single donor-aware mask.
    rows.append(dict(policy="donor_aware",
                     **hu_native(without_genes(joint, masks["T cell"]), depth, ref, groups, lr,
                                 solid_lines, activated, resting),
                     **paired_native(without_genes(bladder, masks["urothelial cell"]), mb,
                                     without_genes(heck, masks["urothelial cell"]), mh, ref, groups, lr)))
    native = pd.DataFrame(rows)
    for col in ("excluded_symbols", "hoshino_pairs", "hoshino_solid_lines", "hoshino_controls", "hoshino_profiles"):
        native[col] = native[col].astype("Int64")
    provenance = peptide_provenance(paths, info)
    verify_endpoints(paths.results_dir, sweep, native)
    for name, data in [("tiered_bovine_partition", partition), ("tiered_bovine_gamma_sweep", sweep),
                       ("tiered_bovine_native_Z_sensitivity", native), ("hu_itgb2_peptide_provenance", provenance),
                       ("donor_aware_bovine_rescued_genes", pd.concat(decisions, ignore_index=True))]:
        data.to_csv(paths.results_dir / (name + ".csv"), index=False)
    make_figure(curves, native, paths.figures_dir)


if __name__ == "__main__":
    main()
