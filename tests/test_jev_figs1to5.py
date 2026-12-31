"""Offline consistency tests for the deposited JEV v7 tables and vector plates."""

from itertools import product
from pathlib import Path
import runpy

import fitz
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures" / "wave1"


def legacy(stem):
    return pd.read_csv(RES / f"{stem}.csv", float_precision="round_trip")


def table(stem):
    return legacy("jev_v7_" + stem)


def close(a, b, tol=1e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def bh(p):
    """Independent BH step-up, including ties, in original order."""
    order = np.argsort(p)
    scaled = np.asarray(p)[order] * len(p) / np.arange(1, len(p) + 1)
    return np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])[np.argsort(order)]


def test_zoom_raw_scores_reproduce_frozen_effects():
    z = table("fig2B_bladder_zoom_Z")
    old = legacy("bladder_exact_z_categories").set_index("recipient_id")
    assert len(z) == 144 and set(z.tag) == set("①②③④")
    for name, d in z.groupby("cell_type"):
        assert d["sample"].nunique() == 36
        g = d.groupby(["line", "compartment"]).Z
        assert len(g) == 12 and g.size().eq(3).all()
        means = g.mean().unstack()
        for a in ["EV", "cell"]:
            close(d[a + "_line_mean"], d.line.map(means[a]))
        dz = (means.EV - means.cell).mean()
        sd = np.sqrt(g.var(ddof=1).mean())
        orig = old.loc[name]
        assert abs(dz / sd - orig.scaled_effect) < 1e-12
        for key, val in [
            ("delta_Z", dz),
            ("pooled_SD", sd),
            ("delta", dz / sd),
            ("q", orig.p_adjusted),
        ]:
            close(d[key], val)


def test_precision_and_calibration():
    d = table("figS1_replicate_precision_ecdf").set_index("cell_type")
    assert d.index.nunique() == len(d) == 656
    close(d.pooled_SD, np.hypot(d.EV_SD, d.cell_SD) / np.sqrt(2))
    for name in ["EV", "cell", "pooled"]:
        close(d[name + "_SD"].rank(pct=True, method="max"), d[name + "_ecdf"])
    close(d.pooled_SD.median(), 0.48497555485657)
    z = table("fig2C_line_contrasts").set_index("cell_type").loc[d.index]
    close(z.mean(axis=1), d.delta_Z)
    assert (z.gt(0).all(axis=1) | z.lt(0).all(axis=1)).sum() == 420
    close(
        np.median(z.corr(method="spearman").values[np.triu_indices(6, 1)]),
        0.8249012326471691,
    )
    corr = table("figS1_rank_correlations")[["A", "Z", "S"]]
    close(corr.median().round(2), [0.94, -0.55, -0.24])
    f = table("figS1_portability")
    close(f.native.corr(f.frozen, method="spearman"), 0.9404, 0.00005)
    assert (f.native * f.frozen > 0).sum() == 601


def test_lineage_families_centering_and_exact_sign_flips():
    summary = table("fig2D_bladder_lineage_inference")
    units = table("fig2D_bladder_lineage_line_means")
    assert len(summary) == 32
    for (cohort, test), g in summary.groupby(["cohort", "comparison"]):
        assert len(g) == g.lineage.nunique() == 8 and g.n_types.sum() == 656
        n = 6 if cohort == "Bladder" else 3
        assert g.n.eq(n).all() and g.df.eq(n - 1).all() and g.n_flips.eq(2**n).all()
        u = units[units.cohort == cohort]

        def matrix(method):
            return u[u.comparison == method].pivot(
                index="unit_id", columns="lineage", values="line_mean"
            )[g.lineage]

        means = matrix(test)
        if test == "centered":
            close(means.values @ g.n_types.values / 656, 0)
            original = matrix("zero")
            close(means, original.sub(original.values @ g.n_types.values / 656, axis=0))
        close(g["mean"], means.mean())
        close(g.positive, (means > 0).sum())
        t, p = stats.ttest_1samp(means, 0)
        close(g.t, t)
        close(g.p, p)
        close(g.q, bh(p))
        half = stats.t.ppf(0.975, n - 1) * means.sem()
        close(g.low, means.mean() - half)
        close(g.high, means.mean() + half)
        flips = np.array(list(product([-1, 1], repeat=n)))
        exact = (abs(flips @ means.values) >= abs(means.sum().values) - 1e-11).mean(0)
        close(g.flip_p, exact)
        close(g.flip_q, bh(exact))
        if cohort == "Bladder" and test == "zero":
            assert (g.q < 0.05).sum() == 7
            close(g.flip_p, 2 / 64)
            close(
                g.loc[g.lineage == "Neural and glial cells", "q"], 0.07024146277496747
            )


def test_local_family_and_signed_decomposition():
    local = table("fig2F_bladder_local_14groups").set_index("group_id")
    assert len(local) == 14 and (local.q < 0.05).sum() == 11
    close(local.q, bh(local.p))
    close(local.delta, local.delta_Z / local.pooled_SD)
    close(local.p, 2 * stats.t.sf(abs(local.t), 5))
    assert local.unanimous.equals(local.positive_lines.isin([0, 6]))
    d = table("fig4E_bladder_drilldown_pairs")
    assert set(d.cell_type) == {"T cell", "endothelial cell of lymphatic vessel"}
    source = legacy("DataS5_ligand_contributions").set_index(["group_id", "pair"])
    for name, g in d.groupby("group_id"):
        assert len(g) == g.interaction_id.nunique() == 455
        assert g.c_hp.abs().is_monotonic_decreasing
        assert abs(g.c_hp.sum() - local.loc[name, "delta_Z"]) < 1e-12
        close(g.delta_Z, local.loc[name, "delta_Z"])
        close(g.net_pct, 100 * g.c_hp / g.delta_Z)
        close(g.signed_gross_pct, 100 * g.c_hp / g.c_hp.abs().sum())
        close(g.signed_gross_pct.abs().sum(), 100)
        close(g.net_pct.sum(), 100)
        assert g[["EV_runs", "cell_runs"]].isin(range(19)).all().all()
        ref = source.loc[name].loc[g.interaction_id]
        close(g.c_hp, ref.contribution_Z)
        assert list(g.sender_subunits) == list(ref.ligand_subunits)
        assert list(g.receptor_subunits) == list(ref.receptor_subunits)
        assert (
            g.loc[g.interaction_id == "CXCL8_CXCR1", "sender_subunits"].item()
            == "CXCL1"
        )


def test_coverage_coordinates_and_sign_transitions():
    d = table("fig3_cross_cohort_coords")
    s = table("fig3_cross_cohort_summary")
    assert len(d) == 9 * 656 and len(s) == 9 * 9
    modes = ["Full", "Pairwise shared", "3-way shared"]
    for name, n, expected in [
        ("Bladder–CRC", 168, [579, 624, 475]),
        ("Bladder–AML", 38, [375, 403, 436]),
        ("CRC–AML", 32, [402, 585, 585]),
    ]:
        paired = d[d.comparison == name]
        full = paired[paired.coverage == "Full"].set_index("cell_type")
        for mode, count in zip(modes, expected):
            z = paired[paired.coverage == mode].set_index("cell_type")
            assert len(z) == z.index.nunique() == 656
            if mode != "Full":
                assert (
                    z[["x_pairs", "y_pairs"]]
                    .eq(n if mode == modes[1] else 27)
                    .all()
                    .all()
                )
            rows = s[(s.comparison == name) & (s.coverage == mode)].set_index("lineage")
            assert rows.loc["All", "same_sign"] == count
            for line, r in rows.iterrows():
                g = z if line == "All" else z[z.lineage == line]
                close(r.delta_rho, stats.spearmanr(g.x_delta, g.y_delta).statistic)
                close(r.delta_r, stats.pearsonr(g.x_delta, g.y_delta)[0])
                close(
                    r.delta_Z_rho, stats.spearmanr(g.x_delta_Z, g.y_delta_Z).statistic
                )
                close(r.delta_Z_r, stats.pearsonr(g.x_delta_Z, g.y_delta_Z)[0])
                close(r.x_median_delta, g.x_delta.median())
                close(r.y_median_delta, g.y_delta.median())
                assert r.pp + r.nn + r.pn + r["np"] == r.n == len(g)
                assert r.same_sign == r.pp + r.nn == (g.x_delta * g.y_delta > 0).sum()
                for a in "xy":
                    assert (
                        r[a + "_changed_from_full"]
                        == (g[a + "_delta"] * full.loc[g.index, a + "_delta"] < 0).sum()
                    )
    tn = s[s.lineage == "T and NK cells"].set_index(["comparison", "coverage"])
    assert tn.loc[("CRC–AML", "Pairwise shared"), "x_changed_from_full"] == 49
    assert tn.loc[("Bladder–AML", "Full"), "discordant"] == 59


def test_depth_and_union_counts():
    d = table("fig4A_bladder_depth_and_overlaps")
    assert len(d) == 36 and d.groupby(["line", "compartment"]).size().eq(3).all()
    for key, expected in [
        ("pre", [178, 3732, 2706]),
        ("post", [109, 3383, 2685]),
        ("ligands", [18, 76, 18]),
    ]:
        for part, count in zip(["EV_only", "shared", "cell_only"], expected):
            assert d[key + "_arm_" + part].eq(count).all()
        for scope in ["arm", "triplicate"]:
            prefix = key + "_" + scope + "_"
            for a in ["EV", "cell"]:
                assert (
                    d[prefix + a + "_union"]
                    == d[prefix + a + "_only"] + d[prefix + "shared"]
                ).all()
    old = (
        legacy("TableS7_depth_per_sample")
        .query("dataset=='bladder'")
        .set_index("sample")
        .loc[d["sample"]]
    )
    close(d.pre, old.n_pre_bovine_mask)
    close(d.post, old.n)


def test_randomization_and_breadth():
    d = table("fig4B_randomization_summary")
    raw = pd.read_csv(RES / "mapping_null_draws.csv.gz")
    assert d.null.nunique() == 3 and d.n_draws.eq(499).all()
    for r in d.itertuples():
        z = raw[(raw.analysis == r.analysis) & (raw.null == r.null)][r.metric]
        close(
            [r.null_q025, r.null_median, r.null_q975],
            np.quantile(z, [0.025, 0.5, 0.975]),
        )
        close((1 + (z >= r.observed).sum()) / 500, r.upper_tail)
    d = table("fig4D_ligand_shares_global_local")
    lig = d[d.kind == "ligand"].set_index(["scope", "feature"])
    assert tuple(lig.loc[("global", "MIF"), ["EV_runs", "cell_runs"]]) == (0, 18)
    close(lig.loc[("global", "MIF"), "max_share_pct"], 20.226634, 1e-6)
    close(lig.loc[("local", "HLA-E"), "max_share_pct"], 11.031708, 1e-6)
    for scope, med in [("global", 6.17845), ("local", 4.476197)]:
        close(lig.loc[scope].median_target_max_pct, med, 0.000001)
        pairs = d[(d.kind == "pair") & (d.scope == scope)]
        close(
            lig.loc[scope].max_single_pair_pct,
            pairs.groupby("sender_subunits")
            .max_share_pct.max()
            .loc[lig.loc[scope].index],
        )


def test_upstream_species_and_orthologs():
    b = table("fig5_lourenco_bovine_runs")
    assert len(b) == 36 and b.master_rows.eq(105).all()
    close(b.groupby("compartment").positive_high.mean(), [98 + 1 / 6, 24 + 4 / 9])
    h = table("figS3_heck_bovine_peptides")
    assert len(h) == 18 and h.arm_unflagged_cattle_only.eq(0).all()
    for arm, total, lo, hi in [("EV", 787, 204, 445), ("cell", 160, 50, 102)]:
        g = h[h.arm == arm]
        assert g.groupby("line").size().eq(3).all()
        assert g.arm_cattle_only.eq(total).all()
        assert (g.run_high_cattle_only.min(), g.run_high_cattle_only.max()) == (lo, hi)
    assert h[h.arm == "EV"].arm_unflagged_shared.eq(8547).all()
    d = table("fig5_morales_37ligands")
    assert d.groupby("line").gene.nunique().tolist() == [37] * 15
    assert d.status.value_counts().to_dict() == {
        "both": 477,
        "bovine_only": 76,
        "human_only": 2,
    }
    assert ((d.human_iBAQ > 0) & (d.bovine_iBAQ > 0)).equals(d.status.eq("both"))
    e = table("figS3_explant_32orthologs").set_index("gene")
    old = (
        legacy("explant_bovine_ligand_ranks")
        .query("bovine")
        .set_index("gene")
        .loc[e.index]
    )
    assert len(e) == 32
    close(e.tumor_mean_rank, old.explant_mean_rank)
    close(e.adj_normal_mean_rank, old.explant_adj_normal_mean_rank)
    close(
        e[["tumor_detected", "adj_normal_detected"]],
        old[["tumor_detected", "adj_normal_detected"]],
    )


def test_four_discrete_policies():
    p = table("fig5_bovine_evidence_and_policies")
    close(p.bladder_BH_hits, [458, 486, 500, 478])
    close(p.bladder_pairs, [638, 476, 462, 455])
    close(p.heck_pairs, [379, 277, 271, 266])
    close(
        p.bladder_heck_scaled_rho,
        [0.828772649328501, 0.7460437373379276, 0.759632824342465, 0.7693069239591277],
    )
    close(
        p.hoshino_core10_adj_delta_Z,
        [2.6958799076225373, 2.973571554156563, 2.9476654028025657, 2.753504955332627],
    )
    assert p.hoshino_solid_lines.eq(52).all() and p.hoshino_controls.eq(11).all()
    audit = table("fig5_solid_mask_audit")
    assert (
        len(audit) == 642
        and (audit.decision == "masked").sum() == p.hoshino_mask_n.iloc[2]
    )
    assert audit.decision.eq("rescued").equals(
        audit.tier.eq("Tier2_membrane_coreEV") & audit.mean_log1p_per_10k.ge(0.1)
    )


def test_heck_cache_without_raw_files(monkeypatch, tmp_path):
    monkeypatch.setenv("EV_HECK_PEPTIDE_DIR", str(tmp_path))
    ns = runpy.run_path(str(ROOT / "scripts/07_jev_figs1to5_analyses.py"))
    assert ns["heck"](None) == {
        "heck_EV_cattle_only": 787,
        "heck_cell_cattle_only": 160,
    }


@pytest.mark.parametrize(
    "stem,max_height",
    [
        ("fig1_workflow", 5.4),
        ("fig1_workflow_notcell", 5.4),
        ("fig2_paired_divergence", 7.5),
        ("fig3_cross_cohort_conservation", 5.8),
        ("fig4_robustness_and_drilldown", 7.5),
        ("fig5_confounders_and_bovine", 6.3),
        ("figS1_precision_and_calibration", 3.5),
        ("figS2_colorectal_and_matched_pairs", 6.1),
        ("figS3_bovine_peptides_and_explants", 4.7),
    ],
)
def test_vector_plates_and_print_size(stem, max_height):
    pdf = FIG / (stem + ".pdf")
    png = pdf.with_suffix(".png")
    for f in [pdf, png]:
        assert f.stat().st_size > 10000
        assert f.read_bytes() == (ROOT.parent / "figures/wave1" / f.name).read_bytes()
    with fitz.open(pdf) as doc:
        assert len(doc) == 1
        page = doc[0]
        assert not page.get_images()
        assert (
            7.4 <= page.rect.width / 72 <= 7.5 and page.rect.height / 72 <= max_height
        )
        spans = [
            s
            for block in page.get_text("dict")["blocks"]
            for line in block["lines"]
            for s in line["spans"]
        ]
        assert min(s["size"] for s in spans) * 6.175 * 72 / page.rect.width >= 6.8
        assert all(page.rect.contains(fitz.Rect(s["bbox"])) for s in spans)
        with Image.open(png) as im:
            close(im.info["dpi"], [300, 300], 0.1)
            close(im.size, np.array([page.rect.width, page.rect.height]) * 300 / 72, 1)
            im.verify()
