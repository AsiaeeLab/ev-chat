"""Compare interaction eligibility, detection and calibration in the paired cohorts."""
import numpy as np
import pandas as pd
from scipy import stats

from . import controls as ctl
from . import evtropism as et
from .report_utils import bh_preserve_family

KEY = ["pair", "class", "ev_side", "recipient_side"]


def docking_summary(qb, mb, ref_h, gm_h, lr_all, lr_memb, lr_memb_rec):
    """Test both scores on identical slots for each EV-side restriction and direction."""
    dock_rows = []
    for restr, mode, lrs, ev_mol in [
        ("None", "signal", lr_all, "Ligand"),
        ("None", "dock", lr_all, "Receptor"),
        ("Membrane-anchored", "signal", lr_memb, "Ligand"),
        ("Membrane-anchored", "dock", lr_memb_rec, "Receptor"),
    ]:
        z_pairs = None
        for score in ("Z", "S"):
            M_grp, pairs = et.score_groups(qb, ref_h, lrs, score, mode=mode)
            if score == "Z":
                z_pairs = pairs
            elif not z_pairs.equals(pairs):
                raise ValueError(f"Different Z/S interaction sets for {mode}, {restr}")
            t = et.line_tests(et.to_categories(M_grp, gm_h), mb, f"dock_control_{mode}_{restr}_{score}")
            dock_rows.append({
                "restriction": restr, "ev_side_molecule": ev_mol, "mode": mode, "score": score,
                "interactions": len(pairs), "categories_tested": len(t), "categories_bh5": int((t["p_adjusted"] < 0.05).sum()),
                "median_abs_delta": t["scaled_effect"].abs().median(),
                "median_T_NK_delta": t.loc[t["lineage"] == "T and NK cells", "scaled_effect"].median(),
            })
    return pd.DataFrame(dock_rows)


def ligand_shares(data):
    """Largest within-recipient share across bladder groups, under both denominators."""
    ligand = data.groupby(["group_id", "ligand_subunits"]).contribution_Z.sum()
    abs_ligand = ligand.abs()
    ligand_pct = 100 * abs_ligand / abs_ligand.groupby(level=0).transform("sum")
    abs_slot = data.contribution_Z.abs()
    slot_pct = 100 * abs_slot / abs_slot.groupby(data.group_id).transform("sum")
    return pd.DataFrame({
        "Max_Share_Pct": ligand_pct.groupby(level=1).max(),
        "Max_Single_Slot_Pct": slot_pct.groupby(data.ligand_subunits).max(),
        "Mean_Contrib_Z": ligand.groupby(level=1).mean(),
    }).sort_values("Max_Share_Pct", ascending=False).reset_index()


def paired_checks(bound_genes, res, qb, mb, qc, mc, aml, ref, gm, lr, membrane, frozen,
                  relaxed, strict, n_draws):
    def score(q, pairs):
        z, used = et.score_groups(q, ref, pairs, "Z")
        return et.to_categories(z, gm), used

    def summarize(y, meta, label):
        return et.line_tests(y, meta, label).set_index("recipient_id")

    def common_stats(a, b):
        x, y = a.scaled_effect.align(b.scaled_effect, join="inner")
        if len(x) != len(a) or len(x) != len(b):
            raise ValueError("Different recipient families")
        return {"n_recipients": len(x), "rho": stats.spearmanr(x, y).statistic,
                "same_sign": int((np.sign(x) == np.sign(y)).sum()),
                "bladder_BH": int((a.p_adjusted < .05).sum()), "colorectal_BH": int((b.p_adjusted < .05).sum())}

    _, pb = score(qb, lr)
    _, pc = score(qc, lr)
    _, pa = score(aml, lr)
    shared = set(pb.pair) & set(pc.pair)
    common3 = pb.merge(pc[KEY], on=KEY, validate="one_to_one").merge(pa[KEY], on=KEY, validate="one_to_one")
    common3.to_csv(res / "common_three_cohort_slots.csv", index=False)

    cross_rows = []
    for label, pairs, binary in [
        ("full", lr, False), ("shared", lr[lr.interaction_name.isin(shared)], False),
        ("nonshared", lr[~lr.interaction_name.isin(shared)], False), ("detection_only", lr, True)
    ]:
        out = []
        counts = []
        for q, m in [(qb, mb), (qc, mc)]:
            y, used = score(q.gt(0).astype(float) if binary else q, pairs)
            out.append(summarize(y, m, label))
            counts.append(len(used))
        cross_rows.append(dict(control=label, bladder_slots=counts[0], colorectal_slots=counts[1],
                               **common_stats(*out)))
    pd.DataFrame(cross_rows).to_csv(res / "cross_cohort_detection_controls.csv", index=False)

    rows = []
    for label, pairs in [("full", lr), ("three_cohort_intersection", lr[lr.interaction_name.isin(common3.pair)])]:
        for name, q, m in [("bladder", qb, mb), ("colorectal", qc, mc), ("AML", aml, None)]:
            y, used = score(q, pairs)
            if label != "full":
                assert set(map(tuple, used[KEY].values)) == set(map(tuple, common3[KEY].values))
            if m is None:
                ev = y.loc[[f"G3_EV_{i}" for i in (1, 2, 3)]].to_numpy()
                ce = y.loc[[f"G2_Cells_{i}" for i in (1, 2, 3)]].to_numpy()
                pooled = np.sqrt((ev.var(0, ddof=1) + ce.var(0, ddof=1)) / 2)
                effect = pd.Series((ev - ce).mean(0) / pooled, index=y.columns)
                qvals = bh_preserve_family(stats.ttest_rel(ev, ce).pvalue)
            else:
                t = summarize(y, m, label)
                effect, qvals = t.scaled_effect, t.p_adjusted
            tnk = effect[effect.index.map(et.lineage) == "T and NK cells"]
            rows.append(dict(panel=label, cohort=name, slots=len(used), T_NK_labels=len(tnk),
                             T_NK_median=tnk.median(), recipients=len(effect), BH_hits=int((qvals < .05).sum())))
    pd.DataFrame(rows).to_csv(res / "three_cohort_T_NK.csv", index=False)

    rows = []
    for weighted in [False, True]:
        for draw in range(n_draws):
            out, counts = [], []
            for cohort_index, (q, m) in enumerate([(qb, mb), (qc, mc)]):
                seed = et.SEED + draw + 1000 * cohort_index
                qt = ctl.thin_to_ev_depth(q, m, np.random.default_rng(seed), rank_weighted=weighted)
                y, used = score(qt, lr)
                out.append(summarize(y, m, "paired_thinning"))
                counts.append(len(used))
            rows.append(dict(sampling="rank_weighted" if weighted else "uniform", draw=draw,
                             bladder_seed=et.SEED + draw, colorectal_seed=et.SEED + draw + 1000,
                             bladder_slots=counts[0], colorectal_slots=counts[1], **common_stats(*out)))
    pd.DataFrame(rows).to_csv(res / "cross_cohort_depth_draws.csv", index=False)

    # Use identical recipient standardization and slot order in both calibrations.
    left, right, pairs = et.build(qb, ref, lr)
    here = pd.MultiIndex.from_frame(pairs[KEY])
    there = pd.MultiIndex.from_frame(frozen["pairs"][KEY])
    keys = here.intersection(there).sort_values()
    i, j = here.get_indexer(keys), there.get_indexer(keys)
    cohort = et.zs(left)[:, i]
    external = np.clip((left[:, i] - frozen["sender_mean"][j]) / frozen["sender_sd"][j], -frozen["cap"], frozen["cap"])
    rows = []
    for calibration, Lz in [("cohort", cohort), ("Hoshino frozen", external)]:
        z, _ = et.exact_z(Lz, et.zs(right)[:, i])
        y = et.to_categories(pd.DataFrame(z, index=qb.columns, columns=ref.columns), gm).drop(columns="unknown")
        for line in sorted(mb.line.unique()):
            ev = y.loc[(mb.line == line) & (mb.compartment == "EV")].mean()
            ce = y.loc[(mb.line == line) & (mb.compartment == "cell")].mean()
            rows.append(dict(calibration=calibration, slots=len(keys), line=line,
                             n_labels=len(ev), EV_cell_rho=stats.spearmanr(ev, ce).statistic))
    pd.DataFrame(rows).to_csv(res / "bladder_fixed_slot_calibration.csv", index=False)

    flagged = set(bound_genes)
    omit = pb.ev_side.map(lambda s: bool(set(s.split("+")) & flagged))
    no_ambiguous = lr[~lr.interaction_name.isin(pb.pair[omit])]
    rows = []
    for label, q, subset in [
        ("line_compartment_any_replicate", relaxed, lr), ("all_36_runs", strict, lr),
        ("omit_PSM_bound_ligands", qb, no_ambiguous),
    ]:
        y, used = score(q, subset)
        t = summarize(y, mb, label)
        rows.append(dict(control=label, proteins=len(q), zero_entries=int(q.eq(0).sum().sum()),
                         slots=len(used), sender_ligands=used.ev_side.nunique(), recipients=len(t),
                         BH_hits=int((t.p_adjusted < .05).sum()), median_abs_delta=t.scaled_effect.abs().median(),
                         omitted_eligible_ligands="|".join(sorted(pb.ev_side[omit].unique())) if subset is no_ambiguous else ""))
    pd.DataFrame(rows).to_csv(res / "bladder_detection_and_psm.csv", index=False)

    rows = []
    for label, subset in [("all", lr), ("omit ECM class", lr[lr.annotation != "ECM-Receptor"]), ("membrane", membrane)]:
        y, used = score(qb, subset)
        t = summarize(y, mb, label)
        removed = pb[~pb.pair.isin(used.pair)]
        for lineage, values in t.groupby("lineage"):
            rows.append(dict(filter=label, slots=len(used), ECM_slots_removed=int(removed["class"].eq("ECM-Receptor").sum()),
                             non_ECM_slots_removed=int(removed["class"].ne("ECM-Receptor").sum()),
                             lineage=lineage, median_delta=values.scaled_effect.median()))
    pd.DataFrame(rows).to_csv(res / "bladder_ECM_ablation.csv", index=False)
    ligand_shares(pd.read_csv(res / "DataS5_ligand_contributions.csv")).to_csv(res / "bladder_ligand_shares.csv", index=False)


def omitted_flag_controls(res, q_all, meta, ref, gm, lr, membrane, excluded, n_draws):
    """Fill the sensitivity column of Table 1 with identical rules for both inputs."""
    q = q_all.drop(index=q_all.index.intersection(excluded))
    rows = []
    for label, ranks, subset, scorer in [
        ("all_proteins", q_all, lr, "Z"),
        ("bovine_excluded", q, lr, "Z"),
        ("complete_cases", et._ranks(q.loc[q.gt(0).all(axis=1)]), lr, "Z"),
        ("common_genes", ctl.common_gene_ranks(q, meta), lr, "Z"),
        ("bovine_excluded", q, lr, "S"), ("membrane", q, membrane, "Z"), ("membrane", q, membrane, "S"),
    ]:
        z, used = et.score_groups(ranks, ref, subset, scorer)
        t = et.line_tests(et.to_categories(z, gm), meta)
        rows.append(dict(control=label, score=scorer, proteins=len(ranks), slots=len(used),
                         discoveries=int((t.p_adjusted < .05).sum()), draw=None))
    for draw in range(n_draws):
        ranks = ctl.thin_to_ev_depth(q, meta, np.random.default_rng(et.SEED + draw))
        z, used = et.score_groups(ranks, ref, lr, "Z")
        t = et.line_tests(et.to_categories(z, gm), meta)
        rows.append(dict(control="depth_thinning", score="Z", proteins=len(ranks), slots=len(used),
                         discoveries=int((t.p_adjusted < .05).sum()), draw=draw))
    pd.DataFrame(rows).to_csv(res / "bladder_without_flag_controls.csv", index=False)
