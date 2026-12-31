"""Sensitivity analyses for the proteomic and recipient-reference comparisons."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from . import evtropism as et
from .report_utils import bh_preserve_family, checked_ols_group_contrast


def lung_checks(res, sender, explant, patients, cases, controls, lr, ref_h, gm_h,
                ref_tme, luad, healthy_scores, tme_tests, patient_tests):
    """Use the same sender groups for both references and retain each BH family."""
    healthy_lung = gm_h[gm_h["tissue"].eq("lung")]
    y = et.to_categories(healthy_scores[healthy_lung.index], healthy_lung)
    delta = y.loc[cases].mean() - y.loc[controls].mean()
    p = stats.ttest_ind(y.loc[cases], y.loc[controls], equal_var=True).pvalue
    healthy = pd.DataFrame({"diff": delta, "p_raw": p, "p_bh": bh_preserve_family(p)})
    healthy.rename_axis("cell_type").to_csv(res / "healthy_lung_nsclc.csv")

    focus = ["natural killer cell", "CD8-positive, alpha-beta T cell"]
    rows = []
    for reference, model, table, effect, p_raw, q, score in [
        ("LUAD lung", "7 NSCLC vs 11 controls", tme_tests.set_index("cell_type"), "diff", "p_raw", "p_bh", "Z"),
        ("LUAD lung", "7 NSCLC vs 11 controls, core-EV adjusted", tme_tests.set_index("cell_type"), "adj_diff", "p_adj_raw", "p_adj_bh", "Z"),
        ("healthy lung", "7 NSCLC vs 11 controls", healthy, "diff", "p_raw", "p_bh", "Z"),
        ("LUAD lung", "14 paired explants", patient_tests.set_index("cell_type"), "mean_diff_S", "p_raw", "p_bh", "S"),
    ]:
        hit = table[q] < .05
        for name in focus:
            rows.append({"reference": reference, "model": model, "score": score, "cell_type": name,
                         "difference": table.loc[name, effect], "p_raw": table.loc[name, p_raw], "q_BH": table.loc[name, q],
                         "n_tested": len(table), "BH_positive": int((hit & (table[effect] > 0)).sum()),
                         "BH_negative": int((hit & (table[effect] < 0)).sum())})
    comparisons = pd.DataFrame(rows)
    cell_tme = comparisons.reference.eq("LUAD lung") & comparisons.score.eq("Z")
    same = tme_tests["same_sign_after_adjustment"]
    comparisons.loc[cell_tme, "unadjusted_adjusted_sign_matches"] = int(same.sum())
    comparisons.loc[cell_tme, "unadjusted_adjusted_sign_pct"] = 100 * same.mean()
    comparisons.to_csv(res / "lung_checkpoint_comparisons.csv", index=False)

    # Contributions sum to the unadjusted group mean difference on each reference.
    rows = []
    targets = ["HLA-E_CD94:NKG2A", "PVR_TIGIT", "NECTIN2_TIGIT"]
    for label, ref, groups in [("healthy lung", ref_h, healthy_lung), ("LUAD lung", ref_tme, luad)]:
        L, R, pairs = et.build(sender, ref, lr)
        parts = et.z_contributions(et.zs(L), et.zs(R))
        for name in focus:
            indices = ref.columns.get_indexer(groups.index[groups.cell_type.eq(name)])
            diff = (parts(sender.columns.get_indexer(cases), indices).mean((0, 1))
                    - parts(sender.columns.get_indexer(controls), indices).mean((0, 1)))
            vals = pd.Series(diff, index=pairs.pair)
            expected = healthy.loc[name, "diff"] if label == "healthy lung" else tme_tests.set_index("cell_type").loc[name, "diff"]
            np.testing.assert_allclose(vals.sum(), expected, atol=1e-12)
            for pair in targets:
                rows.append({"reference": label, "cell_type": name, "pair": pair,
                             "contribution_Z": vals[pair], "rank": int(vals.rank(ascending=False)[pair]),
                             "eligible_slots": len(vals)})
    pd.DataFrame(rows).to_csv(res / "lung_checkpoint_contributions.csv", index=False)

    rows = []
    for gene in ["PVR", "NECTIN2", "COMP"]:
        for group, suffix in [("tumor", "_T"), ("adjacent normal", "_AN")]:
            cols = patients.patient.astype(str) + suffix
            ranks = explant.loc[gene, cols]
            rows.append({"gene": gene, "group": group, "detected": int(ranks.gt(0).sum()),
                         "preparations": len(ranks), "mean_rank": ranks.mean(),
                         "positive_samples": "|".join(ranks.index[ranks.gt(0)])})
    pd.DataFrame(rows).to_csv(res / "explant_detection.csv", index=False)


def activation_checks(res, joint, raw, ref, gm, lr, mask, eligible, scores, availability,
                      tests, activated, resting, all_activated):
    """Conventional-DC docking ablations use the original joint calibration population."""
    ct = "conventional dendritic cell"
    slots = eligible.set_index("pair")
    full_complex = slots.ev_side.map(lambda s: {"ITGAL", "ITGB2"} <= set(s.split("+")))
    itgal = slots.ev_side.eq("ITGAL") & slots.recipient_side.eq("ICAM1")
    cd4 = slots.ev_side.map(lambda s: "CD4" in s.split("+"))
    depth = (raw > 0).sum()
    y = scores[[ct]]
    all7 = activated + resting
    a, b = scores.loc[activated, ct], scores.loc[resting, ct]
    obs = a.mean() - b.mean()
    draws = []
    for ids in combinations(all7, len(activated)):
        complement = [i for i in all7 if i not in ids]
        draws.append(scores.loc[list(ids), ct].mean() - scores.loc[complement, ct].mean())
    b_depth, _, p_depth = checked_ols_group_contrast(y.loc[activated], depth.loc[activated], y.loc[resting], depth.loc[resting])
    rows = []
    def record(model, diff, nslots, removed, p):
        rows.append({"model": model, "delta_Z": diff, "eligible_slots": nslots,
                     "removed_slots": removed, "p_raw": p})
    record("all eligible slots", obs, len(slots), 0, stats.ttest_ind(a, b, equal_var=False).pvalue)
    for label, cut in [("omit complete ITGAL+ITGB2 complex", full_complex),
                       ("omit ITGAL to ICAM1", itgal), ("omit CD4 docking slots", cd4)]:
        ids = slots.index[cut]
        if len(ids):
            z, pairs = et.score_groups(joint, ref, lr[~lr.interaction_name.isin(ids)], "Z", mode="dock")
            c = et.to_categories(z, gm)[ct]
            assert set(pairs.pair) == set(slots.index) - set(ids)
        else:
            c = scores[ct]
        v, w = c.loc[activated], c.loc[resting]
        record(label, v.mean() - w.mean(), len(slots)-len(ids), len(ids), stats.ttest_ind(v, w, equal_var=False).pvalue)
    record("adjust for detected genes", b_depth[0], len(slots), 0, p_depth[0])
    record("all eight runs", scores.loc[all_activated, ct].mean() - b.mean(), len(slots), 0,
           stats.ttest_ind(scores.loc[all_activated, ct], b, equal_var=False).pvalue)
    pd.DataFrame(rows).to_csv(res / "tcell_dc_docking_sensitivity.csv", index=False)
    n_extreme = int((np.abs(draws) >= abs(obs) - 1e-12).sum())
    row = tests.set_index("cell_type").loc[ct]
    pooled = np.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var()) / (len(a)+len(b)-2))
    pd.DataFrame([{
        "activated_n": len(a), "resting_n": len(b), "activated_Z": a.mean(), "resting_Z": b.mean(),
        "activated_mean_detected": depth.loc[activated].mean(), "resting_mean_detected": depth.loc[resting].mean(),
        "availability_ratio": availability.loc[activated, ct].mean()/availability.loc[resting, ct].mean(),
        "observed_pooled_SD_effect": obs/pooled, "q_BH_activation": row["bh_AT_vs_NT_7"],
        "label_extreme": n_extreme, "label_allocations": len(draws), "exact_p": n_extreme/len(draws),
        "ITGB2_in_serum_mask": "ITGB2" in mask, "eligible_complete_LFA1_slots": int(full_complex.sum()),
        "seven_run_Z": row["TcellEV7_Z"], "solid_tumor_Z": row["SolidTumEV52_Z"],
        "between_study_q": row["bh_Z7_vs_tum52"], "seven_run_rank": int(tests.set_index("cell_type").TcellEV7_Z.rank(ascending=False).loc[ct]),
    }]).to_csv(res / "tcell_dc_activation.csv", index=False)
