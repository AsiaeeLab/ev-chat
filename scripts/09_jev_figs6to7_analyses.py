#!/usr/bin/env python3
"""Reconstruct EVChat Figures 6 and 7 from the cached deposit inputs.

Use the ProjectPaths overrides / local fallbacks of script 07. Only jev_v8_*.csv
is written. The Hoshino signal and joint Hoshino–Hu docking calibrations are
distinct. Atlas groups are reduced to types before averaging within senders.
"""

import os
import runpy
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

# ruff: noqa: E402
# Select the BLAS thread count before importing NumPy or the deposit modules.
START = perf_counter()
sys.dont_write_bytecode = True
for lib in ("OPENBLAS", "OMP", "MKL", "NUMEXPR"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evtropism as et
from src.report_utils import bh_preserve_family, tcell_conditions

# Import shared cohort definitions without invoking any legacy writer.
V7 = runpy.run_path(str(ROOT / "scripts/07_jev_figs1to5_analyses.py"))
CTRL = runpy.run_path(str(ROOT / "scripts/02_analyze.py"))["NOR11"]
DOCK_TARGETS = runpy.run_path(str(ROOT / "scripts/06_tiered_bovine_sensitivity.py"))[
    "docking_targets"
]
CDC = "conventional dendritic cell"
PDC = "plasmacytoid dendritic cell"
STROMA = "Fibroblast, stromal and muscle"
NK = "natural killer cell"
CD8 = "CD8-positive, alpha-beta T cell"
ME = "Mac_minus_Endo"
QC9 = "HLA-A B2M CD3E ITGAL ITGB2 GZMB PDCD6IP SDCBP CD81".split()
CARGO = "CD4 ITGB2 ITGAL GZMB CD3E PDCD6IP".split()
CARGO9 = "CD4 GZMB CD2 ITGAL ICAM1 B2M ITGB2 CD3E PDCD6IP".split()
CHECKPOINTS = ["HLA-E_CD94:NKG2A", "PVR_TIGIT", "NECTIN2_TIGIT"]


def save(key, data, index=None):
    if index:
        data = data.rename_axis(index).reset_index()
    path = ROOT / "results" / f"jev_v8_{key}.csv"
    assert not path.is_symlink()
    data.to_csv(path, index=False)
    print(path.name, len(data), flush=True)


def design(one, zero, covariate=None):
    group = np.r_[np.ones(len(one)), np.zeros(len(zero))]
    x = np.column_stack([np.ones(len(group)), group])
    if covariate is not None:
        v = covariate.loc[one + zero].to_numpy()
        x = np.column_stack([x, v - v.mean()])
    assert np.linalg.matrix_rank(x) == x.shape[1]
    return x


def contrast(scores, one, zero, covariate=None, *, welch=False):
    """One family of outcomes per call. Observations are always sender rows."""
    a, b = scores.loc[one], scores.loc[zero]
    n, m = len(a), len(b)
    out = pd.DataFrame(
        dict(n1=n, n0=m, mean1=a.mean(), mean0=b.mean(), sd1=a.std(), sd0=b.std())
    )
    if welch:
        assert covariate is None
        delta = out.mean1 - out.mean0
        v, w = a.var() / n, b.var() / m
        se = np.sqrt(v + w)
        df = (v + w) ** 2 / (v**2 / (n - 1) + w**2 / (m - 1))
    else:
        x = design(one, zero, covariate)
        y = scores.loc[one + zero].to_numpy()
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        delta = beta[1]
        df = n + m - x.shape[1]
        se = np.sqrt(((y - x @ beta) ** 2).sum(0) / df * np.linalg.inv(x.T @ x)[1, 1])
        if covariate is not None:
            out["slope"] = beta[2]
            out["cov_center"] = covariate.loc[one + zero].mean()
    t = delta / se
    p = 2 * stats.t.sf(abs(t), df)
    half = stats.t.ppf(0.975, df) * se
    return out.assign(
        delta=delta,
        se=se,
        df=df,
        t=t,
        lo=delta - half,
        hi=delta + half,
        p=p,
        q=bh_preserve_family(p),
    )


def normalize(matrix):
    z = et.zs(matrix)
    z -= z.mean(axis=1, keepdims=True)
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def model(sender, ref, groups, lr, mode="signal", *, subset=None, drop=None):
    """Keep both unit vectors so exact Z can be decomposed without refitting."""
    left, right, pairs = et.build(sender, ref, lr, mode)
    if drop is not None:
        keep = ~drop(pairs)
        left, right = left[:, keep], right[:, keep]
        pairs = pairs.loc[keep].reset_index(drop=True)
    a = pd.DataFrame(normalize(left), index=sender.columns)
    b = pd.DataFrame(normalize(right), index=groups.index)
    # In the LUAD analysis standardize across the entire disease atlas first.
    if subset is not None:
        groups = subset
    b = b.loc[groups.index].groupby(groups.cell_type).mean()
    z = np.sqrt(len(pairs) - 1) * (a @ b.T)
    return SimpleNamespace(
        z=z, a=a, b=b, pairs=pairs, detected=pd.DataFrame(left > 0, index=a.index)
    )


def collapse(rows, aliases):
    """Collapse deposit aliases after calibration so each line has weight one."""
    if aliases is None:
        return rows
    tumor = rows.loc[aliases.index].groupby(aliases).mean()
    rest = rows.drop(index=aliases.index)
    return pd.concat([tumor, rest], verify_integrity=True)


def focused(cols):
    return {
        "Mac": [
            s
            for s in cols
            if "macrophage" in s.lower() or s in ("microglial cell", "Kupffer cell")
        ],
        "Endo": [s for s in cols if "endothelial cell" in s.lower()],
        "DC": [
            s
            for s in cols
            if "dendritic cell" in s.lower() and s != "follicular dendritic cell"
        ],
        "Mono": [
            s for s in cols if s.lower().endswith("monocyte") and s != "promonocyte"
        ],
        "Fibro": [s for s in cols if "fibroblast" in s.lower()],
    }


def average(z, sets):
    return pd.DataFrame({key: z[labels].mean(axis=1) for key, labels in sets.items()})


def contributions(
    fit, one, zero, positive, *, negative=None, covariate=None, aliases=None
):
    """Apply the group contrast to normalized senders, retaining every LR slot."""
    direction = fit.b.loc[positive].mean().to_numpy()
    if negative:
        direction -= fit.b.loc[negative].mean().to_numpy()
    weights = np.linalg.pinv(design(one, zero, covariate))[1]
    sender = weights @ collapse(fit.a, aliases).loc[one + zero].to_numpy()
    terms = np.sqrt(len(sender) - 1) * sender * direction
    total, gross = terms.sum(), abs(terms).sum()
    table = fit.pairs.assign(
        sender_contrast=sender,
        recipient_contrast=direction,
        c_p=terms,
        delta_Z=total,
        gross_Z=gross,
        signed_gross_pct=100 * terms / gross,
        net_pct=100 * terms / total,
    )
    return table


def healthy_panels(d):
    fit = model(d.hoshino, d.ref[d.healthy.index], d.healthy, d.lr)
    z = collapse(fit.z, d.aliases).loc[d.tumors + CTRL]
    assert z.shape == (67, 656) and len(fit.pairs) == 800
    sets = focused(z.columns)
    assert list(map(len, sets.values())) == [20, 33, 14, 8, 20]
    types = contrast(z, d.tumors, CTRL, d.core)
    types["lineage"] = types.index.map(et.lineage)
    types["n_pairs"] = len(fit.pairs)
    lineages = {key: types.index[types.lineage == key].tolist() for key in V7["ORDER"]}
    for key, labels in sets.items():
        types[key] = types.index.isin(labels)
    save("fig6A_types", types, "cell_type")
    for label, grouping in [("lineages", lineages), ("focused", sets)]:
        out = contrast(average(z, grouping), d.tumors, CTRL, d.core)
        out["n_types"] = [len(v) for v in grouping.values()]
        save("fig6A_" + label, out, "lineage" if label == "lineages" else "group")

    scores = average(z, sets)
    scores[ME] = scores.Mac - scores.Endo
    adj = contrast(scores[[ME]], d.solid, CTRL, d.core).drop(columns="q")
    save("fig6C_contrast", adj, "endpoint")
    # Raw observations share one control mean. Adjusted scores only order origins.
    senders = scores.join(average(z, lineages))
    senders["group"] = np.repeat(
        ["solid", "blood", "control"], [len(d.solid), len(d.blood), len(CTRL)]
    )
    senders["depth"] = d.depth
    senders["core10"] = d.core
    senders["origin"] = d.tum.groupby("cell_line").tissue_of_origin.first()
    senders.loc[CTRL, "origin"] = "controls"
    for name in ("melanoma", "retinoblastoma"):
        ids = d.tum.loc[d.tum.tumor_type.str.contains(name), "cell_line"]
        senders.loc[ids, "origin"] = name
    solid = senders.loc[d.solid]
    adj_score = (
        solid[ME] - (solid.core10 - adj.at[ME, "cov_center"]) * adj.at[ME, "slope"]
    )
    order = adj_score.groupby(solid.origin).mean().sort_values(ascending=False)
    assert len(order) == 14
    senders["origin_order"] = senders.origin.map(
        {o: i for i, o in enumerate([*order.index, "blood", "controls"])}
    )
    save("fig6B_senders", senders.sort_values(["origin_order", ME]), "sender")

    full = contributions(
        fit,
        d.solid,
        CTRL,
        sets["Mac"],
        negative=sets["Endo"],
        covariate=d.core,
        aliases=d.aliases,
    )
    np.testing.assert_allclose(full.c_p.sum(), adj.at[ME, "delta"], rtol=0, atol=1e-12)
    detected = collapse(fit.detected, d.aliases) > 0
    for name, ids in [("solid52", d.solid), ("control11", CTRL)]:
        full[name] = detected.loc[ids].sum().to_numpy()

    # Use the actual subunits, not a split of the interaction ID. Put alpha
    # integrins first even when the database stores the beta chain first.
    def subunits(value):
        return "+".join(sorted(value.split("+")))

    full["sender_subunits"] = full.ev_side.map(subunits)
    full["receptor_subunits"] = full.recipient_side.map(subunits)
    full["sender_contrast_sign"] = np.sign(full.sender_contrast).astype(int)
    full["receptor_mac_minus_endo_sign"] = np.sign(full.recipient_contrast).astype(int)
    full = full.sort_values("c_p", key=abs, ascending=False, kind="stable").reset_index(
        drop=True
    )
    full["abs_rank"] = full.index + 1
    save("fig6C_all_pairs", full)
    top, rest = full.iloc[:8], full.iloc[8:]
    row = dict(
        pair=f"Remaining {len(rest)}",
        delta_Z=full.delta_Z.iloc[0],
        gross_Z=full.gross_Z.iloc[0],
    )
    for key in ("c_p", "signed_gross_pct", "net_pct"):
        row[key] = rest[key].sum()
    summary = pd.concat([top, pd.DataFrame([row])], ignore_index=True)
    for key in (
        "abs_rank",
        "solid52",
        "control11",
        "sender_contrast_sign",
        "receptor_mac_minus_endo_sign",
    ):
        summary[key] = summary[key].astype("Int64")
    save("fig6C_top8_pairs", summary)
    return lineages, sets


def paired_effect(diff):
    """Invert the noncentral t CDF for the paired population standardized effect."""
    n = len(diff)
    dz = diff.mean() / diff.std()
    t = dz * np.sqrt(n)

    def bound(prob):
        return optimize.brentq(
            lambda nc: stats.nct.cdf(t, n - 1, nc) - prob, t - 8, t + 8
        ) / np.sqrt(n)

    return dict(
        n=n,
        n_positive=(diff > 0).sum(),
        mean_diff=diff.mean(),
        sd_diff=diff.std(),
        dz=dz,
        dz_lo=bound(0.975),
        dz_hi=bound(0.025),
        p=2 * stats.t.sf(abs(t), n - 1),
    )


def lung_panels(d):
    disease = d.groups[d.groups.disease.ne("normal")]
    lung = disease[
        disease.disease.eq("lung adenocarcinoma") & disease.tissue.eq("lung")
    ]
    tme = model(d.hoshino, d.ref[disease.index], disease, d.lr, subset=lung)
    raw = contrast(tme.z, d.ns, CTRL)
    adjusted = contrast(tme.z, d.ns, CTRL, d.core_labels)
    luad = raw.add_prefix("raw_").join(adjusted.add_prefix("adj_"))
    luad["same_sign"] = np.sign(raw.delta) == np.sign(adjusted.delta)
    save("fig6D_luad47", luad, "cell_type")

    explant, meta = et.load_hoshino_explants(d.paths, exclude_bovine=False)
    masked = explant.drop(index=explant.index.intersection(d.bovine))
    patients = pd.DataFrame(index=meta.patient)
    sets = focused(luad.index)
    assert (len(luad), len(sets["Mac"]), len(sets["Endo"]), len(patients)) == (
        47,
        3,
        6,
        14,
    )

    def arm(frame, suffix):
        return frame.loc[patients.index + "_" + suffix].set_axis(patients.index)

    summaries, paired = [], []
    for score in ("S", "Z"):
        vals, pairs = et.score_groups(masked, d.ref[lung.index], d.lr, score)
        z = et.to_categories(vals, lung)
        diff = arm(z, "T") - arm(z, "AN")
        t, p = stats.ttest_1samp(diff, 0)
        paired.append(
            pd.DataFrame(
                dict(
                    score=score,
                    mean_diff=diff.mean(),
                    dz=diff.mean() / diff.std(),
                    n_positive=(diff > 0).sum(),
                    t=t,
                    p=p,
                    q=bh_preserve_family(p),
                )
            )
        )
        for suffix in ("AN", "T"):
            x = arm(z, suffix)
            patients[f"{score}_ME_{suffix}"] = x[sets["Mac"]].mean(1) - x[
                sets["Endo"]
            ].mean(1)
        delta = patients[score + "_ME_T"] - patients[score + "_ME_AN"]
        summaries.append(
            dict(
                score=score,
                n_pairs=len(pairs),
                BH_hits=(paired[-1].q < 0.05).sum(),
                **paired_effect(delta),
            )
        )
    save("fig6E_paired47", pd.concat(paired), "cell_type")
    save("fig6E_effects", pd.DataFrame(summaries))

    checkpoint = []
    for gene, pair in zip(["HLA-E", "PVR", "NECTIN2"], CHECKPOINTS):
        row = dict(gene=gene, pair=pair)
        for suffix in ("T", "AN"):
            ranks = arm(explant.loc[gene], suffix)
            patients[gene + "_" + suffix] = ranks
            row[suffix + "_detected"] = (ranks > 0).sum()
            row[suffix + "_mean_rank"] = ranks.mean()
        checkpoint.append(row)
    table = pd.DataFrame(checkpoint).set_index("pair")
    for name, target in [("NK", NK), ("CD8", CD8)]:
        detail = contributions(tme, d.ns, CTRL, [target]).set_index("pair")
        np.testing.assert_allclose(
            detail.c_p.sum(), raw.at[target, "delta"], rtol=0, atol=1e-12
        )
        table[name + "_Z"] = detail.loc[CHECKPOINTS, "c_p"]
        table[name + "_net_pct"] = detail.loc[CHECKPOINTS, "net_pct"]
    save("fig6E_patients", patients, "patient")
    save("fig6F_checkpoints", table, "pair")

    # Each target has a different unadjusted denominator in each lung atlas.
    # Preserve the deposited contributions at full precision, including healthy lung.
    src = ROOT / "results"
    terms = pd.read_csv(
        src / "lung_checkpoint_contributions.csv", float_precision="round_trip"
    )
    comparisons = pd.read_csv(
        src / "lung_checkpoint_comparisons.csv", float_precision="round_trip"
    )
    raw_z = comparisons.loc[
        comparisons.model.eq("7 NSCLC vs 11 controls") & comparisons.score.eq("Z"),
        ["reference", "cell_type", "difference"],
    ].rename(columns={"difference": "delta_Z"})
    shares = terms.merge(raw_z, on=["reference", "cell_type"], validate="many_to_one")
    shares = shares.join(table[["gene", "T_detected", "AN_detected"]], on="pair")
    assert len(shares) == 12 and shares.delta_Z.gt(0).all()
    shares["net_pct"] = 100 * shares.contribution_Z / shares.delta_Z
    save("fig6E_checkpoints", shares)


def docking_panels(d, lineages, sets):
    hu, info = et.load_hu_tcell_ev(d.paths)
    seven, eight = info["cols7"], info["cols8"]
    act, rest = tcell_conditions(seven, 3, 4)
    act4, _ = tcell_conditions(eight, 4, 4)
    joint = pd.concat([d.raw, hu], axis=1).fillna(0)
    assert joint.shape[1] == 116
    ref = d.ref[d.healthy.index]

    def docking(mask, drop=None):
        return model(
            joint.drop(index=joint.index.intersection(mask)),
            ref,
            d.healthy,
            d.lr,
            "dock",
            drop=drop,
        )

    # A1 stays in the common 116-profile calibration, outside the primary test.
    dock = docking(d.bovine)
    assert len(dock.pairs) == 750
    z = collapse(dock.z, d.aliases).loc[eight + d.solid + CTRL]
    depth = pd.concat([d.depth, hu.gt(0).sum()])
    group = pd.Series(
        {
            **dict.fromkeys(act4, "activated"),
            **dict.fromkeys(rest, "resting"),
            **dict.fromkeys(d.solid, "solid"),
            **dict.fromkeys(CTRL, "control"),
        }
    )
    in_range = [s for s in d.solid if 280 <= depth[s] <= 1150]
    arms = dict(Hu7=seven, solid52=d.solid, in_range31=in_range, control11=CTRL)
    assert list(map(len, arms.values())) == [7, 52, 31, 11]
    save(
        "fig7A_sender_scores",
        z.assign(
            group=group, depth=depth, qc_pass=z.index.isin(seven + d.solid + CTRL)
        ),
        "sender",
    )
    types = contrast(z, seven, d.solid, welch=True)
    types["lineage"] = types.index.map(et.lineage)
    types["n_pairs"] = len(dock.pairs)
    save("fig7A_types", types, "cell_type")
    lineage_means = average(z, lineages)
    summary = contrast(lineage_means, seven, d.solid, welch=True)
    summary["n_types"] = [len(labels) for labels in lineages.values()]
    save("fig7A_lineages", summary, "lineage")

    # The range-restricted arm repeats a subset of the 52 solid lines.
    recipients = z[[CDC, PDC, "B cell", "macrophage"]].copy()
    recipients[STROMA] = lineage_means[STROMA]
    observations = []
    for arm, ids in arms.items():
        frame = recipients.loc[ids].rename_axis("sender").reset_index()
        long = frame.melt(id_vars="sender", var_name="recipient", value_name="Z")
        observations.append(
            long.assign(
                arm=arm, group=long.sender.map(group), depth=long.sender.map(depth)
            )
        )
    save("fig7B_sender_scores", pd.concat(observations, ignore_index=True))
    dc_mac = (z[sets["DC"]].mean(1) - z[sets["Mac"]].mean(1)).to_frame("DC_minus_Mac")
    save(
        "fig7B_DC_minus_Mac",
        contrast(dc_mac, seven, d.solid, welch=True).drop(columns="q"),
        "endpoint",
    )
    cdc = [
        contrast(z[[CDC]], seven, arms[name], welch=True).assign(comparator=name)
        for name in ("solid52", "in_range31", "control11")
    ]
    save("fig7C_contrasts", pd.concat(cdc).drop(columns="q"))

    # Fixed-normalization shares. Omission fits in 7F instead renormalize
    # both sides of the interaction after removing the indicated slots.
    parts = []
    detected = collapse(dock.detected, d.aliases) > 0
    for name, one, zero in [("cross_study", seven, d.solid), ("activation", act, rest)]:
        terms = contributions(dock, one, zero, [CDC], aliases=d.aliases)
        terms["contrast"] = name
        terms["CD4"] = DOCK_TARGETS(terms)[1]
        for arm, ids in [
            ("Hu7", seven),
            ("solid52", d.solid),
            ("act3", act),
            ("rest4", rest),
        ]:
            terms[arm] = detected.loc[ids].sum().to_numpy()
        parts.append(terms)
    save("fig7CE_pairs", pd.concat(parts, ignore_index=True))

    partition = et.partition_bovine_reference(d.paths, d.lr)
    donor_mask, _ = et.donor_aware_bovine_mask("T cell", ref, partition)
    rescue = docking(d.bovine - {"ITGB2"})
    donor = docking(donor_mask)
    omit_cd4 = docking(d.bovine, lambda p: DOCK_TARGETS(p)[1])
    omit_itgal = docking(
        d.bovine, lambda p: p.ev_side.eq("ITGAL") & p.recipient_side.eq("ICAM1")
    )
    qc = hu.reindex(QC9, fill_value=0)
    runs = pd.DataFrame(
        dict(
            group=group[eight],
            qc_pass=pd.Index(eight).isin(seven),
            detected_genes=depth[eight],
            qc9_rank=qc.mean(),
            core17=hu.reindex(et.CORE_EV_MARKERS, fill_value=0).mean(),
            core10=hu.reindex(d.core10, fill_value=0).mean(),
            CD4_rank=hu.loc["CD4"],
            dock_Z=z.loc[eight, CDC],
        )
    ).loc[eight]
    runs["label"] = [("A" if run in act4 else "R") + run[-1] for run in eight]
    assert set(qc.columns[qc.gt(0).sum() == 0]) == set(eight) - set(seven)
    cargo = (
        hu.loc[CARGO, seven]
        .rename_axis(index="gene", columns="run_id")
        .stack()
        .rename("rank")
        .reset_index()
    )
    cargo["label"] = cargo.run_id.map(runs.label)
    cargo["masked"] = cargo.gene.isin(d.bovine)
    save("fig7E_cargo", cargo)
    # Use pre-mask ranks for all seven passing runs, including non-detections.
    ranks = hu.loc[CARGO9, seven].rename(columns=runs.label).copy()
    ranks["act_mean"] = hu.loc[CARGO9, act].mean(axis=1)
    ranks["rest_mean"] = hu.loc[CARGO9, rest].mean(axis=1)
    ranks["masked"] = ranks.index.isin(d.bovine)
    save("fig7B_cargo9", ranks, "gene")
    sensitivity, families = [], []
    for name, fit, ids, covariate in [
        ("standard", dock, act, None),
        ("restore_ITGB2", rescue, act, None),
        ("donor_aware", donor, act, None),
        ("omit_ITGAL_ICAM1", omit_itgal, act, None),
        ("omit_CD4", omit_cd4, act, None),
        ("adjust_depth", dock, act, runs.detected_genes),
        ("adjust_core17", dock, act, runs.core17),
        ("adjust_core10", dock, act, runs.core10),
        ("adjust_QC9", dock, act, runs.qc9_rank),
        ("all8", dock, act4, None),
    ]:
        test = contrast(fit.z, ids, rest, covariate, welch=covariate is None)
        families.append(test[["delta", "p", "q"]].assign(model=name))
        if covariate is None and fit is not dock:
            runs[name + "_Z"] = fit.z.loc[eight, CDC]
        sensitivity.append(
            dict(
                model=name,
                n_pairs=len(fit.pairs),
                method="Welch" if covariate is None else "OLS",
                BH_hits=(test.q < 0.05).sum(),
                n_types=len(test),
                **test.loc[CDC].to_dict(),
            )
        )
    save("fig7D_runs", runs, "run_id")
    save("fig7F_families", pd.concat(families), "cell_type")
    save("fig7F_sensitivity", pd.DataFrame(sensitivity))


def main():
    paths = V7["paths"]()
    lr = et.load_pairs(paths)
    bovine = et.bovine_set(paths)
    core10 = [g for g in et.CORE_EV_MARKERS if g not in bovine]
    assert (len(bovine), len(core10)) == (642, 10)
    ref, groups = et.reference(paths, healthy=False)
    raw, meta = et.load_hoshino_cell_lines(paths)
    ann = (
        pd.read_csv(paths.hoshino_sender_annotation())
        .set_index("deposit_label")
        .reindex(raw.columns)
    )
    tum = ann[ann["class"].eq("tumor") & ann.confidence.isin(["high", "medium"])]
    aliases = tum.cell_line
    blood = sorted(tum.loc[tum.tissue_of_origin.eq("blood"), "cell_line"].unique())
    solid = sorted(set(aliases) - set(blood))
    ns = tum.index[
        tum.tumor_type.str.contains("lung") & tum.confidence.eq("high")
    ].tolist()
    assert [len(x) for x in (raw.columns, aliases, solid, blood, CTRL, ns)] == [
        108,
        59,
        52,
        4,
        11,
        7,
    ]
    core_labels = raw.reindex(core10, fill_value=0).mean()
    inputs = SimpleNamespace(
        paths=paths,
        lr=lr,
        bovine=bovine,
        ref=ref,
        groups=groups,
        healthy=groups[groups.disease.eq("normal")],
        raw=raw,
        hoshino=raw.drop(index=raw.index.intersection(bovine)),
        tum=tum,
        aliases=aliases,
        blood=blood,
        solid=solid,
        tumors=solid + blood,
        ns=ns,
        depth=collapse(meta.median_depth, aliases),
        core10=core10,
        core_labels=core_labels,
        core=collapse(core_labels, aliases),
    )
    lineages, sets = healthy_panels(inputs)
    lung_panels(inputs)
    docking_panels(inputs, lineages, sets)
    print(f"Figures 6–7 analyses complete in {perf_counter() - START:.2f} s")


if __name__ == "__main__":
    main()
