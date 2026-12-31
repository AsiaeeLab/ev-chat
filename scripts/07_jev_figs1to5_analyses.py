#!/usr/bin/env python3
"""Reconstruct JEV v7 estimates without regenerating any legacy deposit file.

Run with the standard ProjectPaths environment. EV_MORALES_DIR can point to
the MOESM4 directory. EV_HECK_PEPTIDE_DIR accepts the two Heck PeptideGroups
exports (including a cell/ subdirectory) and both UniProt .fa.gz files.
The optional two-species check uses the deposited summary when offline.
"""

import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

from pathlib import Path
from itertools import product
from types import SimpleNamespace
import gzip
import re
import runpy
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evtropism as et
from src.paths import ProjectPaths

RES = ROOT / "results"
RAW = Path(os.getenv("EV_RAW_DIR", str(ROOT / "data" / "raw")))
CHECKS = Path(os.getenv("EV_CHECKS_DIR", str(ROOT / "data" / "checks")))
NAMES = [
    "vasa recta descending limb cell",
    "duct epithelial cell",
    "helper T cell",
    "effector CD4-positive, alpha-beta T cell",
]
ORDER = [
    "Endothelial cells",
    "Epithelial cells",
    "Fibroblast, stromal and muscle",
    "Neural and glial cells",
    "Myeloid cells",
    "B and plasma cells",
    "T and NK cells",
    "Other",
]
KEY = ["pair", "class", "ev_side", "recipient_side"]
COHORT = {"B": "Bladder", "C": "CRC", "A": "AML"}


def paths():
    return ProjectPaths.from_env(results_dir=RES)


def read(stem):
    return pd.read_csv(RES / (stem + ".csv"))


def save(name, data):
    assert re.fullmatch(r"fig[A-Za-z0-9_]+", name)
    out = RES / f"jev_v7_{name}.csv"
    data.to_csv(out, index=False)
    print(out.name, len(data), flush=True)


def effects(z, m):
    if "line" in m:
        g = z.groupby([m.line, m.compartment])
        means = g.mean()
        diff = means.xs("EV", level=1) - means.xs("cell", level=1)
        var = g.var().groupby(level=1).mean()
    else:
        # MOLM-14 is ONE line. CM is used in calibration only.
        g = z.groupby([m.replicate, m.compartment])
        means = g.mean()
        diff = means.xs("EV", level=1) - means.xs("cell", level=1)
        var = z.groupby(m.compartment).var()
    sd = np.sqrt((var.loc["EV"] + var.loc["cell"]) / 2)
    t, p = stats.ttest_1samp(diff, 0)
    assert np.isfinite(p).all() and (sd > 0).all()
    tab = pd.DataFrame(
        dict(
            delta_Z=diff.mean(),
            pooled_SD=sd,
            delta=diff.mean() / sd,
            t=t,
            p=p,
            q=et.bh(p),
            positive_lines=(diff > 0).sum(),
            unanimous=((diff > 0).all() | (diff < 0).all()),
        )
    )
    return SimpleNamespace(z=z, means=means, diff=diff, var=var, tab=tab)


def score(sender, meta, ref, gm, lr):
    groups, pairs = et.score_groups(sender, ref, lr, "Z")
    s = effects(et.to_categories(groups, gm), meta)
    s.pairs = pairs
    s.groups = groups
    return s


def bladder(b, m, gm, sender, ref, lr):
    z = (
        b.z[NAMES]
        .rename_axis(index="sample", columns="cell_type")
        .stack()
        .rename("Z")
        .reset_index()
    )
    z = z.join(m, on="sample").join(b.tab, on="cell_type")
    z["tag"] = z.cell_type.map(dict(zip(NAMES, "①②③④")))
    for arm in ["EV", "cell"]:
        z[arm + "_line_mean"] = (
            b.means.xs(arm, level=1)
            .stack()
            .reindex(pd.MultiIndex.from_frame(z[["line", "cell_type"]]))
            .values
        )
    save("fig2B_bladder_zoom_Z", z)
    local = gm[gm.tissue.eq("urinary bladder")]
    tab = effects(b.groups[local.index], m).tab.join(local[["cell_type"]])
    save(
        "fig2F_bladder_local_14groups",
        tab.sort_values("delta", ascending=False).rename_axis("group_id").reset_index(),
    )
    prec = b.tab.assign(
        EV_SD=np.sqrt(b.var.loc["EV"]), cell_SD=np.sqrt(b.var.loc["cell"])
    )
    for arm in ["EV", "cell", "pooled"]:
        prec[arm + "_ecdf"] = prec[arm + "_SD"].rank(pct=True, method="max")
    prec["tag"] = prec.index.map(dict(zip(NAMES, "①②③④")))
    save("figS1_replicate_precision_ecdf", prec.rename_axis("cell_type").reset_index())
    save("fig2C_line_contrasts", b.diff.T.rename_axis("cell_type").reset_index())
    corr = {}
    for rule in "AZS":
        scores = et.to_categories(et.score_groups(sender, ref, lr, rule)[0], gm)
        avg = scores.groupby([m.line, m.compartment]).mean()
        corr[rule] = avg.xs("EV", level=1).corrwith(
            avg.xs("cell", level=1), axis=1, method="spearman"
        )
    save("figS1_rank_correlations", pd.DataFrame(corr).reset_index())
    frozen = et.load_frozen_reference(RES / "frozen_reference_calibration.npz")
    external = et.evchat_score_new_sample(
        sender, frozen, apply_bovine_mask=False, input_is_ranks=True
    )
    ft = effects(external["Z_category"], m).tab
    save(
        "figS1_portability",
        pd.DataFrame({"native": b.tab.delta, "frozen": ft.delta})
        .rename_axis("cell_type")
        .reset_index(),
    )
    return tab


def lineages(full):
    estimates = []
    units = []
    for cohort in ["B", "A"]:
        s = full[cohort]
        scaled = s.diff / s.tab.pooled_SD
        labels = scaled.columns.map(et.lineage)
        n = len(scaled)
        signs = np.array(list(product([-1, 1], repeat=n)))
        for test, y in [
            ("zero", scaled),
            ("centered", scaled.sub(scaled.mean(axis=1), axis=0)),
        ]:
            means = y.T.groupby(labels).mean().T[ORDER]
            t, p = stats.ttest_1samp(means, 0)
            exact = (
                np.abs(signs @ means.values / n) >= means.mean().abs().values - 1e-12
            ).mean(axis=0)
            half = stats.t.ppf(0.975, n - 1) * means.sem()
            tag = dict(
                cohort=COHORT[cohort],
                comparison=test,
                unit="line" if cohort == "B" else "replicate pair (descriptive)",
            )
            estimates.append(
                pd.DataFrame(
                    dict(
                        **tag,
                        n=n,
                        df=n - 1,
                        n_types=labels.value_counts(),
                        mean=means.mean(),
                        sd=means.std(),
                        low=means.mean() - half,
                        high=means.mean() + half,
                        t=pd.Series(t, index=ORDER),
                        p=pd.Series(p, index=ORDER),
                        q=pd.Series(et.bh(p), index=ORDER),
                        positive=(means > 0).sum(),
                        n_flips=len(signs),
                        flip_p=pd.Series(exact, index=ORDER),
                        flip_q=pd.Series(et.bh(exact), index=ORDER),
                    )
                ).loc[ORDER]
            )
            units.append(
                means.rename_axis(index="unit_id", columns="lineage")
                .stack()
                .rename("line_mean")
                .reset_index()
                .assign(**tag, grand_mean=lambda u: u.unit_id.map(scaled.mean(axis=1)))
            )
    save(
        "fig2D_bladder_lineage_inference",
        pd.concat(estimates).rename_axis("lineage").reset_index(),
    )
    save("fig2D_bladder_lineage_line_means", pd.concat(units))


def cross(full, q, m, ref, gm, lr):
    def keys(s):
        return set(s.pairs[KEY].itertuples(index=False, name=None))

    matched = {}
    for comb in ["BC", "BA", "CA", "BCA"]:
        common = set.intersection(*(keys(full[k]) for k in comb))
        sub = lr[lr.interaction_name.isin([key[0] for key in common])]
        matched[comb] = {k: score(q[k], m[k], ref, gm, sub) for k in comb}
        assert all(keys(x) == common for x in matched[comb].values())
    coords = []
    summary = []
    for pair in ["BC", "BA", "CA"]:
        i, j = pair
        for coverage, results in [
            ("Full", full),
            ("Pairwise shared", matched[pair]),
            ("3-way shared", matched["BCA"]),
        ]:
            a, b = results[i], results[j]
            labels = dict(
                comparison=COHORT[i] + "–" + COHORT[j],
                coverage=coverage,
                x_pairs=len(a.pairs),
                y_pairs=len(b.pairs),
            )
            data = pd.DataFrame(
                dict(
                    **labels,
                    x_delta=a.tab.delta,
                    y_delta=b.tab.delta,
                    x_delta_Z=a.tab.delta_Z,
                    y_delta_Z=b.tab.delta_Z,
                )
            )
            data["lineage"] = data.index.map(et.lineage)
            data["same_sign"] = np.sign(data.x_delta) == np.sign(data.y_delta)
            for axis, k in zip("xy", pair):
                data[axis + "_changed_from_full"] = np.sign(
                    data[axis + "_delta"]
                ) != np.sign(full[k].tab.delta)
            data["quadrant"] = np.where(data.x_delta > 0, "+", "-")
            data["quadrant"] += np.where(data.y_delta > 0, "+", "-")
            coords.append(data.rename_axis("cell_type").reset_index())
            for group in ["All"] + ORDER:
                sub = data if group == "All" else data[data.lineage == group]
                row = dict(
                    **labels,
                    lineage=group,
                    n=len(sub),
                    same_sign=sub.same_sign.sum(),
                    same_sign_pct=100 * sub.same_sign.mean(),
                    discordant=(~sub.same_sign).sum(),
                    x_changed_from_full=sub.x_changed_from_full.sum(),
                    y_changed_from_full=sub.y_changed_from_full.sum(),
                )
                for metric in ["delta", "delta_Z"]:
                    x, y = sub["x_" + metric], sub["y_" + metric]
                    row.update(
                        {
                            metric + "_rho": x.corr(y, method="spearman"),
                            metric + "_r": x.corr(y),
                            "x_median_" + metric: x.median(),
                            "y_median_" + metric: y.median(),
                        }
                    )
                for quadrant, code in zip(
                    ["++", "+-", "-+", "--"], ["pp", "pn", "np", "nn"]
                ):
                    row[code] = (sub.quadrant == quadrant).sum()
                    row[code + "_pct"] = row[code] * 100 / len(sub)
                summary.append(row)
    save("fig3_cross_cohort_summary", pd.DataFrame(summary))
    save("fig3_cross_cohort_coords", pd.concat(coords))


def depth(pre, sender, meta, lr):
    lig = set(lr.ligand_symbols.str.split(";").explode())
    out = meta.copy()
    for label, x in [
        ("pre", pre),
        ("post", sender),
        ("ligands", sender.loc[sender.index.isin(lig)]),
    ]:
        hit = x.gt(0)
        out[label] = hit.sum()

        def overlap(m):
            ev, cell = [
                hit[m.index[m.compartment == a]].any(axis=1) for a in ("EV", "cell")
            ]
            return {
                "EV_only": (ev & ~cell).sum(),
                "shared": (ev & cell).sum(),
                "cell_only": (cell & ~ev).sum(),
                "EV_union": ev.sum(),
                "cell_union": cell.sum(),
            }

        for key, value in overlap(meta).items():
            out[label + "_arm_" + key] = value
        byline = pd.DataFrame(
            {name: overlap(sub) for name, sub in meta.groupby("line")}
        ).T
        for key in byline:
            out[label + "_triplicate_" + key] = meta.line.map(byline[key])
    save("fig4A_bladder_depth_and_overlaps", out.rename_axis("sample").reset_index())


def randomizations():
    draws = pd.read_csv(RES / "mapping_null_draws.csv.gz")
    summary = read("mapping_null_summary")
    rows = []
    for row in summary.itertuples(index=False):
        g = draws[(draws.analysis == row.analysis) & (draws.null == row.null)]
        values = g[row.metric]
        assert g.draw.nunique() == len(values) == values.count() == 499
        lo, med, hi = values.quantile([0.025, 0.5, 0.975])
        p = (1 + (values >= row.observed).sum()) / (len(values) + 1)
        np.testing.assert_allclose(
            [lo, med, hi, p],
            [row.null_q025, row.null_median, row.null_q975, row.upper_tail],
            atol=1e-12,
        )
        rows.append(
            dict(
                analysis=row.analysis,
                null=row.null,
                metric=row.metric,
                n_interactions=row.n_interactions,
                n_draws=len(g),
                observed=row.observed,
                null_q025=lo,
                null_median=med,
                null_q975=hi,
                upper_tail=p,
                median_hits_pct=100 * med / 656
                if row.metric == "n_significant_BH"
                else np.nan,
            )
        )
    save("fig4B_randomization_summary", pd.DataFrame(rows))


def contributions(sender, m, ref, gm, lr, b, local):
    L, R, pairs = et.build(sender, ref, lr)

    def normalize(x):
        z = et.zs(x)
        a = z - z.mean(axis=1, keepdims=True)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    a = normalize(L)
    ev, ce = [m.compartment.eq(arm).values for arm in ["EV", "cell"]]
    direction = np.sqrt(L.shape[1] - 1) * (a[ev].mean(0) - a[ce].mean(0))
    terms = pd.DataFrame(normalize(R) * direction, index=gm.index, columns=pairs.pair)
    pan = terms.groupby(gm.cell_type).mean()
    loc = terms.loc[local.index]
    np.testing.assert_allclose(pan.sum(axis=1), b.tab.delta_Z, rtol=0, atol=1e-12)
    old = read("DataS5_ligand_contributions").pivot(
        index="group_id", columns="pair", values="contribution_Z"
    )
    np.testing.assert_allclose(old.loc[loc.index, loc.columns], loc, rtol=0, atol=1e-12)
    pairs = pairs.assign(EV_runs=(L[ev] > 0).sum(0), cell_runs=(L[ce] > 0).sum(0))
    pairs["duplicate_scored_symbols"] = pairs.duplicated(
        ["ev_side", "recipient_side"], keep=False
    )
    audit = pairs.set_index("pair")
    breadth = []
    targets = []
    for area, cp in [("global", pan), ("local", loc)]:
        lig = cp.T.groupby(pairs.ev_side.values).sum().T
        # Keep the largest individual entry for each ligand as well as its
        # group-level peak. These use different absolute-sum denominators.
        pair_max = (100 * cp.abs().div(cp.abs().sum(axis=1), axis=0)).max()
        largest = pair_max.groupby(audit.ev_side).idxmax()
        for kind, contrib in [("ligand", lig), ("pair", cp)]:
            share = contrib.abs().div(contrib.abs().sum(axis=1), axis=0) * 100
            peak = pd.DataFrame(
                dict(
                    scope=area,
                    kind=kind,
                    n_targets=len(share),
                    max_share_pct=share.max(),
                    peak_at=share.idxmax(),
                    median_target_max_pct=share.max(axis=1).median(),
                )
            )
            counts = (audit if kind == "pair" else audit.groupby("ev_side").first())[
                ["EV_runs", "cell_runs"]
            ]
            peak["sender_subunits"] = peak.index if kind == "ligand" else audit.ev_side
            peak["max_pair_id"] = largest if kind == "ligand" else peak.index
            peak["max_single_pair_pct"] = peak.max_pair_id.map(pair_max)
            breadth.append(peak.join(counts).rename_axis("feature").reset_index())
            targets.append(
                pd.DataFrame(
                    dict(
                        scope=area,
                        kind=kind,
                        lead=share.idxmax(axis=1),
                        max_share_pct=share.max(axis=1),
                    )
                )
                .rename_axis("recipient")
                .reset_index()
            )
    save("fig4D_ligand_shares_global_local", pd.concat(breadth))
    save("fig4D_recipient_max_shares", pd.concat(targets))
    drill = []
    for group, row in local.iterrows():
        if row.cell_type not in ["endothelial cell of lymphatic vessel", "T cell"]:
            continue
        x = loc.loc[group]
        table = audit.assign(
            group_id=group,
            cell_type=row.cell_type,
            delta_Z=row.delta_Z,
            delta=row.delta,
            q14=row.q,
            c_hp=x,
            signed_gross_pct=100 * x / x.abs().sum(),
            net_pct=100 * x / row.delta_Z,
            receptor_expression=R[gm.index.get_loc(group)],
        )
        table = table.sort_values("c_hp", key=abs, ascending=False, kind="stable")
        drill.append(table.assign(abs_rank=np.arange(1, len(x) + 1)))
    save(
        "fig4E_bladder_drilldown_pairs",
        pd.concat(drill)
        .reset_index()
        .rename(
            columns={
                "pair": "interaction_id",
                "ev_side": "sender_subunits",
                "recipient_side": "receptor_subunits",
            }
        ),
    )


def upstream(p, meta, pre):
    d = pd.read_excel(p.lourenco_xlsx())
    cattle = d[d.Description.str.contains("Bos taurus", na=False)]
    assert len(cattle) == 105
    flags = {
        re.search(r"F\d+", col)[0]: col
        for col in d
        if col.startswith("Found in Sample")
    }
    rows = []
    for i, col in enumerate(d.filter(regex="^Abundances \\(Normalized").columns):
        source = re.search(r"F\d+", col)[0]
        sample = (
            col.split(",")[-1].strip()
            + ("_EV_" if ", EVs," in col else "_cell_")
            + str(i)
        )
        positive = cattle[col].gt(0)
        high = positive & cattle[flags[source]].eq("High")
        rows.append(
            dict(
                sample=sample,
                source=source,
                master_rows=len(cattle),
                positive=positive.sum(),
                positive_high=high.sum(),
                positive_high_two_peptides=(
                    high & cattle["# Unique Peptides"].ge(2)
                ).sum(),
            )
        )
    counts = pd.DataFrame(rows).join(meta, on="sample", validate="1:1")
    assert set(counts["sample"]) == set(meta.index)
    save("fig5_lourenco_bovine_runs", counts)
    lig = read("TableS6_ligand_ranks")
    genes = sorted(lig[lig.bovine].gene)
    ev = pre.loc[genes, meta.compartment == "EV"]
    explant, patients = et.load_hoshino_explants(p, exclude_bovine=False)
    assert len(patients) == 14
    data = pd.DataFrame(
        dict(bladder_mean_rank=ev.mean(axis=1), bladder_detected=ev.gt(0).sum(axis=1))
    )
    for suffix, name in [("_T", "tumor"), ("_AN", "adj_normal")]:
        subset = explant.reindex(genes, fill_value=0)[patients.patient + suffix]
        data[name + "_mean_rank"] = subset.mean(axis=1)
        data[name + "_detected"] = subset.gt(0).sum(axis=1)
    data = data[data.tumor_detected + data.adj_normal_detected > 0]
    assert len(data) == 32
    save(
        "figS3_explant_32orthologs",
        data.sort_values("bladder_mean_rank", ascending=False)
        .rename_axis("gene")
        .reset_index(),
    )
    mo = Path(os.getenv("EV_MORALES_DIR", RAW / "morales2026/suppl"))
    files = [
        f
        for folder in [
            mo,
            p.data_dir / "raw/morales2026/suppl",
            p.raw_paired_dir / "morales2026/suppl",
        ]
        for f in sorted(folder.glob("*MOESM4_*.xlsx"))
    ]
    if not files:
        raise FileNotFoundError(
            "Set EV_MORALES_DIR to the directory containing the MOESM4 workbook"
        )
    raw = pd.read_excel(files[0], sheet_name="Data", usecols=range(42))
    raw = raw[raw.Genes.isin(genes) & raw.Taxonomy.isin(["Human", "BOVIN"])]
    abundance = raw.filter(like=" Abundance").apply(pd.to_numeric, errors="coerce")
    assert abundance.shape[1] == 15
    maxima = abundance.groupby([raw.Genes, raw.Taxonomy]).max()
    calls = []
    for col in maxima:
        vals = maxima[col].unstack().reindex(genes).fillna(0)
        code = vals.Human.gt(0).astype(int) + 2 * vals.BOVIN.gt(0).astype(int)
        calls.append(
            vals.rename(columns={"Human": "human_iBAQ", "BOVIN": "bovine_iBAQ"}).assign(
                line=col.removesuffix(" Abundance"),
                status=code.map(
                    dict(enumerate(["neither", "human_only", "bovine_only", "both"]))
                ),
            )
        )
    calls = pd.concat(calls).rename_axis("gene").reset_index()
    save("fig5_morales_37ligands", calls)
    return {
        "lourenco_" + a + "_high": g.positive_high.mean()
        for a, g in counts.groupby("compartment")
    } | {
        "morales_" + s: int((calls.status == s).sum())
        for s in ["both", "human_only", "bovine_only", "neither"]
    }


def heck(p):
    """I/L-equivalent substring lookup, then count distinct original sequences per run."""
    cache = "figS3_heck_bovine_peptides"
    roots = (
        [Path(os.environ["EV_HECK_PEPTIDE_DIR"])]
        if os.getenv("EV_HECK_PEPTIDE_DIR")
        else [p.raw_paired_dir / "heck", CHECKS]
    )

    def find(pattern):
        return next((f for root in roots for f in sorted(root.rglob(pattern))), None)

    sources = {
        "EV": find("heck_190118*PeptideGroups.txt"),
        "cell": find("heck_181006*PeptideGroups.txt"),
    }
    fasta = [find(key + ".fa.gz") for key in ["UP000009136", "UP000005640"]]
    if not all([*sources.values(), *fasta]):
        if not (RES / ("jev_v7_" + cache + ".csv")).exists():
            print("Optional Heck inputs unavailable. Skipping peptide check.")
            return {}
        print("Reusing deposited Heck summary.")
        table = read("jev_v7_" + cache)
    else:
        rows = {}
        prefixes = set()
        for arm, file in sources.items():
            d = pd.read_csv(
                file,
                sep="\t",
                encoding="latin1",
                low_memory=False,
                usecols=lambda c: (
                    c.startswith("Found in File:")
                    or c in ["Sequence", "Contaminant", "Confidence"]
                ),
            )
            d = d.loc[d.Confidence.eq("High") & d.Sequence.str.len().ge(7)].copy()
            d["seq"] = d.Sequence.str.upper()
            d["il"] = d.seq.str.replace("I", "L", regex=False)
            prefixes.update(d.il.str[:7])
            rows[arm] = d
        # Only check prefixes represented in the observed data. Never collapse
        # two distinct original sequence strings in the reported counts.
        candidates = {}
        for d in rows.values():
            for seq in d.il.unique():
                candidates.setdefault(seq[:7], set()).add(seq)

        def scan(file):
            hits = set()
            with gzip.open(file, "rt") as f:
                proteins = f.read().split("\n>")
            for protein in proteins:
                seq = "".join(protein.splitlines()[1:]).replace("I", "L")
                for i in range(len(seq) - 6):
                    prefix = seq[i : i + 7]
                    if prefix in prefixes:
                        hits.update(
                            x for x in candidates[prefix] if seq.startswith(x, i)
                        )
            return hits

        bov, human = map(scan, fasta)
        results = []
        for arm, d in rows.items():
            cattle = d.il.isin(bov - human)
            both = d.il.isin(bov & human)
            keep = ~d.Contaminant
            flags = d.filter(like="Found in File:").eq("High")
            assert flags.shape[1] == 9
            for i, col in enumerate(flags):
                results.append(
                    dict(
                        arm=arm,
                        line=["HCT116", "HT29", "SW620"][i // 3],
                        source=f"F{i + 1}",
                        run_high_cattle_only=d.loc[
                            cattle & flags[col], "seq"
                        ].nunique(),
                        arm_cattle_only=d.loc[cattle, "seq"].nunique(),
                        arm_unflagged_cattle_only=d.loc[cattle & keep, "seq"].nunique(),
                        arm_shared=d.loc[both, "seq"].nunique(),
                        arm_unflagged_shared=d.loc[both & keep, "seq"].nunique(),
                    )
                )
        table = pd.DataFrame(results)
        save(cache, table)
    return {
        "heck_" + a + "_cattle_only": int(g.arm_cattle_only.iloc[0])
        for a, g in table.groupby("arm")
    }


def policies(p, pre, m, ref, gm, lr, evidence):
    # Reuse the read-only native-Z estimators, never the legacy writers.
    native = runpy.run_path(str(ROOT / "scripts/06_tiered_bovine_sensitivity.py"))
    controls = runpy.run_path(str(ROOT / "scripts/02_analyze.py"))["NOR11"]
    h, _ = et.load_hoshino_cell_lines(p)
    ann = pd.read_csv(p.hoshino_sender_annotation()).set_index("deposit_label")
    solid = ann[
        (ann["class"] == "tumor")
        & ann.confidence.isin(["high", "medium"])
        & ann.tissue_of_origin.ne("blood")
    ]
    solid = solid.loc[solid.index.intersection(h.columns)]
    part = et.partition_bovine_reference(p, lr)
    full = set(part.gene_symbol)
    tier = set(part.loc[part.tier == "Tier1_soluble", "gene_symbol"])
    uro, _ = et.donor_aware_bovine_mask("urothelial cell", ref, part)
    # Mixed donors: apply one common tissue-informed mask to all 108 profiles.
    # Pool healthy groups from represented solid tissues, equal weight per group.
    # Do not impute expression for unmapped origins or use case/control outcomes.
    tissues = set(
        solid.tissue_of_origin.replace(
            {
                "skin": "skin of body",
                "prostate": "prostate gland",
                "adrenal or sympathetic": "adrenal gland",
                "intestine": "large intestine",
            }
        )
    ) & set(gm.tissue)
    valid = ref.loc[:, gm.tissue.isin(tissues)].copy()
    valid.columns = [f"{i} | solid | normal" for i in range(valid.shape[1])]
    common, audit = et.donor_aware_bovine_mask("solid", valid, part)
    save("fig5_solid_mask_audit", audit.assign(tissues="|".join(sorted(tissues))))
    core = h.loc[et.CORE_EV_MARKERS]
    markers = pd.DataFrame(
        dict(core17=core.mean(), core10=core.loc[~core.index.isin(full)].mean())
    )
    result = []
    for policy, bmask, hmask in [
        ("Unmasked", set(), set()),
        ("Tier-1 soluble", tier, tier),
        ("Donor-aware", uro, common),
        ("Standard 642", full, full),
    ]:

        def exclude(x, mask):
            return x.loc[~x.index.isin(mask)]

        paired = native["paired_native"](
            exclude(pre["B"], bmask),
            m["B"],
            exclude(pre["C"], bmask),
            m["C"],
            ref,
            gm,
            lr,
        )
        tumor = native["hoshino_native"](
            exclude(h, hmask), ref, gm, lr, solid.cell_line, controls, markers
        )
        result.append(
            dict(
                policy=policy,
                paired_mask_n=len(bmask),
                hoshino_mask_n=len(hmask),
                **paired,
                **tumor,
                **evidence,
            )
        )
    save("fig5_bovine_evidence_and_policies", pd.DataFrame(result))


def main():
    p = paths()
    print("Loading source matrices", flush=True)
    ref, gm = et.reference(p)
    lr = et.load_pairs(p)
    pre = {}
    m = {}
    pre["B"], m["B"], _ = et.load_lourenco_bladder(p, exclude_bovine=False)
    pre["C"], m["C"], _ = et.load_heck_colorectal(p, exclude_bovine=False)
    mask = et.bovine_set(p)
    q = {k: x.loc[~x.index.isin(mask)] for k, x in pre.items()}
    q["A"], m["A"] = et.load_blochl_aml(p)
    full = {k: score(q[k], m[k], ref, gm, lr) for k in q}
    for k, stem in zip(
        "BCA",
        [
            "bladder_exact_z_categories",
            "colorectal_exact_z_categories",
            "DataS6_blochl_sec_hematopoietic",
        ],
    ):
        old = read(stem)
        if k == "A":
            old = old.query("comparison=='EV_minus_Cell' and score=='Z'").rename(
                columns={"cell_type": "recipient_id", "p_bh": "p_adjusted"}
            )
        tab = full[k].tab
        np.testing.assert_allclose(
            tab[["delta", "q"]],
            old.set_index("recipient_id").loc[
                tab.index, ["scaled_effect", "p_adjusted"]
            ],
            atol=1e-12,
            rtol=0,
        )
    local = bladder(full["B"], m["B"], gm, q["B"], ref, lr)
    lineages(full)
    cross(full, q, m, ref, gm, lr)
    depth(pre["B"], q["B"], m["B"], lr)
    randomizations()
    contributions(q["B"], m["B"], ref, gm, lr, full["B"], local)
    evidence = upstream(p, m["B"], pre["B"])
    evidence.update(heck(p))
    policies(p, pre, m, ref, gm, lr, evidence)


if __name__ == "__main__":
    main()
