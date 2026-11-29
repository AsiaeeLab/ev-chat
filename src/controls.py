"""Sensitivity controls, depth thinning, receptor-slot permutation nulls, and confounder checks."""
from __future__ import annotations

from itertools import product
import numpy as np
import pandas as pd
from scipy import stats

from . import evtropism as et
from .paths import ProjectPaths


def common_gene_ranks(q: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Keep genes detected in >=1 EV and >=1 whole-cell replicate of every line; recompute ranks."""
    keep = pd.Series(True, index=q.index)
    for l in sorted(set(meta["line"])):
        ev = meta.index[(meta["line"] == l) & (meta["compartment"] == "EV")]
        ce = meta.index[(meta["line"] == l) & (meta["compartment"] == "cell")]
        keep &= (q[ev] > 0).any(axis=1) & (q[ce] > 0).any(axis=1)
    qa = q[keep]
    return qa.where(qa > 0).rank(axis=0, pct=True).fillna(0.0)


def thin_to_ev_depth(q: pd.DataFrame, meta: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Randomly thin each whole-cell sample to its cell line's mean EV depth and rerank."""
    qd = q.copy()
    depth = (q > 0).sum()
    for l in sorted(set(meta["line"])):
        ev = meta.index[(meta["line"] == l) & (meta["compartment"] == "EV")]
        ce = meta.index[(meta["line"] == l) & (meta["compartment"] == "cell")]
        target = int(depth[ev].mean())
        for c in ce:
            d = q.index[q[c] > 0]
            if len(d) > target:
                drop_genes = rng.choice(d, len(d) - target, replace=False)
                qd.loc[drop_genes, c] = 0.0
    return qd.where(qd > 0).rank(axis=0, pct=True).fillna(0.0)


def run_depth_thinning_suite(
    q: pd.DataFrame,
    meta: pd.DataFrame,
    ref: pd.DataFrame,
    gm: pd.DataFrame,
    lr: pd.DataFrame,
    n_draws: int = 20,
    seed: int = et.SEED,
) -> pd.DataFrame:
    """Run N_draws whole-cell depth thinnings under standardized Z and specificity S."""
    rows = []
    for draw in range(n_draws):
        rng = np.random.default_rng(seed + draw)
        qt = thin_to_ev_depth(q, meta, rng)
        for scorer in ("Z", "S"):
            M, pairs = et.score_groups(qt, ref, lr, scorer)
            C = et.to_categories(M, gm)
            t = et.line_tests(C, meta, f"depth_thinning_{scorer}")
            t_ok = t[t["status"] == "ok"]
            rows.append({
                "dataset": "bladder",
                "ligand_set": "all",
                "score": scorer,
                "draw": draw,
                "n_interactions": int(len(pairs)),
                "n_sig_BH": int((t_ok["p_adjusted"] < 0.05).sum()),
                "median_abs_effect": float(t_ok["scaled_effect"].abs().median()),
            })
    return pd.DataFrame(rows)


def run_sign_flip_exact(
    M_cat: pd.DataFrame,
    meta: pd.DataFrame,
) -> dict:
    """Exact 2^n sign-flip randomization test across independent cell-line contrasts."""
    lines = sorted(set(meta["line"]))
    n = len(lines)
    ev = [meta.index[(meta["line"] == l) & (meta["compartment"] == "EV")] for l in lines]
    ce = [meta.index[(meta["line"] == l) & (meta["compartment"] == "cell")] for l in lines]
    D = np.array([M_cat.loc[e].mean(0).values - M_cat.loc[c].mean(0).values for e, c in zip(ev, ce)])
    obs_mean = np.abs(D.mean(0))
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    null_means = np.abs((signs @ D) / n)
    p_exact = (null_means >= obs_mean[None, :] - 1e-12).mean(axis=0)
    q_bh = et.bh(p_exact)
    unanimous = int((np.abs(np.sign(D).sum(0)) == n).sum())
    return {
        "n_categories": int(D.shape[1]),
        "n_unanimous_all_lines": unanimous,
        "n_sig_exact_bh5": int((q_bh < 0.05).sum()),
        "min_exact_p": float(p_exact.min()),
    }


def run_mapping_null(
    paths: ProjectPaths,
    ref: pd.DataFrame,
    gm: pd.DataFrame,
    n_draws: int = 499,
    seed: int = et.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Permute receptor profiles across interaction slots (unrestricted & within-class)."""
    qb, mb, _ = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=True)
    qh, mh, _ = et.load_heck_colorectal(paths, qc=True, exclude_bovine=True)
    lr = et.load_pairs(paths, "all")

    cats = sorted(set(gm["cell_type"]))
    cat_ix = pd.Categorical(gm.loc[ref.columns, "cell_type"], categories=cats).codes
    nc = len(cats)

    def _prep(q, meta):
        L, R, pairs = et.build(q, ref, lr, "signal")
        return {"Lz": et.zs(L), "Rz": et.zs(R), "meta": meta, "pairs": pairs.reset_index(drop=True)}

    def _to_cat(M):
        out = np.zeros((M.shape[0], nc))
        for j in range(nc):
            out[:, j] = M[:, cat_ix == j].mean(1)
        return out

    def _summarize(M, meta, detail=False):
        C = _to_cat(M)
        lines = sorted(set(meta["line"]))
        ev = np.array([(meta["line"] == l).values & (meta["compartment"] == "EV").values for l in lines])
        ce = np.array([(meta["line"] == l).values & (meta["compartment"] == "cell").values for l in lines])
        d = np.array([C[e].mean(0) - C[c].mean(0) for e, c in zip(ev, ce)])
        n = len(lines)
        m, sd = d.mean(0), d.std(0, ddof=1)
        t = m / (sd / np.sqrt(n))
        p = 2 * stats.t.sf(np.abs(t), n - 1)
        var = np.array([np.var(C[k], axis=0, ddof=1) for k in list(ev) + list(ce)])
        tau = np.sqrt(var.mean(0))
        eff = np.divide(m, tau, out=np.zeros_like(m), where=tau > 0)
        q = et.bh(p)
        same = np.abs(np.sign(d).sum(0)) == n
        out = {
            "n_significant_BH": int((q < 0.05).sum()),
            "median_abs_effect": float(np.median(np.abs(eff))),
            "same_direction_all_lines": int(same.sum()),
        }
        return (out, {"effect": eff, "mean": m, "p_adj": q}) if detail else out

    def _permute(P, classes, rng, mode):
        if mode == "unrestricted":
            return rng.permutation(P)
        p = np.arange(P)
        for c in np.unique(classes):
            ix = np.flatnonzero(classes == c)
            p[ix] = rng.permutation(ix)
        return p

    data = {"bladder": _prep(qb, mb), "colorectal": _prep(qh, mh)}
    rows, draws = [], []

    # Bladder own interactions
    a = data["bladder"]
    L, R = a["Lz"], a["Rz"]
    P = L.shape[1]
    cls = a["pairs"]["class"].to_numpy()
    Z_obs, _ = et.exact_z(L, R)
    obs = _summarize(Z_obs, a["meta"])
    for mode in ("unrestricted", "within_class"):
        rng = np.random.default_rng(seed)
        for k in range(n_draws):
            ix = _permute(P, cls, rng, mode)
            Zk, _ = et.exact_z(L, R[:, ix])
            draws.append({"analysis": "bladder_own_interactions", "null": mode, "draw": k, **_summarize(Zk, a["meta"])})
    for metric, o in obs.items():
        for mode in ("unrestricted", "within_class"):
            v = np.array([d[metric] for d in draws if d["analysis"] == "bladder_own_interactions" and d["null"] == mode], float)
            rows.append({
                "analysis": "bladder_own_interactions", "null": mode, "metric": metric,
                "observed": o, "null_median": float(np.median(v)),
                "null_q025": float(np.quantile(v, 0.025)), "null_q975": float(np.quantile(v, 0.975)),
                "upper_tail": float((np.sum(v >= o) + 1) / (len(v) + 1)), "n_draws": len(v),
            })

    # Shared interactions across bladder & colorectal
    keyc = ["pair", "class", "ev_side", "recipient_side"]
    keys = {n: [tuple(x) for x in d["pairs"][keyc].to_numpy()] for n, d in data.items()}
    common = sorted(set(keys["bladder"]) & set(keys["colorectal"]))
    pos = {n: np.array([keys[n].index(x) for x in common]) for n in data}
    l1, r1 = data["bladder"]["Lz"][:, pos["bladder"]], data["bladder"]["Rz"][:, pos["bladder"]]
    l2, r2 = data["colorectal"]["Lz"][:, pos["colorectal"]], data["colorectal"]["Rz"][:, pos["colorectal"]]
    Pc = len(common)
    clsc = np.array([x[1] for x in common])

    def _cross(ix):
        Z1, _ = et.exact_z(l1, r1[:, ix])
        Z2, _ = et.exact_z(l2, r2[:, ix])
        s1, v1 = _summarize(Z1, data["bladder"]["meta"], True)
        s2, v2 = _summarize(Z2, data["colorectal"]["meta"], True)
        return {
            "effect_rho": float(stats.spearmanr(v1["effect"], v2["effect"]).statistic),
            "raw_change_rho": float(stats.spearmanr(v1["mean"], v2["mean"]).statistic),
            "same_sign": float(np.mean(np.sign(v1["effect"]) == np.sign(v2["effect"]))),
            "bladder_sig": s1["n_significant_BH"],
            "colorectal_sig": s2["n_significant_BH"],
        }

    obs_c = _cross(np.arange(Pc))
    for mode in ("unrestricted", "within_class"):
        rng = np.random.default_rng(seed + 1)
        for k in range(n_draws):
            draws.append({"analysis": "common_interactions", "null": mode, "draw": k, **_cross(_permute(Pc, clsc, rng, mode))})
    for metric, o in obs_c.items():
        for mode in ("unrestricted", "within_class"):
            v = np.array([d[metric] for d in draws if d["analysis"] == "common_interactions" and d["null"] == mode], float)
            rows.append({
                "analysis": "common_interactions", "null": mode, "metric": metric,
                "observed": o, "null_median": float(np.median(v)),
                "null_q025": float(np.quantile(v, 0.025)), "null_q975": float(np.quantile(v, 0.975)),
                "upper_tail": float((np.sum(v >= o) + 1) / (len(v) + 1)), "n_draws": len(v),
            })

    summary = pd.DataFrame(rows)
    summary["n_interactions"] = np.where(summary["analysis"] == "common_interactions", Pc, P)
    return summary, pd.DataFrame(draws)


def compute_rodrigues_pc1_diagnostic(q_sub_raw: pd.DataFrame, sub_grp: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Compute proteome PC1 vs canonical core-EV marker abundance and brain-tropic DE attenuation."""
    X_sub = q_sub_raw.T.values
    X_sub_c = X_sub - X_sub.mean(axis=0, keepdims=True)
    U_sub, svals_sub, _ = np.linalg.svd(X_sub_c, full_matrices=False)
    var_exp = (svals_sub ** 2) / (svals_sub ** 2).sum()

    core_present = [c for c in et.CORE_EV_MARKERS if c in q_sub_raw.index]
    core_mean = q_sub_raw.loc[core_present].mean(axis=0).values
    pc1 = U_sub[:, 0] * svals_sub[0]
    if np.corrcoef(pc1, core_mean)[0, 1] < 0:
        pc1 = -pc1
    r_pc1_core, p_pc1_core = stats.pearsonr(pc1, core_mean)

    brain_mask = sub_grp.isin(["831_brain_tropic", "Yoneda_brain_tropic"]).values
    p_raw = np.array([
        stats.ttest_ind(q_sub_raw.iloc[i, brain_mask], q_sub_raw.iloc[i, ~brain_mask]).pvalue
        for i in range(len(q_sub_raw))
    ])
    X_j = np.column_stack([np.ones(len(brain_mask)), brain_mask.astype(float), core_mean - core_mean.mean()])
    XtX_j = np.linalg.inv(X_j.T @ X_j)
    B_j = XtX_j @ (X_j.T @ q_sub_raw.values.T)
    R_j = q_sub_raw.values.T - X_j @ B_j
    se_j = np.sqrt(((R_j ** 2).sum(axis=0) / (len(brain_mask) - 3)) * XtX_j[1, 1])
    p_joint = np.where(
        se_j > 0,
        2 * stats.t.sf(np.abs(B_j[1] / np.where(se_j > 0, se_j, 1.0)), df=len(brain_mask) - 3),
        1.0,
    )

    q_subline_means = q_sub_raw.T.groupby(sub_grp.values).mean().T
    sub_brain = np.array([g in ("831_brain_tropic", "Yoneda_brain_tropic") for g in q_subline_means.columns])
    p_subline = np.array([
        stats.ttest_ind(q_subline_means.iloc[i, sub_brain], q_subline_means.iloc[i, ~sub_brain]).pvalue
        for i in range(len(q_subline_means))
    ])
    pc1_sub_df = pd.DataFrame({"pc1": pc1, "core": core_mean}, index=sub_grp.values).groupby(level=0).mean()
    r_pc1_sub, p_pc1_sub = stats.pearsonr(pc1_sub_df["pc1"], pc1_sub_df["core"])

    # Non-marker PCA check (excluding all CORE_EV_MARKERS from SVD input to rule out shared-feature circularity)
    non_core_genes = [g for g in q_sub_raw.index if g not in et.CORE_EV_MARKERS]
    X_nc = q_sub_raw.loc[non_core_genes].T.values
    X_nc_c = X_nc - X_nc.mean(axis=0, keepdims=True)
    U_nc, sv_nc, _ = np.linalg.svd(X_nc_c, full_matrices=False)
    var_nc = (sv_nc ** 2) / (sv_nc ** 2).sum()
    pc1_nc = U_nc[:, 0] * sv_nc[0]
    if np.corrcoef(pc1_nc, core_mean)[0, 1] < 0:
        pc1_nc = -pc1_nc
    r_nc_core, p_nc_core = stats.pearsonr(pc1_nc, core_mean)

    bh_raw = et.bh(np.where(np.isfinite(p_raw), p_raw, 1.0))
    bh_joint = et.bh(np.where(np.isfinite(p_joint), p_joint, 1.0))
    bh_sub = et.bh(np.where(np.isfinite(p_subline), p_subline, 1.0))

    pc1_df = pd.DataFrame({
        "sample": q_sub_raw.columns,
        "subline": sub_grp.values,
        "tropism_group": [et.RODRIGUES_GROUPS.get(g, "other") for g in sub_grp.values],
        "pc1_score": pc1,
        "pc1_nonmarker_score": pc1_nc,
        "core_ev_marker_mean_rank": core_mean,
        "detected_proteins": (q_sub_raw > 0).sum(axis=0).values,
    })
    stats_dict = {
        "pc1_var_pct": float(var_exp[0] * 100.0),
        "r_pc1_core": float(r_pc1_core),
        "p_pc1_core": float(p_pc1_core),
        "r_pc1_subline": float(r_pc1_sub),
        "p_pc1_subline": float(p_pc1_sub),
        "pc1_nonmarker_var_pct": float(var_nc[0] * 100.0),
        "r_pc1_nonmarker_core": float(r_nc_core),
        "p_pc1_nonmarker_core": float(p_nc_core),
        "n_core_markers": len(core_present),
        "brain_de_raw18": int((bh_raw < 0.05).sum()),
        "brain_de_joint18": int((bh_joint < 0.05).sum()),
        "brain_de_subline6": int((bh_sub < 0.05).sum()),
    }
    return pc1_df, stats_dict
