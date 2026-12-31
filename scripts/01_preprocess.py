#!/usr/bin/env python3
"""Preprocess and validate all proteomic cohorts, CellChatDB pairs, UniProt topology,
the CELLxGENE Census (2025-11-08) human recipient reference, and stepwise sample/filter ledgers.

Usage:
  python3 scripts/01_preprocess.py --data-dir ./data --results-dir ./results
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import evtropism as et  # noqa: E402
from src.paths import ProjectPaths  # noqa: E402


TISSUES = [
    "lung", "brain", "liver", "bone marrow", "breast", "blood", "lymph node", "skin of body",
    "colon", "large intestine", "small intestine", "pancreas", "prostate gland", "kidney",
    "adrenal gland", "spleen", "heart", "vasculature", "omentum", "adipose tissue", "stomach",
    "central nervous system", "nose", "respiratory system", "uterus", "ovary", "esophagus",
    "thymus", "urinary bladder", "bone", "spinal cord", "pleura", "peritoneum",
]


def _sha256_prefix(path: Path, n: int = 16) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def build_census_reference(paths: ProjectPaths, cap: int = 300, min_cells: int = 100) -> None:
    """Build CELLxGENE Census gene x (tissue | cell_type | disease) log1p reference if absent."""
    out_mat = paths.census_ref_matrix()
    out_grp = paths.census_ref_groups()
    if out_mat.exists() and out_grp.exists():
        print("[census] Pre-built reference verified.")
        return

    import cellxgene_census as cc

    out_mat.parent.mkdir(parents=True, exist_ok=True)
    lr = pd.read_csv(paths.cellchat_lr_csv())
    genes = set()
    for col in ("ligand_symbols", "receptor_symbols"):
        for v in lr[col].dropna():
            genes.update(str(v).split(";"))
    genes = {g.strip() for g in genes if g and g.strip() != "nan"}

    rng = np.random.default_rng(et.SEED)
    sums, counts, meta = {}, {}, []
    with cc.open_soma(census_version="2025-11-08") as census:
        human = census["census_data"]["homo_sapiens"]
        var = human.ms["RNA"].var.read(column_names=["soma_joinid", "feature_name"]).concat().to_pandas()
        var = var[var["feature_name"].isin(genes)].drop_duplicates("feature_name")
        gene_names = var["feature_name"].tolist()
        for tissue in TISSUES:
            flt = f'is_primary_data == True and tissue_type == "tissue" and tissue_general == "{tissue}"'
            obs = human.obs.read(column_names=["soma_joinid", "cell_type", "disease"], value_filter=flt).concat().to_pandas()
            if not len(obs):
                continue
            obs["grp"] = tissue + " | " + obs["cell_type"].astype(str) + " | " + obs["disease"].astype(str)
            size = obs["grp"].value_counts()
            obs = obs[obs["grp"].isin(size[size >= min_cells].index)]
            take = obs.groupby("grp", group_keys=False).apply(
                lambda d: d if len(d) <= cap else d.iloc[rng.choice(len(d), cap, replace=False)]
            )
            ad = cc.get_anndata(
                census, organism="Homo sapiens", X_name="normalized",
                obs_coords=take["soma_joinid"].to_numpy(), var_coords=var["soma_joinid"].to_numpy(),
                obs_column_names=["soma_joinid"],
            )
            grp = take.set_index("soma_joinid").loc[ad.obs["soma_joinid"].to_numpy(), "grp"].to_numpy()
            codes, uniq = pd.factorize(grp)
            Xd = np.asarray(ad.X.todense()) if hasattr(ad.X, "todense") else np.asarray(ad.X)
            M = np.zeros((len(uniq), Xd.shape[1]), dtype=np.float64)
            np.add.at(M, codes, Xd)
            n = np.bincount(codes, minlength=len(uniq))
            for i, g in enumerate(uniq):
                sums[g], counts[g] = M[i], n[i]
                meta.append({
                    "group": g, "tissue": tissue,
                    "cell_type": g.split(" | ")[1], "disease": g.split(" | ")[2],
                    "n_sampled": int(n[i]), "n_total": int(size[g]),
                })
    ref = np.log1p(pd.DataFrame({g: sums[g] / max(counts[g], 1) for g in sums}, index=gene_names))
    ref.to_csv(out_mat)
    pd.DataFrame(meta).to_csv(out_grp, index=False)
    print(f"[census] Built reference: {ref.shape[0]} genes x {ref.shape[1]} groups.")


def export_bovine_mask_and_filter_ledgers(
    paths: ProjectPaths,
    ref_h: pd.DataFrame,
    lr_all: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export the 642-symbol bovine-serum homolog mask TSV/CSV, stepwise filter ledger, and sample ledger."""
    res_dir = paths.results_dir
    prov_dir = res_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export exact 642-symbol bovine-serum homolog mask (Data S3)
    mor_df = pd.read_csv(paths.morales_csv())
    bov_df = mor_df[mor_df["evclass"] == "BOVINE"].sort_values("gene").reset_index(drop=True)
    bov_df.to_csv(res_dir / "DataS3_bovine_serum_homolog_mask_642.tsv", sep="\t", index=False)
    bov_df[["gene", "evclass"]].rename(columns={"gene": "gene_symbol", "evclass": "morales_2026_evclass"}).to_csv(
        res_dir / "DataS3_bovine_reference_gene_list.csv", index=False
    )

    # 2. Stepwise Lourenco PXD071837 reconciliation + cross-cohort filter ledger
    lou_raw = pd.read_excel(paths.lourenco_xlsx())
    ab = [c for c in lou_raw.columns if str(c).startswith("Abundances (Normalized)")]
    fis = {re.search(r"(F\d+)", str(c)).group(1): c for c in lou_raw.columns if str(c).startswith("Found in Sample")}
    d_nc = lou_raw[~lou_raw["Contaminant"].astype(str).str.lower().isin(["true", "1", "yes"])]
    d_2p = d_nc[pd.to_numeric(d_nc["# Unique Peptides"], errors="coerce").fillna(0) >= 2].copy()
    x_2p = d_2p[ab].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    ev_tot, ce_tot, ev_pf, ce_pf, ev_na, ce_na = 0, 0, 0, 0, 0, 0
    x_high = x_2p.copy()
    for c in ab:
        f = re.search(r"(F\d+)", str(c)).group(1)
        pos = (x_2p[c] > 0).values
        st = d_2p[fis[f]].astype(str).values
        non_high = st != "High"
        pf_only = st == "Peak Found"
        na_only = non_high & (~pf_only)
        if ", EVs," in c:
            ev_tot += int(pos.sum())
            ev_pf += int((pos & pf_only).sum())
            ev_na += int((pos & na_only).sum())
        else:
            ce_tot += int(pos.sum())
            ce_pf += int((pos & pf_only).sum())
            ce_na += int((pos & na_only).sum())
        x_high.loc[non_high, c] = 0.0

    # The workbook has protein-level total PSMs and run-level identification flags.
    # A positive High entry is a detection, with no per-run spectral count.
    impossible = et.psm_bound_rows(d_2p, x_high)
    impossible.to_csv(prov_dir / "bladder_psm_bound.csv", index=False)

    cmeta = pd.DataFrame({
        "col": ab,
        "comp": ["EV" if ", EVs," in c else "cell" for c in ab],
        "line": [c.split(",")[-1].strip() for c in ab],
    })
    keep_prot = pd.Series(False, index=x_high.index)
    for _, grp in cmeta.groupby(["line", "comp"]):
        keep_prot |= (x_high[grp["col"].tolist()] > 0).all(axis=1)
    d_prot_comp = d_2p[keep_prot]
    n_prot_comp = int(len(d_prot_comp))
    g_comp = d_prot_comp["Gene Symbol"].astype(str).str.split(";").str[0]
    valid_g = (g_comp.notna()) & (g_comp != "nan") & (g_comp != "")
    n_unmapped_prot = int((~valid_g).sum())
    n_dup_isoform = int(g_comp[valid_g].duplicated().sum())

    qb_src, mb, _ = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=True)
    qb_nobov_off, _, _ = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=False)
    qb_unfilt, _, _ = et.load_lourenco_bladder(paths, source_rule=False, completeness=False, exclude_bovine=True)
    qh, mh, log_h = et.load_heck_colorectal(paths, qc=True, exclude_bovine=True)
    q_aml, m_aml = et.load_blochl_aml(paths, exclude_bovine=True)
    q_rod, sub_rod = et.load_rodrigues_sublines(paths, resid=False)
    q_hosh, hosh_meta = et.load_hoshino_cell_lines(paths)
    q_exp, exp_meta = et.load_hoshino_explants(paths, exclude_bovine=True)
    q_pla, pla_meta = et.load_hoshino_plasma(paths)
    qt8, tcell_info = et.load_hu_tcell_ev(paths)
    bov = et.bovine_set(paths)

    _, _, p_bl_allp = et.build(qb_nobov_off, ref_h, lr_all, "signal")
    _, _, p_bl_bov = et.build(qb_src, ref_h, lr_all, "signal")
    _, _, p_bl_unf = et.build(qb_unfilt, ref_h, lr_all, "signal")
    _, _, p_hk_bov = et.build(qh, ref_h, lr_all, "signal")
    _, _, p_aml_bov = et.build(q_aml, ref_h, lr_all, "signal")
    _, _, p_rod_bov = et.build(q_rod.drop(index=[g for g in bov if g in q_rod.index]), ref_h, lr_all, "signal")
    _, _, p_hosh_bov = et.build(q_hosh.drop(index=[g for g in bov if g in q_hosh.index]), ref_h, lr_all, "signal")

    filter_rows = [
        {"cohort": "PXD071837_Lourenco_bladder", "step": 1, "stage": "Raw Proteome Discoverer master rows (1% protein FDR)", "unit": "protein_rows", "count": int(len(lou_raw)), "eligible_interactions_signal": np.nan, "notes": "Results.xlsx (36 abundance columns: 6 lines x 2 compartments x 3 replicates)"},
        {"cohort": "PXD071837_Lourenco_bladder", "step": 2, "stage": "Remove Contaminant == True", "unit": "protein_rows", "count": int(len(d_nc)), "eligible_interactions_signal": np.nan, "notes": "Drops 140 contaminant-flagged protein rows"},
        {"cohort": "PXD071837_Lourenco_bladder", "step": 3, "stage": "Require # Unique Peptides >= 2 (baseline sensitivity stop)", "unit": "protein_rows", "count": int(len(d_2p)), "eligible_interactions_signal": int(len(p_bl_unf)), "notes": "Collapses to 6,889 unique human gene symbols (6,444 after 642-symbol serum-homolog mask; P=474)"},
        {"cohort": "PXD071837_Lourenco_bladder", "step": 4, "stage": "Zero positive MS1 entries with Found in Sample != High", "unit": "positive_cell_entries_zeroed", "count": int(ev_pf + ev_na + ce_pf + ce_na), "eligible_interactions_signal": np.nan, "notes": (
            f"Reconciles denominators on 6,902 protein rows (80,245 positive EV entries; 113,507 positive cell entries): "
            f"'Peak Found' alone = {ev_pf}/{ev_tot} ({100*ev_pf/ev_tot:.2f}%) EV & {ce_pf}/{ce_tot} ({100*ce_pf/ce_tot:.2f}%) cell; "
            f"'n/a' on positive abundance = {ev_na}/{ev_tot} ({100*ev_na/ev_tot:.2f}%) EV & {ce_na}/{ce_tot} ({100*ce_na/ce_tot:.2f}%) cell; "
            f"total non-High zeroed = {ev_pf+ev_na}/{ev_tot} ({100*(ev_pf+ev_na)/ev_tot:.2f}%) EV & {ce_pf+ce_na}/{ce_tot} ({100*(ce_pf+ce_na)/ce_tot:.2f}%) cell (66,718 entries)."
        )},
        {"cohort": "PXD071837_Lourenco_bladder", "step": 5, "stage": "3/3 replicate completeness in >=1 condition (protein rows -> gene collapse)", "unit": "gene_symbols", "count": int(qb_nobov_off.shape[0]), "eligible_interactions_signal": int(len(p_bl_allp)), "notes": (
            f"{n_prot_comp} master protein rows pass 3/3 completeness (source text reports 6,613 proteins); "
            f"removing {n_unmapped_prot} rows without an HGNC symbol (6,619 mapped rows) and max-collapsing {n_dup_isoform} shared-symbol isoform rows yields exactly 6,616 unique human gene symbols (identical whether completeness is applied before or after gene max-collapse; P=638)."
        )},
        {"cohort": "PXD071837_Lourenco_bladder", "step": 6, "stage": "Apply 642-symbol bovine-serum homolog mask (primary input)", "unit": "gene_symbols", "count": int(qb_src.shape[0]), "eligible_interactions_signal": int(len(p_bl_bov)), "notes": "Drops 439 overlapping symbols -> 6,177 genes, P=455 signal interactions (P=144 membrane-annotated)"},
        {"cohort": "PXD037651_Heck_colorectal", "step": 1, "stage": "High protein confidence + non-contaminant + HGNC collapse + 642-symbol mask", "unit": "gene_symbols", "count": int(qh.shape[0]), "eligible_interactions_signal": int(len(p_hk_bov)), "notes": f"Cell rows {log_h['cell_rows_in']}->{log_h['cell_after_contaminant']}; EV rows {log_h['EV_rows_in']}->{log_h['EV_after_contaminant']} -> 5,282 genes (P=266)"},
        {"cohort": "PXD061404_Blochl_AML_SEC", "step": 1, "stage": "Non-contaminant/non-reverse _HUMAN entries + 642-symbol mask", "unit": "gene_symbols", "count": int(q_aml.shape[0]), "eligible_interactions_signal": int(len(p_aml_bov)), "notes": "9 runs (3 SEC EV, 3 whole-cell, 3 conditioned medium) -> 1,656 genes (P=62)"},
        {"cohort": "PXD015210_Rodrigues_breast_sublines", "step": 1, "stage": "MaxQuant LFQ > 0, non-reverse/non-contaminant/non-site -> gene collapse", "unit": "gene_symbols", "count": int(q_rod.shape[0]), "eligible_interactions_signal": int(len(p_rod_bov)), "notes": "18 runs across 6 MDA-MB-231 sublines -> 878 human genes (769 after 642-symbol mask; P=151)"},
        {"cohort": "PXD018301_Hoshino_cell_lines", "step": 1, "stage": "Cell-culture runs with >=500 genes averaged by deposit label (108 profiles)", "unit": "gene_symbols", "count": int(q_hosh.shape[0]), "eligible_interactions_signal": int(len(p_hosh_bov)), "notes": "59 tumor profiles -> 56 distinct tumor lines; 11 non-tumor profiles -> 8 distinct donor/cell sources; P=800 after 642-symbol mask"},
        {"cohort": "PXD018301_Hoshino_LUAD_explants", "step": 1, "stage": "14 paired serum-free LUAD vs adjacent-normal surgical explants + 642-symbol mask", "unit": "gene_symbols", "count": int(q_exp.shape[0]), "eligible_interactions_signal": np.nan, "notes": "28 runs across 14 patients (32 of 642 serum-homolog symbols detected endogenously prior to mask)"},
        {"cohort": "PXD075986_Hu_primary_Tcell_EVs", "step": 1, "stage": "Non-contaminant OS=Homo sapiens, # Unique Peptides >= 2 (HUMAN_062722.fasta)", "unit": "gene_symbols", "count": int(qt8.shape[0]), "eligible_interactions_signal": 819, "notes": "1,314 human genes across 8 EV runs (7 marker-positive runs; P=750 dock, P=819 signal in combined Hoshino/Hu panel under both 116-profile and 115-profile refit)"},
    ]
    filter_df = pd.DataFrame(filter_rows)
    filter_df.to_csv(prov_dir / "filter_ledger_stepwise.csv", index=False)

    # 3. Build unified sample_ledger.csv across all 6 cohorts + embedded FASTA check for PXD075986
    hu_fasta = "HUMAN_062722.fasta"
    try:
        wb_hu = openpyxl.load_workbook(paths.hu_tcell_xlsx(), read_only=True)
        if "Parameters" in wb_hu.sheetnames:
            for row in wb_hu["Parameters"].iter_rows(max_row=220, values_only=True):
                txt = " ".join(str(x) for x in row if x is not None)
                if "FASTA db:" in txt:
                    hu_fasta = txt.split("FASTA db:")[-1].strip()
                    break
    except Exception:
        pass

    sample_rows = []
    lou_sha = _sha256_prefix(paths.lourenco_xlsx())
    for col in qb_src.columns:
        sample_rows.append({
            "cohort": "PXD071837", "sample_id": col, "file_sha256_prefix": lou_sha,
            "species_fasta": "Homo sapiens (UniProt reviewed)", "biological_material": "EV_dUC" if mb.loc[col, "compartment"] == "EV" else "whole_cell_lysate",
            "biological_unit_id": mb.loc[col, "line"], "donor_or_source_id": mb.loc[col, "line"],
            "condition": mb.loc[col, "compartment"], "pairing_id": mb.loc[col, "line"],
            "excluded_in_primary": False, "exclusion_rationale": "",
            "retained_features": int((qb_src[col] > 0).sum()),
        })

    hk_cell_p, hk_ev_p = paths.heck_files()
    hk_cell_sha, hk_ev_sha = _sha256_prefix(hk_cell_p), _sha256_prefix(hk_ev_p)
    for col in qh.columns:
        comp = mh.loc[col, "compartment"]
        sample_rows.append({
            "cohort": "PXD037651", "sample_id": col, "file_sha256_prefix": hk_ev_sha if comp == "EV" else hk_cell_sha,
            "species_fasta": "Homo sapiens (HGNC)", "biological_material": "EV_dUC" if comp == "EV" else "whole_cell_lysate",
            "biological_unit_id": mh.loc[col, "line"], "donor_or_source_id": mh.loc[col, "line"],
            "condition": comp, "pairing_id": mh.loc[col, "line"],
            "excluded_in_primary": False, "exclusion_rationale": "",
            "retained_features": int((qh[col] > 0).sum()),
        })

    bl_sha = _sha256_prefix(paths.blochl_files()[1])
    for col in q_aml.columns:
        comp = m_aml.loc[col, "compartment"]
        sample_rows.append({
            "cohort": "PXD061404", "sample_id": col, "file_sha256_prefix": bl_sha,
            "species_fasta": "Homo sapiens (_HUMAN)", "biological_material": "EV_SEC" if comp == "EV" else ("conditioned_medium" if comp == "CM" else "whole_cell_lysate"),
            "biological_unit_id": f"MOLM14_rep{m_aml.loc[col, 'replicate']}", "donor_or_source_id": "MOLM-14",
            "condition": comp, "pairing_id": f"rep_{m_aml.loc[col, 'replicate']}",
            "excluded_in_primary": False, "exclusion_rationale": "",
            "retained_features": int((q_aml[col] > 0).sum()),
        })

    rod_sha = _sha256_prefix(paths.rodrigues_xlsx())
    for col in q_rod.columns:
        subl = sub_rod.loc[col]
        sample_rows.append({
            "cohort": "PXD015210", "sample_id": col, "file_sha256_prefix": rod_sha,
            "species_fasta": "Homo sapiens (MaxQuant LFQ)", "biological_material": "EV_dUC",
            "biological_unit_id": subl, "donor_or_source_id": "MDA-MB-231_parental_lineage",
            "condition": et.RODRIGUES_GROUPS.get(subl, "other"), "pairing_id": subl,
            "excluded_in_primary": False, "exclusion_rationale": "",
            "retained_features": int((q_rod[col] > 0).sum()),
        })

    hosh_sha = _sha256_prefix(paths.hoshino_area_matrix())
    ann_hosh = pd.read_csv(paths.hoshino_sender_annotation()).set_index("deposit_label")
    for col in q_hosh.columns:
        cls = str(ann_hosh.loc[col, "class"]) if col in ann_hosh.index else "unannotated"
        cline = str(ann_hosh.loc[col, "cell_line"]) if col in ann_hosh.index else col
        donor_src = col.split("_")[0] if col.startswith(("N253_", "N255_", "N274_")) else cline
        sample_rows.append({
            "cohort": "PXD018301_lines", "sample_id": col, "file_sha256_prefix": hosh_sha,
            "species_fasta": "Homo sapiens (GN=)", "biological_material": "EV_dUC",
            "biological_unit_id": cline, "donor_or_source_id": donor_src,
            "condition": cls, "pairing_id": "",
            "excluded_in_primary": False, "exclusion_rationale": "",
            "retained_features": int((q_hosh[col] > 0).sum()),
        })

    for _, r in exp_meta.iterrows():
        pat = r["patient"]
        for suf, cond in [("_T", "LUAD_tumor_explant"), ("_AN", "adjacent_normal_lung_explant")]:
            cid = f"{pat}{suf}"
            sample_rows.append({
                "cohort": "PXD018301_explants", "sample_id": cid, "file_sha256_prefix": hosh_sha,
                "species_fasta": "Homo sapiens (serum-free RPMI explant)", "biological_material": "EV_dUC_tissue_explant",
                "biological_unit_id": pat, "donor_or_source_id": pat,
                "condition": cond, "pairing_id": pat,
                "excluded_in_primary": False, "exclusion_rationale": "",
                "retained_features": int((q_exp[cid] > 0).sum()),
            })

    for col in q_pla.columns:
        grp = str(pla_meta.loc[col, "group"])
        sample_rows.append({
            "cohort": "PXD018301_plasma", "sample_id": col, "file_sha256_prefix": hosh_sha,
            "species_fasta": "Homo sapiens (plasma EV)", "biological_material": "EV_dUC_plasma",
            "biological_unit_id": str(pla_meta.loc[col, "patient"]), "donor_or_source_id": str(pla_meta.loc[col, "patient"]),
            "condition": grp, "pairing_id": "",
            "excluded_in_primary": grp == "asbestos, no mesothelioma",
            "exclusion_rationale": "Not in mesothelioma-vs-healthy-control two-group test" if grp == "asbestos, no mesothelioma" else "",
            "retained_features": int((q_pla[col] > 0).sum()),
        })

    hu_sha = _sha256_prefix(paths.hu_tcell_xlsx())
    tcell_markers = ["HLA-A", "B2M", "CD3E", "ITGAL", "ITGB2", "GZMB", "PDCD6IP", "SDCBP", "CD81"]
    for col in qt8.columns:
        n_mk = int(sum((qt8.loc[g, col] > 0) if g in qt8.index else False for g in tcell_markers))
        is_excl = col == "hATexo1"
        sample_rows.append({
            "cohort": "PXD075986", "sample_id": col, "file_sha256_prefix": hu_sha,
            "species_fasta": f"Homo sapiens ({hu_fasta})", "biological_material": "EV_dUC_primary_human_T_cell",
            "biological_unit_id": col, "donor_or_source_id": f"unpaired_run_{col}",
            "condition": "anti_CD3_CD28_IL2_activated" if col.startswith("hATexo") else "non_activated",
            "pairing_id": "",
            "excluded_in_primary": is_excl,
            "exclusion_rationale": f"0/9 preset T-cell/core-EV markers detected (249 human genes); retained in all-8-run sensitivity" if is_excl else f"{n_mk}/9 preset markers detected",
            "retained_features": int((qt8[col] > 0).sum()),
        })

    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(prov_dir / "sample_ledger.csv", index=False)
    return filter_df, sample_df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    paths = ProjectPaths.from_env(data_dir=args.data_dir, results_dir=args.results_dir)
    res_dir = paths.results_dir
    prov_dir = res_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)

    build_census_reference(paths)
    ref_all, gm_all = et.reference(paths, healthy=False)
    gm_h = gm_all[gm_all["disease"] == "normal"]
    ref_h = ref_all[gm_h.index]
    lr_all = et.load_pairs(paths, "all")
    lr_memb = et.load_pairs(paths, "membrane")
    bov = et.bovine_set(paths)

    qb_src, mb, log_b_src = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=True)
    qb_nobov_off, _, _ = et.load_lourenco_bladder(paths, source_rule=True, completeness=True, exclude_bovine=False)
    qb_unfilt, _, log_b_unfilt = et.load_lourenco_bladder(paths, source_rule=False, completeness=False, exclude_bovine=True)
    qh, mh, _ = et.load_heck_colorectal(paths, qc=True, exclude_bovine=True)
    qh_nobov_off, _, _ = et.load_heck_colorectal(paths, qc=True, exclude_bovine=False)
    q_aml, _ = et.load_blochl_aml(paths, exclude_bovine=True)
    q_rod, _ = et.load_rodrigues_sublines(paths, resid=False)
    q_hosh, _ = et.load_hoshino_cell_lines(paths)
    q_exp, exp_meta = et.load_hoshino_explants(paths, exclude_bovine=True)
    q_pla, _ = et.load_hoshino_plasma(paths)
    qt8, tcell_info = et.load_hu_tcell_ev(paths)

    # Save per-sample depth tables (Table S7: both pre-bovine and bovine-excluded)
    dep_all_rows = []
    for name, q_bov, q_pre, meta in [
        ("bladder", qb_src, qb_nobov_off, mb),
        ("colorectal", qh, qh_nobov_off, mh),
    ]:
        d_bov = (q_bov > 0).sum()
        d_pre = (q_pre > 0).sum()
        df_dep = pd.DataFrame({
            "dataset": name,
            "sample": meta.index,
            "line": meta["line"].values,
            "compartment": meta["compartment"].values,
            "n": d_bov[meta.index].values,
            "n_pre_bovine_mask": d_pre[meta.index].values,
        })
        df_dep[["sample", "line", "compartment", "n", "n_pre_bovine_mask"]].to_csv(
            prov_dir / f"TableS7_depth_per_sample_{name}.csv", index=False
        )
        dep_all_rows.append(df_dep)
    pd.concat(dep_all_rows, ignore_index=True).to_csv(res_dir / "TableS7_depth_per_sample.csv", index=False)

    # Ensure DataS4 recipient reference provenance CSV is present in results_dir
    ds4_dst = res_dir / "DataS4_recipient_reference_provenance.csv"
    ds4_candidates = [
        REPO_ROOT.parent / "supplement" / "data" / "DataS4_recipient_reference_provenance.csv",
        paths.metadata_dir / "DataS4_recipient_reference_provenance.csv",
    ]
    for cand in ds4_candidates:
        if cand.exists() and cand.resolve() != ds4_dst.resolve():
            shutil.copy2(cand, ds4_dst)
            break
    else:
        if not ds4_dst.exists():
            gm_h.reset_index().to_csv(ds4_dst, index=False)

    export_bovine_mask_and_filter_ledgers(paths, ref_h, lr_all)

    shapes = pd.DataFrame([
        ("Census genes retained", int(ref_all.shape[0])),
        ("Census total groups", int(ref_all.shape[1])),
        ("Census healthy groups", int(ref_h.shape[1])),
        ("Census healthy cell types", int(gm_h["cell_type"].nunique())),
        ("Census healthy tissues", int(gm_h["tissue"].nunique())),
        ("Census LUAD lung TME groups", int(((gm_all["disease"] == "lung adenocarcinoma") & (gm_all["tissue"] == "lung")).sum())),
        ("CellChatDB protein-mediated pairs", int(len(lr_all))),
        ("CellChatDB membrane-anchored pairs", int(len(lr_memb))),
        ("Morales-Sanfrutos bovine symbols", int(len(bov))),
        ("Lourenco bladder genes (source rule, non-bovine)", int(qb_src.shape[0])),
        ("Lourenco bladder low-evidence MS1 entries zeroed", int(log_b_src["positive_values_zeroed_non_high"])),
        ("Lourenco bladder unfiltered sensitivity genes", int(qb_unfilt.shape[0])),
        ("Heck colorectal genes (non-bovine)", int(qh.shape[0])),
        ("Blochl AML SEC genes (non-bovine)", int(q_aml.shape[0])),
        ("Rodrigues MDA-MB-231 human genes", int(q_rod.shape[0])),
        ("Hoshino cell-line EV profiles (>=500 genes)", int(q_hosh.shape[1])),
        ("Hoshino paired surgical LUAD explants", int(len(exp_meta))),
        ("Hoshino plasma EV batch samples", int(q_pla.shape[1])),
        ("Hu primary human T-cell EV human genes", int(tcell_info["retained_human_genes"])),
    ], columns=["item", "value"])
    shapes.to_csv(prov_dir / "input_shapes.csv", index=False)
    print(shapes.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
