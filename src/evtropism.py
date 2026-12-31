"""Core EV-to-recipient compatibility scoring, cohort loaders, and statistical inference.

Interaction modes per CellChatDB pair (A = ligand side, B = receptor side):
  signal  EV preparation supplies ligand A, recipient expresses receptor B
  dock    EV preparation supplies surface receptor/adhesion B, recipient supplies A

Scoring conventions:
  sender availability     Within-sample percentile rank among detected proteins (0 = absent)
  gene collapse           Maximum normalized abundance across isoforms/rows sharing a symbol
  complex rule            Minimum subunit availability before scoring (complex-limiting rule)
  recipient availability  log(1 + mean normalized scRNA-seq count) per tissue-cell group
  exact standardized Z    sqrt(P - 1) * Pearson correlation across P interaction pairs after
                          per-pair standardization (clipped to [-3, 3])
  non-negative A          Mean over P pairs of sender availability * max-scaled recipient
                          expression
  specificity residual S  Two-way row- and column-centered log(max(A, 1e-12))
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .paths import ProjectPaths

CLASSES = ["Secreted Signaling", "Cell-Cell Contact", "ECM-Receptor"]
CORE_EV_MARKERS = [
    "CD9", "CD81", "CD63", "SDCBP", "PDCD6IP", "TSG101", "FLOT1", "FLOT2",
    "HSPA8", "HSP90AB1", "IST1", "VPS4B", "CHMP4B", "ANXA2", "ACTB", "MSN", "RAP1B",
]
RODRIGUES_GROUPS = {
    "MDA_parental": "parental",
    "1833_bone_tropic": "bone",
    "4173_lung_tropic": "lung",
    "4175_lung_tropic": "lung",
    "831_brain_tropic": "brain",
    "Yoneda_brain_tropic": "brain",
}
SEED = 20261111

NAVY = "#1B4F72"
ORANGE = "#D96B27"
TEAL = "#148F77"
PURPLE = "#5B4B8A"
LBLUE = "#85C1E9"
GRAY = "#7F8C8D"
LGRAY = "#D5DBDB"
INK = "#1F2D35"

LINEAGE_KEYS = [
    ("T and NK cells", (
        r"\bt cell", r"\bt-cell", r"thymocyte", r"t-regulatory", r"\bt-helper",
        r"natural killer", r"\bnk cell", r"innate lymphoid", r"\bilc\b",
        r"mucosal invariant", r"\bnkt\b", r"\bt follicular", r"lymphocyte",
    )),
    ("B and plasma cells", (
        r"\bb cell", r"\bb-1 b", r"plasma cell", r"plasmablast", r"\bpre-b", r"\bbe cell",
    )),
    ("Myeloid cells", (
        r"macrophage", r"monocyte", r"microglial", r"kupffer", r"dendritic",
        r"neutrophil", r"granulocyte", r"mast cell", r"eosinophil", r"basophil",
        r"langerhans", r"osteoclast", r"myeloid",
    )),
    ("Epithelial cells", (
        r"epithel", r"cyte of", r"keratinocyte", r"enterocyte", r"colonocyte",
        r"goblet", r"serous cell", r"secretory cell", r"ciliated", r"club cell",
        r"podocyte", r"hepatocyte", r"acinar", r"basal cell", r"luminal",
        r"pneumocyte", r"alveolar type(?!.*fibroblast)", r"mucus secreting", r"deuterosomal",
        r"ionocyte", r"tuft cell", r"brush cell", r"duct cell", r"collecting duct",
        r"sebaceous",
    )),
    ("Endothelial cells", (r"endothel", r"vasa recta", r"capillary", r"lymphangio")),
    ("Fibroblast, stromal and muscle", (
        r"fibroblast", r"stromal", r"pericyte", r"myocyte", r"muscle",
        r"chondrocyte", r"osteoblast", r"adipocyte", r"mesenchymal",
        r"smooth muscle", r"myofibroblast", r"stellate",
    )),
    ("Neural and glial cells", (
        r"neuron", r"glial", r"astrocyte", r"oligodendrocyte", r"neural",
        r"bergmann", r"purkinje", r"retzius", r"amacrine", r"horizontal cell", r"schwann",
    )),
]


def lineage(name: str) -> str:
    """Assign broad recipient lineage from a Cell Ontology label using boundary-safe regexes."""
    s = " " + str(name).lower() + " "
    for lab, keys in LINEAGE_KEYS:
        if any(re.search(k, s) for k in keys):
            return lab
    return "Other"


def clean_ct_label(s: str) -> str:
    """Concise display label for long Cell Ontology terms in plots."""
    rep = {
        "central nervous system macrophage": "CNS macrophage",
        "endothelial cell of lymphatic vessel": "Lymphatic endothelial cell",
        "pulmonary artery endothelial cell": "Pulmonary artery endothelial cell",
        "CD8-positive, alpha-beta T cell": "CD8+ αβ T cell",
        "CD4-positive, alpha-beta T cell": "CD4+ αβ T cell",
        "CD4-positive, alpha-beta memory T cell": "CD4+ memory T cell",
        "CD4-positive, alpha-beta cytotoxic T cell": "CD4+ cytotoxic T cell",
        "conventional dendritic cell": "Conventional dendritic cell",
        "plasmacytoid dendritic cell": "Plasmacytoid dendritic cell",
        "natural killer cell": "Natural killer cell",
        "classical monocyte": "Classical monocyte",
        "non-classical monocyte": "Non-classical monocyte",
        "alveolar macrophage": "Alveolar macrophage",
        "elicited macrophage": "Elicited macrophage",
        "microglial cell": "Microglial cell",
        "Kupffer cell": "Kupffer cell",
        "neutrophil": "Neutrophil",
        "macrophage": "Macrophage",
        "monocyte": "Monocyte",
        "dendritic cell": "Dendritic cell",
        "B cell": "B cell",
        "T cell": "T cell",
        "regulatory T cell": "Regulatory T cell",
        "natural T-regulatory cell": "Natural Treg cell",
        "vein endothelial cell": "Vein endothelial cell",
        "endothelial cell": "Endothelial cell",
        "fibroblast": "Fibroblast",
        "malignant cell": "Malignant cell",
        "epithelial cell of lung": "Lung epithelial cell",
        "pulmonary alveolar type 2 cell": "Alveolar type 2 cell",
    }
    if s in rep:
        return rep[s]
    return s[0].upper() + s[1:]


def _ranks(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(df > 0).rank(axis=0, pct=True).fillna(0.0)


def bovine_set(paths: ProjectPaths) -> set[str]:
    """Return 642 bovine serum homolog gene symbols from Morales-Sanfrutos et al. (2026)."""
    exp_df = pd.read_csv(paths.morales_csv()).set_index("gene")
    return set(exp_df.index[exp_df["evclass"] == "BOVINE"].astype(str))


def membrane_set(paths: ProjectPaths) -> set[str]:
    """Return human gene symbols with >=1 transmembrane span or GPI anchor in UniProt."""
    u = pd.read_csv(paths.uniprot_topology_tsv(), sep="\t")
    keep = (u["n_transmem"].fillna(0) > 0) | (u["has_gpi_anchor"].fillna(False).astype(bool))
    return set(u.loc[keep, "gene_symbol"].dropna().astype(str))


def load_pairs(paths: ProjectPaths, ligand_set: str = "all") -> pd.DataFrame:
    """Load curated CellChatDB protein-mediated ligand-receptor pairs."""
    lr = pd.read_csv(paths.cellchat_lr_csv())
    lr = lr[lr["annotation"].isin(CLASSES)].reset_index(drop=True)
    if ligand_set == "membrane":
        memb = membrane_set(paths)
        ok = lr["ligand_symbols"].astype(str).apply(lambda s: all(x in memb for x in s.split(";")))
        lr = lr[ok].reset_index(drop=True)
    elif ligand_set == "membrane_receptor":
        memb = membrane_set(paths)
        ok = lr["receptor_symbols"].astype(str).apply(lambda s: all(x in memb for x in s.split(";")))
        lr = lr[ok].reset_index(drop=True)
    return lr


def reference(paths: ProjectPaths, healthy: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CELLxGENE Census group-level log1p reference matrix and metadata."""
    ref = pd.read_csv(paths.census_ref_matrix(), index_col=0).groupby(level=0).max()
    gm = pd.read_csv(paths.census_ref_groups()).set_index("group")
    gm = gm.loc[[g for g in ref.columns if g in gm.index]]
    if healthy:
        gm = gm[gm["disease"] == "normal"]
    return ref[gm.index], gm


def partition_bovine_reference(paths: ProjectPaths, lr: pd.DataFrame) -> pd.DataFrame:
    """Partition Data S3 by annotated TM/GPI topology or core-EV panel membership."""
    catalog = pd.read_csv(paths.results_dir / "DataS3_bovine_reference_gene_list.csv")
    genes = catalog.gene_symbol
    if genes.isna().any() or not genes.is_unique:
        raise ValueError("Data S3 requires one row per gene symbol")
    subunits = pd.concat([lr.ligand_symbols, lr.receptor_symbols]).str.split(";").explode()
    membrane = genes.isin(membrane_set(paths))
    core = genes.isin(CORE_EV_MARKERS)
    return pd.DataFrame({
        "gene_symbol": genes,
        "tier": np.where(membrane | core, "Tier2_membrane_coreEV", "Tier1_soluble"),
        "has_tm_gpi": membrane, "is_core_ev_17": core, "in_cellchatdb": genes.isin(subunits),
    })


def donor_aware_bovine_mask(
    donor_cell_type, recipient_gene_expr, bovine_partition_df, expr_threshold=0.1,
    rescue_tiers=("Tier2_membrane_coreEV",),
) -> tuple[set[str], pd.DataFrame]:
    """Return excluded sender symbols and a per-catalog-symbol decision table.

    Pass the gene-by-group matrix from reference() (log1p mean library fractions).
    Healthy groups with an exact cell-type label take precedence over substring
    matches. Plain cell-type columns are also accepted in the same units.
    Each matched group has equal weight in mean log1p expression per 10,000.
    Missing genes stay masked. With rescue_tiers=None every tier is eligible.
    """
    if not np.isfinite(expr_threshold) or expr_threshold < 0:
        raise ValueError("expr_threshold must be finite and nonnegative")
    query = donor_cell_type.strip().casefold().replace("-", " ")
    if not query:
        raise ValueError("donor_cell_type must be nonempty")
    # Group IDs in the deposit are 'tissue | cell type | disease'. Never
    # match against the tissue or disease portion of the identifier.
    labels = {}
    for group in recipient_gene_expr.columns.unique():
        parts = [part.strip() for part in group.split("|")]
        if len(parts) == 1:
            label = parts[0]
        elif len(parts) == 3 and parts[2] == "normal":
            label = parts[1]
        else:
            continue
        labels[group] = label.casefold().replace("-", " ")
    matched = [group for group, label in labels.items() if label == query]
    if not matched:
        # The bladder atlas uses 'basal/intermediate/umbrella cell of urothelium'.
        term = "urotheli" if query == "urothelial cell" else query
        pattern = re.compile(r"\b" + re.escape(term))
        matched = [group for group, label in labels.items() if pattern.search(label)]
    if not matched:
        raise ValueError(f"No healthy atlas group matched {donor_cell_type!r}")

    audit = bovine_partition_df.set_index("gene_symbol", verify_integrity=True).copy()
    expr = recipient_gene_expr.loc[:, matched].reindex(audit.index)
    audit["donor_cell_type"] = donor_cell_type
    audit["n_atlas_groups"] = expr.shape[1]
    audit["mean_log1p_fraction"] = expr.mean(axis=1)
    # Undo the deposited group log before changing units. No re-normalization
    # over the restricted gene panel, and no change to recipient Z inputs.
    mean_expr = np.log1p(10_000 * np.expm1(expr)).mean(axis=1)
    audit["mean_log1p_per_10k"] = mean_expr
    audit["expr_threshold"] = expr_threshold
    rescued = mean_expr.gt(0) & mean_expr.ge(expr_threshold)
    if rescue_tiers is not None:
        tiers = set(rescue_tiers)
        rescued &= [tier in tiers for tier in audit.tier]
    audit["decision"] = np.where(rescued, "rescued", "masked")
    return set(audit.index[~rescued]), audit.reset_index()


def bovine_sender_pair_tiers(pairs: pd.DataFrame, partition: pd.DataFrame) -> np.ndarray:
    """Assign each built pair by its EV-side subunits, in signaling or docking orientation."""
    tier1 = set(partition.loc[partition.tier.eq("Tier1_soluble"), "gene_symbol"])
    tier2 = set(partition.loc[partition.tier.eq("Tier2_membrane_coreEV"), "gene_symbol"])
    codes = []
    for sender in pairs.ev_side:
        subunits = set(sender.split("+"))
        if subunits & tier1:
            codes.append(1)
        elif subunits & tier2:
            codes.append(2)
        else:
            codes.append(0)
    return np.asarray(codes, dtype=int)


# ------------------------------------------------------------------ cohort loaders
def psm_bound_rows(proteins: pd.DataFrame, high_abundance: pd.DataFrame) -> pd.DataFrame:
    """Protein rows with too few total PSMs for two per positive High run."""
    bound = pd.DataFrame({
        "accession": proteins["Accession"],
        "gene": proteins["Gene Symbol"].str.split(";").str[0],
        "total_psms": proteins["# PSMs"],
        "positive_high_runs": (high_abundance > 0).sum(axis=1),
    })
    return bound[bound["total_psms"] < 2 * bound["positive_high_runs"]]


def load_lourenco_bladder(
    paths: ProjectPaths,
    source_rule: bool = True,
    completeness: bool = True,
    exclude_bovine: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load Lourenco et al. (2026) bladder carcinoma EV vs whole-cell proteomes (PXD071837)."""
    d = pd.read_excel(paths.lourenco_xlsx())
    log: dict = {"rows_in": int(len(d))}
    d = d[~d["Contaminant"].astype(str).str.lower().isin(["true", "1", "yes"])]
    log["after_contaminant"] = int(len(d))
    d = d[pd.to_numeric(d["# Unique Peptides"], errors="coerce").fillna(0) >= 2]
    log["after_2peptide"] = int(len(d))

    ab = [c for c in d.columns if str(c).startswith("Abundances (Normalized)")]
    x = d[ab].apply(pd.to_numeric, errors="coerce")
    if source_rule:
        fis = {
            re.search(r"(F\d+)", str(c)).group(1): c
            for c in d.columns if str(c).startswith("Found in Sample")
        }
        zeroed = 0
        for c in ab:
            f = re.search(r"(F\d+)", str(c)).group(1)
            mask = (d[fis[f]].astype(str) != "High").values
            zeroed += int(((x[c] > 0).values & mask).sum())
            x.loc[mask, c] = 0.0
        log["positive_values_zeroed_psm"] = zeroed  # historical key
        log["positive_values_zeroed_non_high"] = zeroed
        log["psm_bound_genes"] = sorted(psm_bound_rows(d, x).gene.dropna().unique())
    x = x.fillna(0.0)
    g = d["Gene Symbol"].astype(str).str.split(";").str[0]
    x.index = g
    x = x[(x.index.notna()) & (x.index != "nan") & (x.index != "")].groupby(level=0).max()
    x.columns = [
        f"{c.split(',')[-1].strip()}_{'EV' if ', EVs,' in c else 'cell'}_{i}"
        for i, c in enumerate(ab)
    ]
    meta = pd.DataFrame(index=x.columns)
    meta["compartment"] = ["EV" if "_EV_" in c else "cell" for c in x.columns]
    meta["line"] = [c.split("_")[0] for c in x.columns]

    if source_rule and completeness:
        keep = pd.Series(False, index=x.index)
        for _, idx in meta.groupby(["line", "compartment"]).groups.items():
            keep |= (x[list(idx)] > 0).all(axis=1)
        x = x[keep]
    log["genes_retained"] = int(x.shape[0])
    q = _ranks(x)
    if exclude_bovine:
        bov = bovine_set(paths)
        q = q.drop(index=[g for g in bov if g in q.index])
    log["genes_final"] = int(q.shape[0])
    log["depth_EV_mean"] = float((q > 0).sum()[meta["compartment"] == "EV"].mean())
    log["depth_cell_mean"] = float((q > 0).sum()[meta["compartment"] == "cell"].mean())
    return q, meta.loc[q.columns], log


def load_heck_colorectal(
    paths: ProjectPaths,
    qc: bool = True,
    exclude_bovine: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load Heck et al. (2023) colorectal carcinoma EV vs whole-cell proteomes (PXD037651)."""
    acc = pd.read_csv(paths.uniprot_topology_tsv(), sep="\t")
    acc_map = dict(zip(acc["uniprot"].astype(str), acc["gene_symbol"].astype(str)))
    cell_xlsx, ev_xlsx = paths.heck_files()
    frames, log = {}, {}
    for fp, comp in [(cell_xlsx, "cell"), (ev_xlsx, "EV")]:
        d = pd.read_excel(fp)
        log[f"{comp}_rows_in"] = int(len(d))
        if qc:
            cc = [c for c in d.columns if "confidence" in str(c).lower()]
            if cc:
                d = d[d[cc[0]].astype(str).str.strip().str.lower() == "high"]
            log[f"{comp}_after_confidence"] = int(len(d))
            if "Contaminant" in d.columns:
                d = d[~d["Contaminant"].astype(str).str.lower().isin(["true", "1", "yes"])]
            log[f"{comp}_after_contaminant"] = int(len(d))
        cols = [
            c for c in d.columns
            if str(c).startswith("Abundances Normalized") or str(c).startswith("Abundances (Normalized)")
        ]
        if not cols:
            cols = [c for c in d.columns if str(c).startswith("Abundances (Scaled)")]
        if "Gene Symbol" in d.columns:
            g = d["Gene Symbol"].astype(str).str.split(";").str[0]
        else:
            g = d["Accession"].astype(str).str.split(";").str[0].map(lambda a: acc_map.get(a, ""))
        x = d[cols].apply(pd.to_numeric, errors="coerce")
        x.index = g
        x = x[(x.index != "") & (x.index != "nan") & x.index.notna()].groupby(level=0).max()
        x.columns = [f"{str(c).split('-')[-1].split(':')[-1].strip()}_{comp}" for c in x.columns]
        frames[comp] = x

    common = frames["cell"].index.union(frames["EV"].index)
    mat = pd.concat([frames["cell"].reindex(common), frames["EV"].reindex(common)], axis=1)
    meta = pd.DataFrame(index=mat.columns)
    meta["compartment"] = ["EV" if c.endswith("_EV") else "cell" for c in mat.columns]
    meta["line"] = [c.replace("_EV", "").replace("_cell", "").rsplit("_R", 1)[0] for c in mat.columns]
    q = _ranks(mat)
    if exclude_bovine:
        bov = bovine_set(paths)
        q = q.drop(index=[g for g in bov if g in q.index])
    log["genes_final"] = int(q.shape[0])
    return q, meta.loc[q.columns], log


def load_blochl_aml(
    paths: ProjectPaths,
    exclude_bovine: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Bloechl et al. (2025) SEC-purified MOLM-14 AML EV, parent cell, and CM proteomes (PXD061404)."""
    pg_path, enr_path, id_path = paths.blochl_files()
    b_pg = pd.read_csv(pg_path, sep="\t", low_memory=False)
    b_enr = pd.read_csv(enr_path, sep=";")
    b_id = pd.read_csv(id_path, sep=";")

    acc_to_gene = (
        b_id.dropna(subset=["accession", "Gene_Name"])
        .set_index("accession")["Gene_Name"].astype(str).str.split(";").str[0].to_dict()
    )
    acc_to_entry = (
        b_id.dropna(subset=["accession", "Entry_Name"])
        .set_index("accession")["Entry_Name"].astype(str).to_dict()
    )
    con_accs = set()
    for a_str, c_flag, r_flag in zip(
        b_pg["Majority protein IDs"].astype(str),
        b_pg.get("Potential contaminant", pd.Series([""] * len(b_pg))).astype(str),
        b_pg.get("Reverse", pd.Series([""] * len(b_pg))).astype(str),
    ):
        if c_flag == "+" or r_flag == "+":
            con_accs.update(a_str.split(";"))

    b_clean = b_enr[~b_enr["accession"].isin(con_accs)].copy()
    b_clean["gene"] = b_clean["accession"].map(acc_to_gene)
    b_clean["entry"] = b_clean["accession"].map(acc_to_entry)
    b_clean = b_clean[
        b_clean["entry"].str.endswith("_HUMAN", na=False)
        & b_clean["gene"].notna()
        & (b_clean["gene"] != "")
        & (b_clean["gene"] != "nan")
    ]
    b_cols = [
        "G1_CM_1", "G1_CM_2", "G1_CM_3",
        "G2_Cells_1", "G2_Cells_2", "G2_Cells_3",
        "G3_EV_1", "G3_EV_2", "G3_EV_3",
    ]
    bx = 2.0 ** b_clean[b_cols].apply(pd.to_numeric, errors="coerce")
    bx.index = b_clean["gene"]
    bx = bx.groupby(level=0).max()
    bq = _ranks(bx)
    if exclude_bovine:
        bov = bovine_set(paths)
        bq = bq.drop(index=[g for g in bov if g in bq.index])

    meta = pd.DataFrame(index=bq.columns)
    meta["compartment"] = [
        "CM" if c.startswith("G1_") else ("cell" if c.startswith("G2_") else "EV")
        for c in bq.columns
    ]
    meta["replicate"] = [c.rsplit("_", 1)[-1] for c in bq.columns]
    return bq, meta


def load_rodrigues_sublines(paths: ProjectPaths, resid: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Load Rodrigues et al. (2019) organotropic MDA-MB-231 EV subline proteomes (PXD015210)."""
    d = pd.read_excel(paths.rodrigues_xlsx())
    for col, bad in [("Reverse", "+"), ("Potential contaminant", "+"), ("Only identified by site", "+")]:
        if col in d.columns:
            d = d[d[col].astype(str) != bad]
    lfq = [c for c in d.columns if str(c).startswith("LFQ intensity ")]
    g = d["Gene names"].astype(str).str.split(";").str[0]
    x = d[lfq].apply(pd.to_numeric, errors="coerce").where(lambda v: v > 0)
    x.index = g
    x = x[(x.index.notna()) & (x.index != "nan") & (x.index != "")].groupby(level=0).max()
    x.columns = [c.replace("LFQ intensity ", "") for c in x.columns]
    q = _ranks(x)
    if resid:
        core = [c for c in CORE_EV_MARKERS if c in q.index]
        s = q.loc[core].mean()
        s = (s - s.mean()).values
        s = s / np.linalg.norm(s)
        q = pd.DataFrame(q.values - np.outer(q.values @ s, s), index=q.index, columns=q.columns)
    sub = pd.Series({c: c.rsplit("_", 1)[0] for c in q.columns})
    return q, sub


def hoshino_line_label(run: str) -> str:
    x = re.sub(r"^(MS\d+[A-Za-z]*|UM|p)_", "", run)
    x = re.sub(r"^(Bruno|Hector|Ayuko|Katharine|Fanny|Han|Daniela|ayuko)_", "", x)
    x = re.sub(r"^(Lyden|lyden)_", "", x)
    x = re.sub(r"_Easysprayer.*$", "", x)
    x = re.sub(r"(_2ndrun|_repeat|_passage5|_human_cell|_human_breast)$", "", x)
    x = re.sub(r"_[1-3]_b$", "", x)
    x = re.sub(r"_([A-Ca-c]|[1-3])$", "", x)
    x = re.sub(r"_repeat$", "", x)
    return x


def _load_hoshino_tables(paths: ProjectPaths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read preprocessed Hoshino area matrix & sample index (or parse directly from PRIDE Excel)."""
    area_p = paths.hoshino_area_matrix()
    idx_p = paths.hoshino_sample_index()
    if area_p.exists() and idx_p.exists():
        return pd.read_csv(area_p), pd.read_csv(idx_p)
    raise FileNotFoundError(
        f"Missing preprocessed Hoshino tables ({area_p.name}, {idx_p.name}); run scripts/01_preprocess.py first."
    )


def load_hoshino_cell_lines(
    paths: ProjectPaths, min_proteins: int = 500, by_line: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Hoshino et al. (2020) cell-line EV proteomes (PXD018301)."""
    m, idx = _load_hoshino_tables(paths)
    gene = m["description"].str.extract(r"GN=([^ ]+)")[0]
    cols = idx.loc[idx["source"] == "cell culture", "sample_column"].tolist()
    x = m[cols].where(m[cols] > 0)
    x.index = gene
    x = x[x.index.notna()].groupby(level=0).max()
    depth = x.notna().sum()
    keep = depth[depth >= min_proteins].index
    q = x[keep].rank(axis=0, pct=True).fillna(0.0)
    runs = idx.set_index("sample_column").loc[keep, "ms_run"]
    lab = runs.map(hoshino_line_label) if by_line else runs
    qs = q.T.groupby(lab.values).mean().T
    meta = pd.DataFrame({
        "n_runs": lab.value_counts(),
        "median_depth": depth[keep].groupby(lab.values).median(),
    })
    return qs, meta


def load_hoshino_explants(
    paths: ProjectPaths, exclude_bovine: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 14 paired serum-free LUAD vs adjacent-normal surgical lung explants (PXD018301)."""
    m, idx = _load_hoshino_tables(paths)
    gene = m["description"].str.extract(r"GN=([^ ]+)")[0]
    np_idx = idx[idx["source"] == "not plasma"].copy()
    luca_pairs = []
    for pat in ["53", "55", "57", "58", "60", "62"]:
        t_r = np_idx[np_idx["ms_run"] == f"MS183871QEp_Goncalo_Lyden_{pat}_tumor"]
        n_r = np_idx[np_idx["ms_run"] == f"MS183871QEp_Goncalo_Lyden_{pat}_normal"]
        luca_pairs.append({
            "patient": f"LuCa_{pat}",
            "tumor_col": t_r["sample_column"].iloc[0],
            "adj_col": n_r["sample_column"].iloc[0],
        })
    for pat in ["127", "128", "130", "131", "135", "137", "141", "142"]:
        t_r = np_idx[np_idx["ms_run"].str.match(rf"^MS184454QEp_Goncalo_Lyden_{pat}_T(_[bc])?$")]
        cn_r = np_idx[np_idx["ms_run"].str.match(rf"^MS184454QEp_Goncalo_Lyden_{pat}_CN(_[bc])?$")]
        luca_pairs.append({
            "patient": f"LuCa_{pat}",
            "tumor_col": t_r["sample_column"].iloc[0],
            "adj_col": cn_r["sample_column"].iloc[0],
        })
    luca_meta = pd.DataFrame(luca_pairs)
    cols_map = {}
    for _, r in luca_meta.iterrows():
        cols_map[f"{r['patient']}_T"] = r["tumor_col"]
        cols_map[f"{r['patient']}_AN"] = r["adj_col"]
    xh = m[list(cols_map.values())].where(m[list(cols_map.values())] > 0)
    xh.index = gene
    xh = xh[xh.index.notna()].groupby(level=0).max()
    xh.columns = list(cols_map.keys())
    qh = _ranks(xh)
    if exclude_bovine:
        bov = bovine_set(paths)
        qh = qh.drop(index=[g for g in bov if g in qh.index])
    return qh, luca_meta


def load_hoshino_plasma(paths: ProjectPaths) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load single-batch Hoshino mesothelioma vs control plasma EV cohort (18 runs)."""
    m, idx = _load_hoshino_tables(paths)
    gene = m["description"].str.extract(r"GN=([^ ]+)")[0]
    sub = idx[(idx["source"] == "plasma") & (idx["ms_run"].str.contains("Alberto"))].copy()
    sub["label"] = sub["ms_run"].str.replace(r"^.*Alberto_Lyden_", "", regex=True)
    sub["patient"] = sub["label"].str.extract(r"^(P\d+)")[0]

    def _grp(s: str) -> str:
        if "control" in s:
            return "healthy control"
        if "Asb_noMM" in s:
            return "asbestos, no mesothelioma"
        for h in ["epithelioid", "biphasic", "sarcomatoid"]:
            if h in s:
                return h
        return "other"

    sub["group"] = sub["label"].map(_grp)
    x = m[sub["sample_column"].tolist()].where(m[sub["sample_column"].tolist()] > 0)
    x.index = gene
    x = x[x.index.notna()].groupby(level=0).max()
    x.columns = sub["label"].values
    return _ranks(x), sub.set_index("label")


def load_hu_tcell_ev(paths: ProjectPaths) -> tuple[pd.DataFrame, dict]:
    """Load Hu et al. (2026) primary human activated vs non-activated T-cell EVs (PXD075986)."""
    df_t = pd.read_excel(paths.hu_tcell_xlsx(), sheet_name="Filtered", header=0).iloc[1:]
    cols8 = ["hATexo1", "hATexo2", "hATexo3", "hATexo4", "hNTexo1", "hNTexo2", "hNTexo3", "hNTexo4"]
    cols7 = ["hATexo2", "hATexo3", "hATexo4", "hNTexo1", "hNTexo2", "hNTexo3", "hNTexo4"]
    acc_t = df_t["Unnamed: 0"].astype(str)
    desc_t = df_t["Unnamed: 1"].astype(str)
    up_t = pd.to_numeric(df_t["Unnamed: 4"], errors="coerce").fillna(0)
    sub_t = df_t[(~acc_t.str.startswith("CON_")) & desc_t.str.contains("OS=Homo sapiens", na=False) & (up_t >= 2)].copy()
    xt8 = sub_t[cols8].apply(pd.to_numeric, errors="coerce").fillna(0).where(lambda d: d > 0)
    xt8.index = sub_t["Unnamed: 1"].astype(str).str.extract(r"GN=([^ ]+)")[0]
    xt8 = xt8[xt8.index.notna() & (xt8.index != "")].groupby(level=0).max()
    qt8 = _ranks(xt8)
    info = {
        "filtered_rows": int(len(df_t)),
        "retained_human_genes": int(len(qt8)),
        "cols8": cols8,
        "cols7": cols7,
        "depths": (qt8 > 0).sum().to_dict(),
    }
    return qt8, info


# ------------------------------------------------------------------ pair construction & scoring
def _build_core(
    ev: pd.DataFrame, rec: pd.DataFrame, lr: pd.DataFrame, mode: str, require_pos: bool
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if ev.index.has_duplicates:
        ev = ev.groupby(level=0).max()
    if rec.index.has_duplicates:
        rec = rec.groupby(level=0).max()
    ev_vals = ev.to_numpy(dtype=np.float64)
    rec_vals = rec.to_numpy(dtype=np.float64)
    ev_idx = {str(g): i for i, g in enumerate(ev.index)}
    rec_idx = {str(g): i for i, g in enumerate(rec.index)}

    L, R, rows = [], [], []
    for row in lr.itertuples(index=False):
        a = str(row.ligand_symbols).split(";")
        b = str(row.receptor_symbols).split(";")
        ev_side, rec_side = (a, b) if mode == "signal" else (b, a)
        if not all(s in ev_idx for s in ev_side) or not all(s in rec_idx for s in rec_side):
            continue
        lv = ev_vals[ev_idx[ev_side[0]]] if len(ev_side) == 1 else ev_vals[[ev_idx[s] for s in ev_side]].min(axis=0)
        rv = rec_vals[rec_idx[rec_side[0]]] if len(rec_side) == 1 else rec_vals[[rec_idx[s] for s in rec_side]].min(axis=0)
        if require_pos:
            if lv.max() <= 0 or rv.max() <= 0:
                continue
        else:
            if lv.std() == 0 or rv.std() == 0:
                continue
        L.append(lv)
        R.append(rv)
        rows.append((
            row.interaction_name, row.annotation, row.pathway_name,
            "+".join(ev_side), "+".join(rec_side),
        ))
    pairs = pd.DataFrame(rows, columns=["pair", "class", "pathway", "ev_side", "recipient_side"])
    return np.array(L).T, np.array(R).T, pairs


def build(ev: pd.DataFrame, rec: pd.DataFrame, lr: pd.DataFrame, mode: str = "signal") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build sender x pair and recipient x pair matrices using complex-limiting minima."""
    return _build_core(ev, rec, lr, mode, require_pos=False)


def build_nonneg(ev: pd.DataFrame, rec: pd.DataFrame, lr: pd.DataFrame, mode: str = "signal") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build non-negative sender x pair and recipient x pair availabilities."""
    return _build_core(ev, rec, lr, mode, require_pos=True)


def zs(a: np.ndarray, cap: float = 3.0) -> np.ndarray:
    """Standardize columns to mean 0, SD 1 and clip to [-cap, cap]."""
    return np.clip((a - a.mean(0)) / a.std(0), -cap, cap)


def exact_z(Lz: np.ndarray, Rz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form permutation-standardized compatibility Z[s, h] = sqrt(P - 1) * cor_p(Lz[s], Rz[h])."""
    P = Lz.shape[1]
    a = Lz - Lz.mean(1, keepdims=True)
    b = Rz - Rz.mean(1, keepdims=True)
    na = np.sqrt((a ** 2).sum(1))
    nb = np.sqrt((b ** 2).sum(1))
    den = na[:, None] * nb[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.sqrt(P - 1) * (a @ b.T) / den
    bad = ~np.isfinite(z)
    z[bad] = np.nan
    return z, bad


def z_contributions(Lz: np.ndarray, Rz: np.ndarray):
    """Exact additive per-interaction decomposition of exact Z."""
    P = Lz.shape[1]
    a = Lz - Lz.mean(1, keepdims=True)
    b = Rz - Rz.mean(1, keepdims=True)
    na = np.sqrt((a ** 2).sum(1))
    nb = np.sqrt((b ** 2).sum(1))

    def _contrib(s_idx, h_idx):
        return (
            np.sqrt(P - 1)
            * (a[s_idx][:, None, :] * b[h_idx][None, :, :])
            / (na[s_idx][:, None, None] * nb[h_idx][None, :, None])
        )

    return _contrib


def engagement(L: np.ndarray, R: np.ndarray, n_perm: int = 2000, seed: int = SEED):
    """Monte Carlo receptor-slot permutation standardization (used to cross-check exact_z)."""
    rng = np.random.default_rng(seed)
    Lz, Rz = zs(L), zs(R)
    P = L.shape[1]
    E = Lz @ Rz.T / np.sqrt(P)
    s1 = np.zeros_like(E)
    s2 = np.zeros_like(E)
    for _ in range(n_perm):
        En = Lz @ Rz[:, rng.permutation(P)].T / np.sqrt(P)
        s1 += En
        s2 += En ** 2
    mu = s1 / n_perm
    sd = np.sqrt(np.maximum(s2 / n_perm - mu ** 2, 1e-12))
    return E, (E - mu) / sd, Lz, Rz


def engagement_nonneg(L: np.ndarray, R: np.ndarray, normalize_recipient: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Uncentered non-negative availability A and two-way centered log-specificity S."""
    Rn = R / np.maximum(R.max(axis=0, keepdims=True), 1e-12) if normalize_recipient else R
    absolute = (L @ Rn.T) / L.shape[1]
    la = np.log(np.maximum(absolute, 1e-12))
    spec = la - la.mean(axis=1, keepdims=True) - la.mean(axis=0, keepdims=True) + la.mean()
    return absolute, spec


def tiered_pair_weights(pair_tier, gamma_t1: float, gamma_t2: float) -> np.ndarray:
    """Weight each sender-side slot once. Codes 0, 1, 2 denote unflagged, Tier 1, Tier 2."""
    tiers = np.asarray(pair_tier)
    if tiers.ndim != 1 or not np.isin(tiers, [0, 1, 2]).all():
        raise ValueError("pair_tier must be a vector of codes 0, 1, or 2")
    if not (0 <= gamma_t1 <= 1 and 0 <= gamma_t2 <= 1):
        raise ValueError("Both gammas must be in [0, 1]")
    return np.choose(tiers.astype(int), [1.0, 1.0 - gamma_t1, 1.0 - gamma_t2])


def compute_tiered_gamma_availability(L, R, pair_tier, gamma_t1, gamma_t2) -> np.ndarray:
    """Weighted mean of sender × recipient availabilities on a common pair axis.

    L contains within-sample sender ranks. R contains recipient availabilities
    already max-scaled over the full atlas, before any recipient subsetting.
    Complexes use subunit minima and any Tier 1 sender takes precedence.
    """
    left, right = np.asarray(L), np.asarray(R)
    weights = tiered_pair_weights(pair_tier, gamma_t1, gamma_t2)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1] or left.shape[1] != weights.size:
        raise ValueError("L, R and pair_tier must share the same pair axis")
    total = weights.sum()
    if total == 0:
        raise ValueError("Availability is undefined when all pair weights are zero")
    return ((left * weights) @ right.T) / total


def score_groups(
    q: pd.DataFrame,
    ref: pd.DataFrame,
    lr: pd.DataFrame,
    scorer: str = "Z",
    mode: str = "signal",
    n_perm: int = 300,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute sample x recipient-group score matrix ('Z', 'Zmc', 'A', or 'S')."""
    if scorer in ("Z", "Zmc"):
        L, R, pairs = build(q, ref, lr, mode)
        if scorer == "Zmc":
            _, M, _, _ = engagement(L, R, n_perm=n_perm)
        else:
            M, _ = exact_z(zs(L), zs(R))
    else:
        L, R, pairs = build_nonneg(q, ref, lr, mode)
        A, S = engagement_nonneg(L, R)
        M = A if scorer == "A" else S
    return pd.DataFrame(M, index=q.columns, columns=ref.columns), pairs


def to_categories(M: pd.DataFrame, gm: pd.DataFrame) -> pd.DataFrame:
    """Average group-level scores unweighted across tissue groups per Cell Ontology cell type."""
    return M.T.groupby(gm.loc[M.columns, "cell_type"]).mean().T


# ------------------------------------------------------------------ ligand-balanced baseline & frozen-reference portability
def deduplicate_pairs(lr: pd.DataFrame, mode: str = "signal") -> pd.DataFrame:
    """Deduplicate identical (ev_side, recipient_side) subunit complexes while preserving first occurrence."""
    out = lr.copy()
    ev_col = "ligand_symbols" if mode == "signal" else "receptor_symbols"
    rec_col = "receptor_symbols" if mode == "signal" else "ligand_symbols"
    out["_ev_key"] = out[ev_col].astype(str).apply(lambda s: "+".join(s.split(";")))
    out["_rec_key"] = out[rec_col].astype(str).apply(lambda s: "+".join(s.split(";")))
    out = out.drop_duplicates(subset=["_ev_key", "_rec_key"], keep="first").drop(columns=["_ev_key", "_rec_key"])
    return out.reset_index(drop=True)


def score_ligand_balanced(
    q: pd.DataFrame,
    ref: pd.DataFrame,
    lr: pd.DataFrame,
    mode: str = "signal",
    cap: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute degree-balanced ligand baseline B(s, h) and standardized Z_bal(s, h).

    Each unique sender ligand/complex l receives equal weight regardless of its
    receptor partner degree in CellChatDB:
      B(s, h) = mean_l { a(s, l) * mean_{p in P(l)} b+(h, p) }
      Z_bal(s, h) = sqrt(|L_var| - 1) * cor_l(alpha(s, l), beta_bar(h, l))
    Identical (ev_side, recipient_side) edges are deduplicated prior to averaging.
    """
    lr_dedup = deduplicate_pairs(lr, mode=mode)
    L_nn, R_nn, pairs_u = build_nonneg(q, ref, lr_dedup, mode=mode)
    Rn_u = R_nn / np.maximum(R_nn.max(axis=0, keepdims=True), 1e-12)

    uniq_ligs = list(dict.fromkeys(pairs_u["ev_side"].tolist()))
    n_lig = len(uniq_ligs)
    L_bal = np.zeros((q.shape[1], n_lig), dtype=np.float64)
    R_bal_nn = np.zeros((ref.shape[1], n_lig), dtype=np.float64)
    R_bal_raw = np.zeros((ref.shape[1], n_lig), dtype=np.float64)
    lig_rows = []
    ev_sides = pairs_u["ev_side"].to_numpy()
    for j, lig in enumerate(uniq_ligs):
        idx = np.flatnonzero(ev_sides == lig)
        L_bal[:, j] = L_nn[:, idx[0]]
        R_bal_nn[:, j] = Rn_u[:, idx].mean(axis=1)
        R_bal_raw[:, j] = R_nn[:, idx].mean(axis=1)
        lig_rows.append({
            "sender_ligand": lig,
            "n_partner_edges": int(len(idx)),
            "partner_receptors": ";".join(pairs_u["recipient_side"].iloc[idx].tolist()),
        })

    B_mat = (L_bal @ R_bal_nn.T) / max(n_lig, 1)
    ok_sd = (L_bal.std(axis=0) > 0) & (R_bal_raw.std(axis=0) > 0)
    Z_bal, _ = exact_z(zs(L_bal[:, ok_sd], cap=cap), zs(R_bal_raw[:, ok_sd], cap=cap))
    lig_df = pd.DataFrame(lig_rows)
    lig_df["used_in_Z_bal"] = ok_sd
    return (
        pd.DataFrame(B_mat, index=q.columns, columns=ref.columns),
        pd.DataFrame(Z_bal, index=q.columns, columns=ref.columns),
        lig_df,
    )


def fit_frozen_reference(
    sender_q: pd.DataFrame,
    rec_ref: pd.DataFrame,
    rec_meta: pd.DataFrame,
    lr: pd.DataFrame,
    mode: str = "signal",
    bovine_genes: set[str] | None = None,
    reference_name: str = "hoshino108_x_census_healthy",
    cap: float = 3.0,
) -> dict:
    """Fit a frozen sender + recipient calibration archive for single-sample scoring."""
    lr_dedup = deduplicate_pairs(lr, mode=mode)
    L_ref, R_ref, pairs_ref = build(sender_q, rec_ref, lr_dedup, mode=mode)
    mu_L = L_ref.mean(axis=0)
    sd_L = L_ref.std(axis=0)
    mu_R = R_ref.mean(axis=0)
    sd_R = R_ref.std(axis=0)
    Rz_ref = np.clip((R_ref - mu_R) / sd_R, -cap, cap)
    R_max = np.maximum(R_ref.max(axis=0), 1e-12)
    Rn_ref = R_ref / R_max[None, :]

    # Precompute unique sender ligands on the frozen pair set for degree-balanced baseline
    uniq_ligs = list(dict.fromkeys(pairs_ref["ev_side"].tolist()))
    ev_sides = pairs_ref["ev_side"].to_numpy()
    L_bal_ref = np.zeros((sender_q.shape[1], len(uniq_ligs)), dtype=np.float64)
    Rn_bal_ref = np.zeros((rec_ref.shape[1], len(uniq_ligs)), dtype=np.float64)
    Rraw_bal_ref = np.zeros((rec_ref.shape[1], len(uniq_ligs)), dtype=np.float64)
    for j, lig in enumerate(uniq_ligs):
        idx = np.flatnonzero(ev_sides == lig)
        L_bal_ref[:, j] = L_ref[:, idx[0]]
        Rn_bal_ref[:, j] = Rn_ref[:, idx].mean(axis=1)
        Rraw_bal_ref[:, j] = R_ref[:, idx].mean(axis=1)
    mu_L_bal = L_bal_ref.mean(axis=0)
    sd_L_bal = L_bal_ref.std(axis=0)
    Rz_bal_ref = zs(Rraw_bal_ref, cap=cap)

    groups = rec_ref.columns.astype(str).tolist()
    cell_types = rec_meta.loc[rec_ref.columns, "cell_type"].astype(str).tolist()
    tissues = rec_meta.loc[rec_ref.columns, "tissue"].astype(str).tolist() if "tissue" in rec_meta.columns else [""] * len(groups)
    return {
        "reference_name": reference_name,
        "mode": mode,
        "cap": float(cap),
        "n_sender_reference_profiles": int(sender_q.shape[1]),
        "n_recipient_groups": int(rec_ref.shape[1]),
        "n_recipient_categories": int(len(set(cell_types))),
        "n_interactions": int(len(pairs_ref)),
        "n_unique_ligands": int(len(uniq_ligs)),
        "pairs": pairs_ref.reset_index(drop=True),
        "unique_ligands": uniq_ligs,
        "sender_mean": mu_L,
        "sender_sd": sd_L,
        "recipient_mean": mu_R,
        "recipient_sd": sd_R,
        "recipient_max": R_max,
        "Rz": Rz_ref,
        "Rn": Rn_ref,
        "sender_bal_mean": mu_L_bal,
        "sender_bal_sd": sd_L_bal,
        "Rn_bal": Rn_bal_ref,
        "Rz_bal": Rz_bal_ref,
        "groups": groups,
        "cell_types": cell_types,
        "tissues": tissues,
        "bovine_genes": sorted(bovine_genes) if bovine_genes else [],
    }


def save_frozen_reference(frozen_ref: dict, out_npz: str | Path, out_json: str | Path | None = None, out_tsv: str | Path | None = None) -> None:
    """Save frozen calibration arrays (.npz), manifest (.json), and interaction parameters (.tsv)."""
    import json

    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    pairs_df: pd.DataFrame = frozen_ref["pairs"].copy()
    pairs_df["sender_mean"] = frozen_ref["sender_mean"]
    pairs_df["sender_sd"] = frozen_ref["sender_sd"]
    pairs_df["recipient_mean"] = frozen_ref["recipient_mean"]
    pairs_df["recipient_sd"] = frozen_ref["recipient_sd"]
    pairs_df["recipient_max"] = frozen_ref["recipient_max"]

    np.savez_compressed(
        out_npz,
        reference_name=np.asarray(frozen_ref["reference_name"], dtype=str),
        mode=np.asarray(frozen_ref["mode"], dtype=str),
        cap=np.asarray(frozen_ref["cap"], dtype=np.float64),
        pair_names=np.asarray(pairs_df["pair"], dtype=str),
        pair_classes=np.asarray(pairs_df["class"], dtype=str),
        pair_pathways=np.asarray(pairs_df["pathway"], dtype=str),
        ev_sides=np.asarray(pairs_df["ev_side"], dtype=str),
        recipient_sides=np.asarray(pairs_df["recipient_side"], dtype=str),
        unique_ligands=np.asarray(frozen_ref["unique_ligands"], dtype=str),
        sender_mean=frozen_ref["sender_mean"].astype(np.float64),
        sender_sd=frozen_ref["sender_sd"].astype(np.float64),
        recipient_mean=frozen_ref["recipient_mean"].astype(np.float64),
        recipient_sd=frozen_ref["recipient_sd"].astype(np.float64),
        recipient_max=frozen_ref["recipient_max"].astype(np.float64),
        Rz=frozen_ref["Rz"].astype(np.float64),
        Rn=frozen_ref["Rn"].astype(np.float64),
        sender_bal_mean=frozen_ref["sender_bal_mean"].astype(np.float64),
        sender_bal_sd=frozen_ref["sender_bal_sd"].astype(np.float64),
        Rn_bal=frozen_ref["Rn_bal"].astype(np.float64),
        Rz_bal=frozen_ref["Rz_bal"].astype(np.float64),
        groups=np.asarray(frozen_ref["groups"], dtype=str),
        cell_types=np.asarray(frozen_ref["cell_types"], dtype=str),
        tissues=np.asarray(frozen_ref["tissues"], dtype=str),
        bovine_genes=np.asarray(frozen_ref["bovine_genes"], dtype=str),
    )
    if out_tsv is not None:
        pairs_df.to_csv(out_tsv, sep="\t", index=False)
    if out_json is not None:
        manifest = {
            "reference_name": frozen_ref["reference_name"],
            "mode": frozen_ref["mode"],
            "clip_cap": frozen_ref["cap"],
            "n_sender_reference_profiles": frozen_ref["n_sender_reference_profiles"],
            "n_recipient_groups": frozen_ref["n_recipient_groups"],
            "n_recipient_categories": frozen_ref["n_recipient_categories"],
            "n_interactions": frozen_ref["n_interactions"],
            "n_unique_ligands": frozen_ref["n_unique_ligands"],
            "n_bovine_homolog_mask_genes": len(frozen_ref["bovine_genes"]),
            "npz_archive": out_npz.name,
            "interactions_tsv": Path(out_tsv).name if out_tsv is not None else None,
        }
        Path(out_json).write_text(json.dumps(manifest, indent=2) + "\n")


def load_frozen_reference(npz_path: str | Path) -> dict:
    """Load a saved frozen reference calibration archive (.npz)."""
    z = np.load(Path(npz_path), allow_pickle=False)
    pairs_df = pd.DataFrame({
        "pair": z["pair_names"].astype(str),
        "class": z["pair_classes"].astype(str),
        "pathway": z["pair_pathways"].astype(str),
        "ev_side": z["ev_sides"].astype(str),
        "recipient_side": z["recipient_sides"].astype(str),
    })
    cell_types = z["cell_types"].astype(str).tolist()
    return {
        "reference_name": str(z["reference_name"]),
        "mode": str(z["mode"]),
        "cap": float(z["cap"]),
        "n_sender_reference_profiles": -1,
        "n_recipient_groups": len(z["groups"]),
        "n_recipient_categories": len(set(cell_types)),
        "n_interactions": len(pairs_df),
        "n_unique_ligands": len(z["unique_ligands"]),
        "pairs": pairs_df,
        "unique_ligands": z["unique_ligands"].astype(str).tolist(),
        "sender_mean": z["sender_mean"].astype(np.float64),
        "sender_sd": z["sender_sd"].astype(np.float64),
        "recipient_mean": z["recipient_mean"].astype(np.float64),
        "recipient_sd": z["recipient_sd"].astype(np.float64),
        "recipient_max": z["recipient_max"].astype(np.float64),
        "Rz": z["Rz"].astype(np.float64),
        "Rn": z["Rn"].astype(np.float64),
        "sender_bal_mean": z["sender_bal_mean"].astype(np.float64),
        "sender_bal_sd": z["sender_bal_sd"].astype(np.float64),
        "Rn_bal": z["Rn_bal"].astype(np.float64),
        "Rz_bal": z["Rz_bal"].astype(np.float64),
        "groups": z["groups"].astype(str).tolist(),
        "cell_types": cell_types,
        "tissues": z["tissues"].astype(str).tolist(),
        "bovine_genes": z["bovine_genes"].astype(str).tolist(),
    }


def evchat_score_new_sample(
    proteome: pd.Series | pd.DataFrame,
    frozen_ref: dict,
    apply_bovine_mask: bool = True,
    input_is_ranks: bool = False,
) -> dict[str, pd.DataFrame]:
    """Score one or more new EV proteomes against a frozen reference without recalibration.

    Parameters
    ----------
    proteome : pd.Series or pd.DataFrame
        Gene-indexed positive protein abundances (intensities, LFQ, or spectral areas)
        for a single EV preparation (Series or 1-column DataFrame) or batch of samples.
        Duplicate gene symbols are collapsed by maximum positive value, and each sample
        is ranked independently within its own detected proteome.
    frozen_ref : dict
        Frozen calibration dictionary from ``fit_frozen_reference`` or ``load_frozen_reference``.
    apply_bovine_mask : bool, default True
        Exclude the 642 bovine-serum homolog symbols stored in ``frozen_ref`` before/after ranking.
    input_is_ranks : bool, default False
        Set True only if ``proteome`` already contains within-sample percentile ranks in [0, 1].
    """
    if isinstance(proteome, pd.Series):
        sname = str(proteome.name) if proteome.name is not None else "new_EV_sample"
        df = proteome.to_frame(name=sname)
    elif isinstance(proteome, pd.DataFrame):
        df = proteome.copy()
    else:
        raise TypeError("proteome must be a pandas Series or DataFrame indexed by gene symbol")

    df.index = df.index.astype(str).str.split(";").str[0].str.strip()
    df = df[(df.index != "") & (df.index != "nan") & df.index.notna()]
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if df.index.has_duplicates:
        df = df.groupby(level=0).max()

    q = df.clip(lower=0.0) if input_is_ranks else _ranks(df)
    if apply_bovine_mask and frozen_ref.get("bovine_genes"):
        bov = set(frozen_ref["bovine_genes"])
        q = q.drop(index=[g for g in bov if g in q.index])

    q_idx = {str(g): i for i, g in enumerate(q.index)}
    q_vals = q.to_numpy(dtype=np.float64)
    n_s = q.shape[1]
    pairs_df: pd.DataFrame = frozen_ref["pairs"]
    cap = float(frozen_ref.get("cap", 3.0))

    L_new = np.zeros((n_s, len(pairs_df)), dtype=np.float64)
    for p_i, ev_side in enumerate(pairs_df["ev_side"]):
        subs = str(ev_side).split("+")
        if all(s in q_idx for s in subs):
            L_new[:, p_i] = q_vals[q_idx[subs[0]]] if len(subs) == 1 else q_vals[[q_idx[s] for s in subs]].min(axis=0)

    Lz_new = np.clip((L_new - frozen_ref["sender_mean"]) / frozen_ref["sender_sd"], -cap, cap)
    Z_grp, _ = exact_z(Lz_new, frozen_ref["Rz"])
    A_grp = (L_new @ frozen_ref["Rn"].T) / max(L_new.shape[1], 1)

    uniq_ligs = frozen_ref["unique_ligands"]
    L_bal_new = np.zeros((n_s, len(uniq_ligs)), dtype=np.float64)
    for j, lig in enumerate(uniq_ligs):
        subs = str(lig).split("+")
        if all(s in q_idx for s in subs):
            L_bal_new[:, j] = q_vals[q_idx[subs[0]]] if len(subs) == 1 else q_vals[[q_idx[s] for s in subs]].min(axis=0)
    B_grp = (L_bal_new @ frozen_ref["Rn_bal"].T) / max(len(uniq_ligs), 1)
    Lz_bal_new = np.clip((L_bal_new - frozen_ref["sender_bal_mean"]) / frozen_ref["sender_bal_sd"], -cap, cap)
    Zbal_grp, _ = exact_z(Lz_bal_new, frozen_ref["Rz_bal"])

    groups = frozen_ref["groups"]
    gm_min = pd.DataFrame({"cell_type": frozen_ref["cell_types"]}, index=groups)
    Z_grp_df = pd.DataFrame(Z_grp, index=q.columns, columns=groups)
    A_grp_df = pd.DataFrame(A_grp, index=q.columns, columns=groups)
    B_grp_df = pd.DataFrame(B_grp, index=q.columns, columns=groups)
    Zbal_grp_df = pd.DataFrame(Zbal_grp, index=q.columns, columns=groups)

    return {
        "Z_group": Z_grp_df,
        "A_group": A_grp_df,
        "B_balanced_group": B_grp_df,
        "Z_balanced_group": Zbal_grp_df,
        "Z_category": to_categories(Z_grp_df, gm_min),
        "A_category": to_categories(A_grp_df, gm_min),
        "B_balanced_category": to_categories(B_grp_df, gm_min),
        "Z_balanced_category": to_categories(Zbal_grp_df, gm_min),
    }


# ------------------------------------------------------------------ statistical inference
def bh(p) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = ok.sum()
    if n == 0:
        return out
    order = np.argsort(p[ok])
    ranked = p[ok][order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    tmp = np.empty(n)
    tmp[order] = adj
    out[ok] = tmp
    return out


def by(p) -> np.ndarray:
    """Benjamini-Yekutieli adjusted p-values under arbitrary dependence."""
    p = np.asarray(p, float)
    n = np.isfinite(p).sum()
    c = np.sum(1.0 / np.arange(1, n + 1)) if n else 1.0
    return np.clip(bh(p) * c, None, 1.0)


def line_tests(M: pd.DataFrame, meta: pd.DataFrame, family: str = "656 categories") -> pd.DataFrame:
    """Paired EV-vs-whole-cell line-level inference in pooled within-group replicate SD units."""
    line = meta.loc[M.index, "line"].values
    comp = meta.loc[M.index, "compartment"].values
    lines = sorted(set(line))
    n = len(lines)
    rows = []
    for col in M.columns:
        v = M[col].values.astype(float)
        if np.isnan(v).any():
            rows.append({"recipient_id": col, "status": "undefined score in >=1 sample"})
            continue
        ev = {l: v[(line == l) & (comp == "EV")] for l in lines}
        ce = {l: v[(line == l) & (comp == "cell")] for l in lines}
        d = np.array([ev[l].mean() - ce[l].mean() for l in lines])
        s2_ev = np.mean([np.var(ev[l], ddof=1) for l in lines])
        s2_ce = np.mean([np.var(ce[l], ddof=1) for l in lines])
        pooled = np.sqrt((s2_ev + s2_ce) / 2.0)
        theta = float(d.mean())
        sd_d = float(d.std(ddof=1))
        t = theta / (sd_d / np.sqrt(n)) if sd_d > 0 else np.nan
        p = float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan
        rows.append({
            "recipient_id": col,
            "lineage": lineage(col),
            "n_lines": n,
            "n_replicates_per_sample_type": int(len(ev[lines[0]])),
            "mean_EV_score": float(np.mean([ev[l].mean() for l in lines])),
            "mean_cell_score": float(np.mean([ce[l].mean() for l in lines])),
            "mean_EV_minus_cell": theta,
            "within_EV_SD": float(np.sqrt(s2_ev)),
            "within_cell_SD": float(np.sqrt(s2_ce)),
            "pooled_replicate_SD": float(pooled),
            "scaled_effect": theta / pooled if pooled > 0 else np.nan,
            "between_line_contrast_SD": sd_d,
            "t_statistic": t,
            "df": n - 1,
            "p_raw": p,
            "linewise_signs": "".join("+" if x > 0 else "-" if x < 0 else "0" for x in d),
            "line_contrasts": ";".join(f"{x:.6g}" for x in d),
            "status": "ok",
        })
    r = pd.DataFrame(rows)
    if "p_raw" in r:
        r["p_adjusted"] = bh(r["p_raw"].values)
        r["p_adjusted_BY"] = by(r["p_raw"].values)
    r["adjustment_method"] = "Benjamini-Hochberg step-up"
    r["hypothesis_family"] = family
    return r
