#!/usr/bin/env python3
"""Score one or more new EV mass-spectrometry proteomes against the frozen EVChat reference.

Because both sender standardization (frozen across the 108-profile Hoshino EV reference)
and recipient standardization (frozen across the 2,113 healthy CELLxGENE Census tissue-cell
groups) are locked inside ``frozen_reference_calibration.npz``, scoring a single new EV
sample returns identical results regardless of batch size and never alters existing scores.

Usage:
  python3 scripts/04_score_new_sample.py \\
    --input my_ev_proteome.tsv \\
    --calibration results/frozen_reference_calibration.npz \\
    --output my_ev_recipient_scores.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import evtropism as et  # noqa: E402


def read_proteome_table(path: Path, gene_col: str | None = None) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep)
    if gene_col and gene_col in df.columns:
        df = df.set_index(gene_col)
    else:
        for cand in ("gene", "Gene", "gene_symbol", "Gene Symbol", "Gene_Symbol"):
            if cand in df.columns:
                df = df.set_index(cand)
                break
        else:
            df = df.set_index(df.columns[0])
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        df = df.apply(pd.to_numeric, errors="coerce")
        num_cols = [c for c in df.columns if df[c].notna().any()]
    if not num_cols:
        raise ValueError(f"No numeric abundance columns found in {path}")
    return df[num_cols]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="CSV/TSV of gene_symbol x sample positive MS abundances")
    ap.add_argument(
        "--calibration",
        default=str(REPO_ROOT / "results" / "frozen_reference_calibration.npz"),
        help="Path to frozen_reference_calibration.npz",
    )
    ap.add_argument("--output", required=True, help="Output CSV of 656 recipient-category EVChat scores")
    ap.add_argument("--gene-col", default=None, help="Optional gene-symbol column name")
    ap.add_argument("--keep-bovine-homologs", action="store_true", help="Disable the 642-symbol bovine-serum homolog mask")
    ap.add_argument("--input-is-ranks", action="store_true", help="Treat input values as precomputed [0, 1] ranks")
    args = ap.parse_args()

    fref = et.load_frozen_reference(args.calibration)
    prot = read_proteome_table(Path(args.input), gene_col=args.gene_col)
    res = et.evchat_score_new_sample(
        prot,
        fref,
        apply_bovine_mask=not args.keep_bovine_homologs,
        input_is_ranks=args.input_is_ranks,
    )

    rows = []
    for sample in res["Z_category"].index:
        for ct in res["Z_category"].columns:
            rows.append({
                "sample_id": sample,
                "recipient_category": ct,
                "lineage": et.lineage(ct),
                "Z_frozen": float(res["Z_category"].loc[sample, ct]),
                "A_frozen": float(res["A_category"].loc[sample, ct]),
                "B_ligand_balanced": float(res["B_balanced_category"].loc[sample, ct]),
                "Z_ligand_balanced": float(res["Z_balanced_category"].loc[sample, ct]),
            })
    out_df = pd.DataFrame(rows).sort_values(["sample_id", "Z_frozen"], ascending=[True, False])
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_p, index=False)
    print(f"Scored {prot.shape[1]} sample(s) across {len(res['Z_category'].columns)} recipient categories -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
