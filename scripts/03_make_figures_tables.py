#!/usr/bin/env python3
"""Generate publication figures (Figures 1-6, Graphical Abstract, Fig S) and summary tables.

Usage:
  python3 scripts/03_make_figures_tables.py --results-dir ./results --figures-dir ./figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.figures_results import generate_all_result_figures  # noqa: E402
from src.figures_workflow import generate_graphical_abstracts, generate_workflows  # noqa: E402
from src.paths import ProjectPaths  # noqa: E402


def build_manuscript_tables(res: Path) -> None:
    """Compile Table 1 (bladder summary), Table 2 (cross-cohort concordance), and Table 3 (mapping null)."""
    sens = pd.read_csv(res / "source_qc_sensitivity_primary.csv")
    dn = pd.read_csv(res / "TableS5_downsampling_runs.csv")
    dn_z = dn[dn["score"] == "Z"]

    without_flags = pd.read_csv(res / "bladder_without_flag_controls.csv")
    omitted = without_flags[without_flags.control != "depth_thinning"].set_index(["control", "score"])
    thin_omitted = without_flags.loc[without_flags.control == "depth_thinning", "discoveries"]

    def _row(label: str, score_lbl: str, ds: str, lset: str, sc: str) -> dict:
        d = sens[(sens["dataset"] == ds) & (sens["ligand_set"] == lset) & (sens["score"] == sc)]
        return {
            "Analysis": label,
            "Score": score_lbl,
            "Interactions": int(d["n_interactions"].iloc[0]),
            "Categories_BH5": int((d["p_adjusted"] < 0.05).sum()),
            "Median_Abs_Delta": round(float(d["scaled_effect"].abs().median()), 2),
            "Without_High_flag_and_completeness": int(omitted.loc[(lset, sc), "discoveries"]),
        }

    t1_rows = [
        _row("All detected proteins", "Standardized Z", "bladder", "all_proteins", "Z"),
        _row("Bovine-reference exclusion", "Standardized Z", "bladder", "bovine_excluded", "Z"),
        _row("Detected in all 36 runs", "Standardized Z", "bladder", "complete_cases", "Z"),
        _row("Detected in each line and compartment (at least one replicate)", "Standardized Z", "bladder", "common_genes", "Z"),
        {
            "Analysis": f"Depth thinning ({len(dn_z)} draws)",
            "Score": "Standardized Z",
            "Interactions": f"{int(dn_z['n_interactions'].min())}--{int(dn_z['n_interactions'].max())}",
            "Categories_BH5": f"{int(dn_z['n_sig_BH'].min())}--{int(dn_z['n_sig_BH'].max())} (med {dn_z['n_sig_BH'].median():g})",
            "Median_Abs_Delta": round(float(dn_z["median_abs_effect"].median()), 2),
            "Without_High_flag_and_completeness": f"{thin_omitted.min()}--{thin_omitted.max()}",
        },
        _row("Bovine-reference exclusion", "Specificity S", "bladder", "bovine_excluded", "S"),
        _row("Membrane-anchored ligands", "Standardized Z", "bladder", "membrane", "Z"),
        _row("Membrane-anchored ligands", "Specificity S", "bladder", "membrane", "S"),
    ]
    pd.DataFrame(t1_rows).to_csv(res / "Table1_bladder_summary.csv", index=False)

    t2_rows = []
    for label, lset, sc, sc_name in [
        ("Bovine-reference exclusion", "bovine_excluded", "Z", "Standardized Z"),
        ("Bovine-reference exclusion", "bovine_excluded", "S", "Specificity S"),
        ("Membrane-anchored ligands", "membrane", "Z", "Standardized Z"),
        ("Membrane-anchored ligands", "membrane", "S", "Specificity S"),
    ]:
        b = sens[(sens["dataset"] == "bladder") & (sens["ligand_set"] == lset) & (sens["score"] == sc)].set_index("recipient_id")["scaled_effect"]
        c = sens[(sens["dataset"] == "colorectal") & (sens["ligand_set"] == lset) & (sens["score"] == sc)].set_index("recipient_id")["scaled_effect"]
        j = pd.concat([b, c], axis=1, keys=["b", "c"]).dropna()
        rho = float(stats.spearmanr(j["b"], j["c"]).statistic)
        same = float((np.sign(j["b"]) == np.sign(j["c"])).mean() * 100.0)
        t2_rows.append({"Ligand_set": label, "Score": sc_name, "Spearman_rho": round(rho, 3), "Same_sign_pct": round(same, 1)})
    pd.DataFrame(t2_rows).to_csv(res / "Table2_cross_cohort_concordance.csv", index=False)

    mn = pd.read_csv(res / "mapping_null_summary.csv")
    mn[mn["null"].isin(["within_class", "within_class_receptor_bundles"])].to_csv(res / "Table3_mapping_null.csv", index=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--figures-dir", default=None)
    args = ap.parse_args()
    paths = ProjectPaths.from_env(results_dir=args.results_dir, figures_dir=args.figures_dir)

    build_manuscript_tables(paths.results_dir)
    generate_workflows(data_csv=paths.results_dir / "figure1B_data.csv", out_dir=paths.figures_dir)
    generate_graphical_abstracts(out_dir=paths.figures_dir)
    generate_all_result_figures(paths.results_dir, paths.figures_dir)
    print(f"All figures and tables written to {paths.figures_dir} and {paths.results_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
