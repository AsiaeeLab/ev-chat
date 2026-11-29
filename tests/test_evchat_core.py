"""Unit tests for EVChat closed-form scoring, frozen-reference portability, degree-balanced baseline, and report safeguards."""
from __future__ import annotations

from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import evtropism as et  # noqa: E402
from src import report_utils as ru  # noqa: E402


def test_exact_z_matches_full_slot_permutation_enumeration():
    """Verify Z = sqrt(P - 1) * cor(alpha, beta) against all 5! = 120 slot permutations."""
    alpha = np.array([[1.4, -0.8, 0.3, 2.1, -1.2]])
    beta = np.array([[-0.5, 1.7, 0.4, 1.9, -0.9]])
    z_closed, bad = et.exact_z(alpha, beta)
    assert not bad.any()

    P = alpha.shape[1]
    e_obs = float((alpha[0] @ beta[0]) / np.sqrt(P))
    perms = np.array([(alpha[0] @ beta[0, list(p)]) / np.sqrt(P) for p in permutations(range(P))])
    z_enum = (e_obs - perms.mean()) / perms.std(ddof=0)
    assert abs(float(z_closed[0, 0]) - z_enum) < 1e-14


def test_balanced_two_arm_specificity_negation_identity():
    """In a balanced two-compartment panel, group-mean S profiles are exact negatives."""
    rng = np.random.default_rng(42)
    L = rng.uniform(0.05, 1.0, size=(6, 12))
    R = rng.uniform(0.05, 2.0, size=(15, 12))
    _, S = et.engagement_nonneg(L, R)
    ev_mean = S[:3].mean(axis=0)
    cell_mean = S[3:].mean(axis=0)
    assert np.allclose(ev_mean + cell_mean, 0.0, atol=1e-14)
    assert np.corrcoef(ev_mean, cell_mean)[0, 1] == pytest.approx(-1.0, abs=1e-14)


def test_ligand_balanced_baseline_invariant_to_duplicate_edges():
    """Duplicating database edges changes unweighted P-slot Z scale, whereas deduplicated ligand-balanced B and Z_bal are strictly invariant."""
    rng = np.random.default_rng(101)
    genes = [f"G{i}" for i in range(12)]
    q = pd.DataFrame(rng.uniform(0.1, 1.0, size=(12, 5)), index=genes, columns=[f"S{i}" for i in range(5)])
    ref = pd.DataFrame(rng.uniform(0.1, 3.0, size=(12, 8)), index=genes, columns=[f"H{i}" for i in range(8)])
    lr = pd.DataFrame([
        {"interaction_name": "P1", "annotation": "Secreted Signaling", "pathway_name": "PW1", "ligand_symbols": "G0", "receptor_symbols": "G6"},
        {"interaction_name": "P2", "annotation": "Secreted Signaling", "pathway_name": "PW1", "ligand_symbols": "G0", "receptor_symbols": "G7"},
        {"interaction_name": "P3", "annotation": "Cell-Cell Contact", "pathway_name": "PW2", "ligand_symbols": "G1", "receptor_symbols": "G8"},
        {"interaction_name": "P4", "annotation": "ECM-Receptor", "pathway_name": "PW3", "ligand_symbols": "G2;G3", "receptor_symbols": "G9"},
        {"interaction_name": "P5", "annotation": "ECM-Receptor", "pathway_name": "PW4", "ligand_symbols": "G4", "receptor_symbols": "G10;G11"},
    ])
    lr_dup = pd.concat([lr, lr], ignore_index=True)

    B1, Zb1, lig1 = et.score_ligand_balanced(q, ref, lr)
    B2, Zb2, lig2 = et.score_ligand_balanced(q, ref, lr_dup)
    assert len(lig1) == 4 and len(lig2) == 4
    assert np.allclose(B1.values, B2.values, atol=1e-15)
    assert np.allclose(Zb1.values, Zb2.values, atol=1e-15)


def test_frozen_reference_single_sample_portability(tmp_path: Path):
    """Scoring a single new EV proteome as a Series vs inside a multi-sample batch yields identical scores."""
    rng = np.random.default_rng(2026)
    genes = [f"GENE{i}" for i in range(25)]
    sender_ref = pd.DataFrame(rng.uniform(0.0, 1.0, size=(25, 12)), index=genes, columns=[f"REF{i}" for i in range(12)])
    rec_groups = [f"T{i % 3}|CT{i % 4}|normal" for i in range(10)]
    rec_ref = pd.DataFrame(rng.uniform(0.05, 2.5, size=(25, 10)), index=genes, columns=rec_groups)
    rec_meta = pd.DataFrame({"cell_type": [g.split("|")[1] for g in rec_groups], "tissue": [g.split("|")[0] for g in rec_groups]}, index=rec_groups)
    lr = pd.DataFrame([
        {"interaction_name": f"LR{k}", "annotation": "Secreted Signaling", "pathway_name": "PW",
         "ligand_symbols": genes[k], "receptor_symbols": genes[10 + k]}
        for k in range(8)
    ])
    bovine = {genes[20], genes[21]}

    fref = et.fit_frozen_reference(sender_ref, rec_ref, rec_meta, lr, bovine_genes=bovine, reference_name="unit_test_ref")
    npz_file = tmp_path / "frozen.npz"
    et.save_frozen_reference(fref, npz_file, tmp_path / "frozen.json", tmp_path / "frozen.tsv")
    fref_loaded = et.load_frozen_reference(npz_file)

    raw_batch = pd.DataFrame(rng.exponential(100.0, size=(25, 4)), index=genes, columns=["EV_new1", "EV_new2", "EV_new3", "EV_new4"])
    raw_batch.iloc[0, 0] = 0.0  # test non-detection handling
    res_batch = et.evchat_score_new_sample(raw_batch, fref_loaded)
    res_single = et.evchat_score_new_sample(raw_batch["EV_new1"], fref_loaded)

    for key in ("Z_category", "A_category", "B_balanced_category", "Z_balanced_category"):
        assert np.allclose(res_batch[key].loc["EV_new1"].values, res_single[key].loc["EV_new1"].values, atol=1e-13)


def test_report_safeguards():
    """Verify BH family preservation, covariate-aligned OLS, and explicit T-cell prefix checks."""
    p = np.array([0.005, np.nan, 0.02, 0.50])
    q = ru.bh_preserve_family(p)
    assert np.isnan(q[1])
    # Slot count is 4, so p=0.005 at rank 1 gets 0.005 * 4 / 1 = 0.020 (not 0.005 * 3 = 0.015)
    assert q[0] == pytest.approx(0.020)

    at, nt = ru.tcell_conditions(["hNTexo2", "hATexo3", "hNTexo1", "hATexo2"], expected_at=2, expected_nt=2)
    assert at == ["hATexo2", "hATexo3"]
    assert nt == ["hNTexo1", "hNTexo2"]

    y_t = pd.DataFrame({"C1": [3.0, 4.1, 3.6, 4.4], "C2": [1.0, 0.8, 1.2, 1.1]}, index=["T1", "T2", "T3", "T4"])
    y_n = pd.DataFrame({"C1": [0.5, 0.9, 1.1, 0.7], "C2": [1.1, 0.9, 1.0, 1.2]}, index=["N1", "N2", "N3", "N4"])
    c_t = pd.Series([0.8, 0.5, 0.7, 0.6], index=["T4", "T1", "T3", "T2"])  # scrambled order
    c_n = pd.Series([0.3, 0.4, 0.2, 0.5], index=["N2", "N4", "N1", "N3"])
    c_t_ord = c_t.reindex(y_t.index)
    c_n_ord = c_n.reindex(y_n.index)
    b1, t1, p1 = ru.checked_ols_group_contrast(y_t, c_t, y_n, c_n)
    b2, t2, p2 = ru.checked_ols_group_contrast(y_t, c_t_ord, y_n, c_n_ord)
    assert np.allclose(b1, b2) and np.allclose(t1, t2) and np.allclose(p1, p2)
