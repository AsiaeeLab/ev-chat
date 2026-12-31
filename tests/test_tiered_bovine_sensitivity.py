from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evtropism as et


def test_tiered_availability_endpoints_and_mixed_complex():
    # A recipient-side Tier 1 symbol alone must not affect the sender weight.
    pairs = pd.DataFrame({"ev_side": ["C", "A", "B+C", "B+A"],
                          "recipient_side": ["A", "C", "D", "D"]})
    partition = pd.DataFrame({"gene_symbol": ["A", "B"],
                              "tier": ["Tier1_soluble", "Tier2_membrane_coreEV"]})
    tiers = et.bovine_sender_pair_tiers(pairs, partition)
    np.testing.assert_array_equal(tiers, [0, 1, 2, 1])
    left = np.array([[.5, .2, .8, .1], [.2, .1, .3, .5]])
    raw = np.array([[2., .25, 1., 3.], [1., .5, 5., 0.]])
    scaled = raw / raw.max(axis=0)
    for g1, g2 in [(0, 0), (1, 1), (1, 0), (0, 1)]:
        keep = ~(((tiers == 1) & bool(g1)) | ((tiers == 2) & bool(g2)))
        expected, _ = et.engagement_nonneg(left[:, keep], raw[:, keep])
        actual = et.compute_tiered_gamma_availability(left, scaled, tiers, g1, g2)
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)
    weights = np.array([1., .75, .5, .75])
    expected = np.average(left[:, None, :] * scaled, axis=2, weights=weights)
    np.testing.assert_allclose(et.compute_tiered_gamma_availability(left, scaled, tiers, .25, .5), expected)
    with pytest.raises(ValueError, match="all pair weights are zero"):
        et.compute_tiered_gamma_availability(left[:, 1:], scaled[:, 1:], tiers[1:], 1, 1)


def test_donor_aware_bovine_mask():
    genes = ["ITGB2", "CD48", "F2", "C3", "VTN", "ALB", "unmeasured"]
    tier2 = "Tier2_membrane_coreEV"
    partition = pd.DataFrame({"gene_symbol": genes, "tier": [tier2] * 2 + ["Tier1_soluble"] * 4 + [tier2]})
    per_10k = pd.DataFrame({
        "blood | T cell | normal": [1, 0, 0, 0, 0, 0],
        "spleen | T cell | normal": [3, 0.01, 0, 0, 0, 0],
        "blood | T cell | disease": [0, 90, 90, 90, 90, 90],
        "blood | memory T cell | normal": [0, 90, 90, 90, 90, 90],
        "bladder | basal cell of urothelium | normal": [0, 2, 0, 0, 0, 0],
        "liver | hepatocyte | normal": [0, 0, 2, 3, 4, 10],
    }, index=genes[:-1])
    ref = np.log1p(per_10k / 10_000)
    mask, audit = et.donor_aware_bovine_mask("T cell", ref, partition)
    assert mask == set(genes) - {"ITGB2"}
    assert audit.n_atlas_groups.eq(2).all()
    mean = audit.set_index("gene_symbol").mean_log1p_per_10k
    assert mean["ITGB2"] == pytest.approx((np.log(2) + np.log(4)) / 2)
    assert np.isnan(mean["unmeasured"])
    mask, _ = et.donor_aware_bovine_mask("urothelial cell", ref, partition)
    assert mask == set(genes) - {"CD48"}
    mask, _ = et.donor_aware_bovine_mask("hepatocyte", ref, partition)
    assert mask == set(genes)
    mask, _ = et.donor_aware_bovine_mask("hepatocyte", ref, partition, rescue_tiers=None)
    assert mask == {"ITGB2", "CD48", "unmeasured"}
    with pytest.raises(ValueError, match="No healthy atlas group"):
        et.donor_aware_bovine_mask("bladder", ref, partition)
