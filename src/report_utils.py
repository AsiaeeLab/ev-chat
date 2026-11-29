"""Validation and statistical safeguards for reproducible EVChat analysis and R Markdown reports."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats


def configure_code_root(root: str | Path) -> Path:
    """Resolve and validate the EVChat repository root containing ``src/``."""
    root = Path(root).expanduser().resolve()
    modules = ["evtropism", "controls", "paths"]
    missing = [
        f"src.{name}"
        for name in modules
        if not (root / "src" / f"{name}.py").is_file()
        and not (root / "src" / name / "__init__.py").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing EVChat scoring modules under EV_CODE_ROOT ("
            + str(root)
            + "): "
            + "; ".join(missing)
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def validate_numeric_matrix(frame: pd.DataFrame, label: str, ranks: bool = False) -> pd.DataFrame:
    """Verify non-empty DataFrame with unique row/column IDs, finite values, and optional [0, 1] rank bounds."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label}: expected a nonempty DataFrame")
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f"{label}: duplicate row or column identifiers")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: missing or nonfinite numerical entries")
    if ranks and ((values < 0).any() or (values > 1).any()):
        raise ValueError(f"{label}: expected rank values in [0, 1]")
    return frame


def validate_annotation(frame: pd.DataFrame, required: list[str] | tuple[str, ...], label: str) -> pd.DataFrame:
    """Verify unique index and required metadata columns."""
    if frame.index.has_duplicates:
        raise ValueError(f"{label}: duplicate identifiers")
    absent = set(required) - set(frame.columns)
    if absent:
        raise ValueError(f"{label}: missing fields {sorted(absent)}")
    return frame


def tcell_conditions(
    columns: list[str] | tuple[str, ...],
    expected_at: int | None = None,
    expected_nt: int | None = None,
) -> tuple[list[str], list[str]]:
    """Select activated (``hATexo*``) and non-activated (``hNTexo*``) T-cell EV runs by explicit prefix."""
    cols = list(columns)
    if len(cols) != len(set(cols)):
        raise ValueError("Duplicate T-cell run identifiers")
    at = sorted(c for c in cols if str(c).startswith("hATexo"))
    nt = sorted(c for c in cols if str(c).startswith("hNTexo"))
    if len(at) + len(nt) != len(cols) or not at or not nt:
        raise ValueError("T-cell run IDs must carry explicit hATexo/hNTexo condition prefixes")
    if expected_at is not None and len(at) != expected_at:
        raise ValueError(f"Expected {expected_at} activated runs, found {len(at)}")
    if expected_nt is not None and len(nt) != expected_nt:
        raise ValueError(f"Expected {expected_nt} non-activated runs, found {len(nt)}")
    return at, nt


def positive_ratio(numerator: float, denominator: float, label: str) -> float:
    """Compute a checked finite ratio with strictly positive denominator."""
    num, den = float(numerator), float(denominator)
    if not np.isfinite([num, den]).all() or den <= 0:
        raise ValueError(f"{label}: ratio requires finite values and a positive denominator")
    return num / den


def bh_preserve_family(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjustment preserving the full declared hypothesis family size.

    Undefined tests (NaN) occupy conservative p=1 slots when adjusting defined
    tests so the family denominator never shrinks silently, while their own
    adjusted values remain NaN.
    """
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("Expected a nonempty one-dimensional P-value array")
    finite = np.isfinite(p)
    if ((p[finite] < 0) | (p[finite] > 1)).any():
        raise ValueError("P values outside [0, 1]")
    filled = np.where(finite, p, 1.0)
    order = np.argsort(filled, kind="stable")
    sorted_q = np.minimum.accumulate((filled[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(sorted_q, 1.0)
    q[~finite] = np.nan
    return q


def checked_ols_group_contrast(
    y_tum: pd.DataFrame,
    c_tum: pd.Series,
    y_nor: pd.DataFrame,
    c_nor: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identifier-aligned, rank-checked ordinary least squares group contrast with covariate adjustment."""
    validate_numeric_matrix(y_tum, "Group-1 score matrix")
    validate_numeric_matrix(y_nor, "Group-0 score matrix")
    if list(y_tum.columns) != list(y_nor.columns):
        raise ValueError("Outcome columns differ between comparison groups")
    covariates = []
    for y, c, label in [(y_tum, c_tum, "group-1"), (y_nor, c_nor, "group-0")]:
        if not isinstance(c, pd.Series) or c.index.has_duplicates or set(c.index) != set(y.index):
            raise ValueError(f"{label}: covariate identifiers do not match score rows")
        covariates.append(c.reindex(y.index).to_numpy(dtype=float))
    y = pd.concat([y_tum, y_nor]).to_numpy(dtype=float)
    cv = np.concatenate(covariates)
    if not np.isfinite(cv).all():
        raise ValueError("Nonfinite covariate entries")
    cv = cv - cv.mean()
    group = np.r_[np.ones(len(y_tum)), np.zeros(len(y_nor))]
    x = np.column_stack([np.ones(len(y)), group, cv])
    rank = int(np.linalg.matrix_rank(x))
    if rank != x.shape[1] or len(y) <= rank:
        raise ValueError("OLS design is rank deficient or lacks residual degrees of freedom")
    coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    covariance_factor = float(np.linalg.inv(x.T @ x)[1, 1])
    se = np.sqrt(np.sum(resid ** 2, axis=0) / (len(y) - rank) * covariance_factor)
    tvalue = np.divide(coef[1], se, out=np.full_like(se, np.nan), where=se > 0)
    pvalue = 2 * stats.t.sf(np.abs(tvalue), df=len(y) - rank)
    return coef[1], tvalue, pvalue


def compare_keyed_tables(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: list[str],
    values: list[str],
    require_same_keys: bool = True,
    atol: float = 1e-10,
) -> dict[str, float]:
    """Compare numerical columns across uniquely keyed tables, rejecting empty/duplicate/incomplete joins."""
    for label, frame in [("left", left), ("right", right)]:
        absent = set(keys + values) - set(frame.columns)
        if absent or frame.empty or frame.duplicated(keys).any():
            raise ValueError(f"{label}: empty/ambiguous comparison or missing columns {sorted(absent)}")
    joined = left[keys + values].merge(
        right[keys + values],
        on=keys,
        how="outer",
        suffixes=("_left", "_right"),
        indicator=True,
        validate="one_to_one",
    )
    if require_same_keys and not joined["_merge"].eq("both").all():
        raise ValueError("Comparison tables have different key sets")
    matched = joined[joined["_merge"] == "both"]
    if matched.empty or len(matched) != len(right):
        raise ValueError("No complete match for comparison rows")
    diffs: dict[str, float] = {}
    for value in values:
        a = matched[value + "_left"].to_numpy(float)
        b = matched[value + "_right"].to_numpy(float)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite comparison values")
        diffs[value] = float(np.max(np.abs(a - b)))
        if not np.allclose(a, b, rtol=0, atol=atol):
            raise ValueError(f"{value}: matched rows differ by up to {diffs[value]}")
    return diffs
