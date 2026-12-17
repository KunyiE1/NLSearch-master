"""Target-decoy q-values for one top-scoring match per spectrum."""
import numpy as np
import pandas as pd


def compute_psm_q_values(df: pd.DataFrame, score_col: str = "score",
                         is_decoy_col: str = "is_decoy") -> pd.DataFrame:
    """Group tied scores before computing cumulative D/T at each cutoff."""
    ordered = df.sort_values(score_col, ascending=False, kind="stable").reset_index(drop=True)
    scores = ordered[score_col].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("All scores must be finite.")
    if ordered.empty:
        return ordered.assign(q_value=np.empty(0))

    # Cumulative counts at the last row of each equal-score group.
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) + 1
    decoys = ordered[is_decoy_col].to_numpy(dtype=bool).cumsum()[ends - 1]
    targets = ends - decoys
    ratios = np.divide(decoys, targets, out=np.ones(len(ends)), where=targets > 0)
    q = np.minimum.accumulate(np.minimum(ratios, 1.0)[::-1])[::-1]
    ordered["q_value"] = np.repeat(q, np.diff(np.r_[0, ends]))
    return ordered
