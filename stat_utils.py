import numpy as np
import pandas as pd


def sharpe_ratio(Q: pd.Series) -> float:
    """
    Annualized Sharpe Ratio calculation. Computed from the Fictitious P&L as
    described in the paper:
    Q: pd.Series = Fictitious P&L
    """
    q_diff = Q.diff()
    return np.sqrt(12) * q_diff.mean() / np.sqrt(q_diff.var())


def t_stat(SR: float, N: float) -> float:
    """
    Computation of the t-stat using
    SR: float = Sharpe Ratio
    N: float = Number of years over which the strategy is active
    """
    return SR * np.sqrt(N)


SPLIT_DATE = "2013-12-31"


def split_sr_tstat(Q: pd.Series, split: str = SPLIT_DATE) -> dict[str, float]:
    """
    SR and t-stat before and after `split`, on a cumulative P&L Q (burn-in
    removed).
    """
    Q = Q[15:]  # burn-in TODO: Implement a general burn-in
    parts = {
        "in-sample": Q.loc[:split],  # up to and including Dec 2013
        "out-of-sample": Q.loc[split:],
    }  # starts at Dec 2013 so .diff() keeps the Jan 2014 increment
    res = {}
    for name, part in parts.items():
        sr = sharpe_ratio(part)
        res[f"SR {name}"] = sr
        res[f"t-stat {name}"] = t_stat(
            sr, (len(part) - 1) / 12
        )  # number of monthly increments / 12
    return res
