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


def sharpe_se(SR: float, N: float) -> float:
    """
    Standard error of an annualized Sharpe ratio estimated over N years
    (Lo 2002, assuming i.i.d. normal returns).
    Lo's formula is per period: Var = (1 + SR_m^2 / 2) / T, with SR_m the
    monthly SR and T the number of months. With SR = sqrt(12) * SR_m and
    N = T / 12 this becomes Var = (1 + SR^2 / 24) / N.
    SR: float = annualized Sharpe Ratio
    N: float = Number of years
    """
    return np.sqrt((1 + SR**2 / 24) / N)


def implied_years(SR: float, t: float) -> float:
    """
    Sample length in years implied by a reported SR and t-stat (t = SR * sqrt(N)).
    Used to recover the paper's N from its tables.
    """
    return (t / SR) ** 2


def sr_z_score(SR_1: float, N_1: float, SR_2: float, N_2: float) -> float:
    """
    Two-sample z-score for the difference between two Sharpe ratios,
    treating the two estimates as independent:
    z = (SR_1 - SR_2) / sqrt(SE_1^2 + SE_2^2)
    """
    return (SR_1 - SR_2) / np.sqrt(
        sharpe_se(SR_1, N_1) ** 2 + sharpe_se(SR_2, N_2) ** 2
    )


def break_even_cost(q: pd.Series, turnover: pd.Series) -> float:
    """
    One-way transaction cost (fraction of notional traded) at which the total
    net P&L is zero: c* = sum(q) / sum(turnover).
    q: pd.Series = monthly gross P&L increments (e.g. from get_pl_terms)
    turnover: pd.Series = notional traded each month (e.g. from get_turnover)
    """
    ok = q.notna() & turnover.notna()
    return q[ok].sum() / turnover[ok].sum()


def net_sharpe(q: pd.Series, turnover: pd.Series, cost: float) -> float:
    """
    Annualized Sharpe ratio of the monthly P&L after paying `cost` per unit
    of notional traded: SR of q - cost * turnover.
    q: pd.Series = monthly gross P&L increments
    turnover: pd.Series = notional traded each month
    cost: float = one-way cost as a fraction of notional (1 bp = 1e-4)
    """
    net = (q - cost * turnover).dropna()
    return np.sqrt(12) * net.mean() / net.std()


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
