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
