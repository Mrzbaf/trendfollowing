"""
Synthetic price data for validating the trend-following pipeline.

Random walk: monthly price changes are independent, so past prices carry no
information about future changes. A correct (look-ahead-free) trend strategy
must then have a Sharpe ratio of 0 on average, with spread ~ 1/sqrt(N_years).

Setting phi > 0 gives AR(1) price changes (built-in momentum). That is a
positive control: there the trend strategy should earn a positive SR.
"""

import numpy as np
import pandas as pd


def random_walk_prices(
    start: str,
    end: str,
    n_assets: int = 20,
    sigma: float = 1.0,
    drift: float = 0.0,
    phi: float = 0.0,
    p0: float = 100.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Simulate month-end prices p(t) = p(t-1) + dp(t) for n_assets independent assets.

    dp(t) = drift + phi * (dp(t-1) - drift) + sigma * eps(t),  eps ~ N(0, 1) i.i.d.

    start, end : str = date range (month-end dates, same convention as the real data)
    n_assets   : int = number of independent assets (columns)
    sigma      : float = standard deviation of the monthly shock
    drift      : float = mean monthly price change (0 = pure random walk)
    phi        : float = lag-1 autocorrelation of price changes (0 = random walk)
    p0         : float = starting price
    seed       : int = random seed, for reproducibility

    Returns a DataFrame indexed by month-end dates, one column per asset.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="ME")
    n = len(dates)

    eps = rng.standard_normal((n, n_assets)) * sigma
    dp = np.empty((n, n_assets))
    dp[0] = drift + eps[0]
    for t in range(1, n):
        dp[t] = drift + phi * (dp[t - 1] - drift) + eps[t]
    dp[0] = 0.0  # first price is p0 exactly

    prices = p0 + np.cumsum(dp, axis=0)
    columns = [f"asset_{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=dates, columns=columns)
