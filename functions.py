import numpy as np
import yfinance as yf
import pandas as pd


def to_monthly(s: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function. Get only the Month End data from yfinance datasets
    """
    return s.resample("ME").last()


# TODO: Review Formulas
def get_price_level(price: pd.Series, n: int, lag: int = 1) -> pd.Series:
    """
    Calculate the price level as an exponential moving average
    price: pd.Series = Series with the price of the asset
    n : int = number of months as a decay rate
    lag: int = The EMA is computed with k lag: EMA(t-k)
    """
    price_level = price.ewm(alpha=1 / n, adjust=False).mean().shift(1)
    return price_level


def get_volatility(price_change: pd.Series, decay_rate: int) -> pd.Series:
    """
    Calculate the volatility as an Exponential moving average of the absolute
    price changes
    price_change: pd.Series = price changes p(t)-p(t-1)
    n: int = number of months as a decay rate
    """
    return price_change.abs().ewm(alpha=1 / decay_rate, adjust=False).mean()


def get_signal(
    price: pd.Series, price_level: pd.Series, volatility: pd.Series
) -> pd.Series:
    """
    Calculate the Signal using
    price, price level and volatility: pd.Series = Series containing the data
    """
    sig = (price - price_level) / volatility
    return sig.shift(1)


def get_fictitious_PL(
    price_diff: pd.Series, volatility: pd.Series, signal: pd.Series
) -> pd.Series:
    """
    Calculate Q (Fictitious P&L) for a fixed decay alpha = 1/n
    price_diff = must compute the price changes first
    volatility = at fixed alpha
    signal = at the same alpha
    """
    signal_sign = np.sign(signal)
    vol_shift = volatility.shift(1)
    pd_shift = price_diff.shift(-1)
    q_terms = signal_sign * pd_shift / vol_shift
    return q_terms.cumsum().shift(1)


def process_price_data(price: pd.Series, decay_rate: int) -> pd.DataFrame:
    """
    With price: pd.Series and a decay_rate: int (in months), compute the
    columns:
    price changes,
    price level,
    volatility,
    signal,
    Fictitious P&L.
    Returns a database with the price and these columns (in order)
    """
    processed_data = pd.DataFrame()
    processed_data[f"{price.name}"] = price
    processed_data["Price Change"] = price.diff()
    processed_data["Price Level"] = get_price_level(price, decay_rate)
    processed_data["Volatility"] = get_volatility(
        processed_data["Price Change"], decay_rate
    )
    processed_data["Signal"] = get_signal(
        price, processed_data["Price Level"], processed_data["Volatility"]
    )
    processed_data["Fictitious P&L"] = get_fictitious_PL(
        processed_data["Price Change"],
        processed_data["Volatility"],
        processed_data["Signal"],
    )
    return processed_data


def sharpe_ratio():
    pass


def t_stat():
    pass
