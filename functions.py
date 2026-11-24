import yfinance as yf
import pandas as pd


def to_monthly(s: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function. Get only the Month End data from yfinance datasets
    """
    return s.resample("ME").last()


def get_actual_price(s: pd.DataFrame):
    pass


def get_signal_from_price(s: pd.Series, decay_rate: int = 5) -> pd.DataFrame:
    """
    decay_rate is the number of months
    Function to apply the formulas to price series data:
    Delta(t) = p(t+1) - p(t)
    <p>(n,t) = EMA(t) = 1/n * p(t) + (1-1/n)*EMA(t-1) excluding p(t) itself
    volatility(n,t) = EMA of Delta(t).abs()
    Signal(n,t) = (p(t-1) - <p>(n,t-1))/volatility(n,t-1)
    """
    series_name = s.name
    s_dataFrame: pd.DataFrame = s.to_frame()
    s_dataFrame[f"Delta {series_name}"] = -s_dataFrame.diff(-1)
    s_dataFrame[f"{series_name} EMA n = {decay_rate} rate"] = (
        s_dataFrame[f"{series_name}"].ewm(alpha=1 / decay_rate, adjust=False).mean()
    ).shift(1)
    s_dataFrame[f"Volatility n = {decay_rate}"] = (
        s_dataFrame[f"Delta {series_name}"]
        .abs()
        .ewm(alpha=1 / decay_rate, adjust=False)
        .mean()
    )
    s_dataFrame[f"Signal n = {decay_rate}"] = (
        s_dataFrame[f"{series_name}"].shift(1)
        - s_dataFrame[f"{series_name} EMA n = {decay_rate} rate"].shift(1)
    ) / s_dataFrame[f"Volatility n = {decay_rate}"]
    return s_dataFrame
