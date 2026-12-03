import numpy as np
import yfinance as yf
import pandas as pd


def to_monthly(s: pd.DataFrame) -> pd.DataFrame:
    """
    Helper function. Get only the Month End data from yfinance datasets
    """
    return s.resample("ME").last()


def get_price_level(price: pd.Series, n: int) -> pd.Series | pd.DataFrame:
    """
    Calculate the price level as an exponential moving average
    price: pd.Series = Series with the price of the asset
    n : int = number of months as a decay rate
    """
    price_level = price.ewm(alpha=1 / n, adjust=False).mean().shift(1)
    return price_level


def get_volatility(
    price_change: pd.Series, decay_rate: int
) -> pd.Series | pd.DataFrame:
    """
    Calculate the volatility as an Exponential moving average of the absolute
    price changes
    price_change: pd.Series = price changes p(t)-p(t-1)
    n: int = number of months as a decay rate
    """
    return price_change.abs().ewm(alpha=1 / decay_rate, adjust=False).mean()


def get_signal(
    price: pd.Series, price_level: pd.Series, volatility: pd.Series
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Signal using
    price, price level and volatility: pd.Series = Series containing the data
    """
    sig = (price - price_level) / volatility
    return sig.shift(1)


def get_fictitious_PL(
    price_diff: pd.Series, volatility: pd.Series, signal: pd.Series
) -> pd.Series | pd.DataFrame:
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


def get_long_only_PL(
    price_diff: pd.Series, volatility: pd.Series
) -> pd.Series | pd.DataFrame:
    """
    Calculate Q (Fictitious P&L) for a fixed decay alpha = 1/n
    price_diff = must compute the price changes first
    volatility = at fixed alpha
    signal = at the same alpha
    """
    vol_shift = volatility.shift(1)
    pd_shift = price_diff.shift(-1)
    q_terms = pd_shift / vol_shift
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


# Trading quantities from a processed DataFrame (output of process_price_data)
def get_position(processed: pd.DataFrame) -> pd.Series:
    """
    Position held from t to t+1, as in Eq. 2: sign[s(t)] / sigma(t-1)
    processed: pd.DataFrame = output of process_price_data
    """
    return np.sign(processed["Signal"]) / processed["Volatility"].shift(1)


def get_pl_terms(processed: pd.DataFrame) -> pd.Series:
    """
    Gross P&L earned from t to t+1, booked at t: pos(t) * [p(t+1) - p(t)].
    These are the increments that get_fictitious_PL accumulates into Q.
    processed: pd.DataFrame = output of process_price_data
    """
    return get_position(processed) * processed["Price Change"].shift(-1)


def get_turnover(processed: pd.DataFrame) -> pd.Series:
    """
    Notional traded at t: p(t) * |pos(t) - pos(t-1)|. Counts both sign flips
    and the monthly resizing of the 1/sigma position.
    processed: pd.DataFrame = output of process_price_data (first column = price)
    """
    price = processed.iloc[:, 0]
    return price * get_position(processed).diff().abs()


def get_flips(processed: pd.DataFrame) -> pd.Series:
    """
    1 in the months where the position changes sign, 0 otherwise.
    processed: pd.DataFrame = output of process_price_data
    """
    return np.sign(processed["Signal"]).diff().abs() / 2


# Implement yield processing functions
# Deal with the zero cases
def par_bond_reprice(
    curr_yield_p: pd.Series, comp_per: int, T: float
) -> pd.Series | pd.DataFrame:
    """
    Computes the price of a bond from the par yield curve for a constant
    maturity construction (also for series using an including benchmark where
    we can assume c = y).
    For a constant maturity construction the coupon at time t is the yield at
    time t-1, Assuming par(face value) = 1
    curr_yield = Series containing the sampled yield at current time (per
    month) in percent.
    comp_per = coupon payments per year
    T = Time to maturity in years
    """
    y = curr_yield_p / 100
    coupon = y.shift(1)
    reprice = pd.Series(
        np.where(
            np.isclose(y, 0, atol=1e-12),
            1 + coupon * (T - 1 / 12),
            (coupon / y) * (1 - np.power(1 + y / comp_per, -comp_per * (T - 1 / 12)))
            + np.power(1 + y / comp_per, -comp_per * (T - 1 / 12)),
        ),
        index=y.index,
    )
    return reprice


def bond_ret_coup(
    reprice: pd.Series, curr_yield_p: pd.Series
) -> pd.Series | pd.DataFrame:
    """
    Bond return plus coupon earned
    """
    coupon = curr_yield_p.shift(1) / 100
    return reprice - 1 + coupon / 12


def bond_price(R: pd.Series) -> pd.Series | pd.DataFrame:
    """
    Computation of the bond price from the return.
    R = total return at time t (can be corrected with the short rate at t-1)
    """
    return (1 + R).cumprod()
