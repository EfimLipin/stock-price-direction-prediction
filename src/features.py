import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands


def create_features(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """
    Создаёт признаки и целевую переменную для модели.

    Целевая переменная: бинарный признак, вырастет ли волатильность за horizon дней
    по сравнению с текущей 5-дневной волатильностью.

    Args:
        df: DataFrame с колонками Date, Open, High, Low, Close, Volume.
        horizon: Горизонт предсказания волатильности (дней).

    Returns:
        DataFrame с признаками и колонкой Target, без пропусков.
    """
    X = df.copy()

    if 'Date' in X.columns:
        X = X.sort_values('Date').reset_index(drop=True)

    # Базовая доходность
    X["Return"] = X["Close"].pct_change()

    # Лаги цены
    for i in range(1, 6):
        X[f"Close_lag_{i}"] = X["Close"].shift(i)

    # Доходности за периоды
    for i in [3, 5, 10, 20]:
        X[f"Return_for_last_{i}_days"] = X["Close"].pct_change(i)

    # Скользящие средние
    for i in [5, 10, 20]:
        X[f"SMA_{i}"] = X["Close"].rolling(i).mean()

    # Моментум
    X["sma_diff_pct"] = (X["SMA_20"] - X["SMA_5"]) / X["SMA_5"] * 100

    # Волатильность
    X["rolling_vol_5d"] = X["Return"].rolling(5).std()
    X["rolling_vol_21d"] = X["Return"].rolling(21).std()

    # Объёмные признаки
    X["Volume_ratio_20d"] = X["Volume"] / X["Volume"].rolling(20).mean()
    X["Volume_daily_diff"] = X["Volume"].pct_change()

    # Технические индикаторы
    X["rsi"] = RSIIndicator(close=X["Close"], window=14).rsi()

    macd = MACD(close=X["Close"], window_fast=12, window_slow=26, window_sign=9)
    X["macd"] = macd.macd()
    X["macd_signal"] = macd.macd_signal()
    X["macd_diff"] = macd.macd_diff()

    bb = BollingerBands(close=X["Close"], window=20, window_dev=2)
    X["bb_high"] = bb.bollinger_hband()
    X["bb_low"] = bb.bollinger_lband()
    X["bb_mid"] = bb.bollinger_mavg()
    X["bb_position"] = (X["Close"] - X["bb_low"]) / (X["bb_high"] - X["bb_low"])
    X["bb_width"] = (X["bb_high"] - X["bb_low"]) / X["bb_mid"]

    # Календарные признаки
    X["Weekday"] = X["Date"].dt.day_name()
    X["month_num"] = X["Date"].dt.month
    X = pd.get_dummies(X, columns=["Weekday"], prefix="day", dtype=int)
    X["month_sin"] = np.sin(2 * np.pi * X["month_num"] / 12)
    X["month_cos"] = np.cos(2 * np.pi * X["month_num"] / 12)

    # Целевая переменная: рост волатильности
    future_vol = X["Return"].rolling(horizon).std().shift(-horizon)
    X["Target"] = (future_vol > X["rolling_vol_5d"]).astype(int)

    # Очистка NaN
    X = X.dropna().reset_index(drop=True)

    return X


# Список признаков, используемых для модели
FEATURES = [
    'rolling_vol_5d', 'rolling_vol_21d',
    'Volume_ratio_20d', 'Volume_daily_diff',
    'rsi', 'macd_diff', 'bb_width', 'bb_position',
    'sma_diff_pct',
    'Return_for_last_5_days', 'Return_for_last_10_days',
    'day_Monday', 'day_Friday',
    'month_sin', 'month_cos'
]