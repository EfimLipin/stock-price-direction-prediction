import pandas as pd
from pathlib import Path
from typing import List, Optional


def load_single_ticker(ticker: str = "AAPL", raw_path: str = "data/raw") -> pd.DataFrame:
    """
    Загружает и подготавливает данные одного тикера.

    Args:
        ticker: Тикер акции (например, "AAPL").
        raw_path: Путь к папке с исходными данными.

    Returns:
        DataFrame с колонками Date, Open, High, Low, Close, Volume.
    """
    file_path = Path(raw_path) / f"{ticker.lower()}.us.txt"
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_multiple_tickers(tickers: List[str], raw_path: str = "data/raw") -> pd.DataFrame:
    """
    Загружает и объединяет данные нескольких тикеров.

    Args:
        tickers: Список тикеров (например, ["AAPL", "MSFT"]).
        raw_path: Путь к папке с данными.

    Returns:
        Объединённый DataFrame с дополнительной колонкой Ticker.
    """
    frames = []
    for ticker in tickers:
        df = load_single_ticker(ticker, raw_path)
        df["Ticker"] = ticker
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("Date").reset_index(drop=True)
    return combined