import pandas as pd
import pytest
from src.data_loader import load_single_ticker


def test_load_single_ticker_columns():
    # Этот тест предполагает наличие файла data/raw/aapl.us.txt
    try:
        df = load_single_ticker("AAPL")
    except FileNotFoundError:
        pytest.skip("Файл данных не найден, тест пропущен")
    expected_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    for col in expected_cols:
        assert col in df.columns


def test_load_single_ticker_sorted_by_date():
    try:
        df = load_single_ticker("AAPL")
    except FileNotFoundError:
        pytest.skip("Файл данных не найден, тест пропущен")
    assert df["Date"].is_monotonic_increasing