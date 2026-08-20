import pandas as pd
import pytest
from src.features import create_features


@pytest.fixture
def sample_df():
    """Создаёт синтетический DataFrame с нужными колонками."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    df = pd.DataFrame({
        "Date": dates,
        "Open": [100 + i * 0.1 for i in range(100)],
        "High": [101 + i * 0.1 for i in range(100)],
        "Low": [99 + i * 0.1 for i in range(100)],
        "Close": [100.5 + i * 0.1 for i in range(100)],
        "Volume": [1_000_000 + i * 100 for i in range(100)]
    })
    return df


def test_create_features_no_nan(sample_df):
    result = create_features(sample_df, horizon=5)
    assert result.isnull().sum().sum() == 0


def test_create_features_target_binary(sample_df):
    result = create_features(sample_df, horizon=5)
    assert set(result["Target"].unique()).issubset({0, 1})


def test_create_features_has_required_columns(sample_df):
    result = create_features(sample_df, horizon=5)
    required = ["Close", "Return", "rolling_vol_5d", "Target"]
    for col in required:
        assert col in result.columns, f"Отсутствует колонка {col}"