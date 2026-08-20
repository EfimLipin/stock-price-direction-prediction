import argparse
import joblib
from src.data_loader import load_single_ticker
from src.features import create_features, FEATURES


def predict_for_ticker(ticker: str = "AAPL", model_path: str = "models/lgbm_volatility.pkl", horizon: int = 5):
    """
    Выводит предсказание роста волатильности на последней доступной дате.
    """
    df = load_single_ticker(ticker)
    df_feat = create_features(df, horizon=horizon)

    last_row = df_feat[FEATURES].iloc[[-1]]
    last_date = df_feat["Date"].iloc[-1]

    model = joblib.load(model_path)
    proba = model.predict_proba(last_row)[0, 1]

    prediction = "ВОЛАТИЛЬНОСТЬ ВЫРАСТЕТ" if proba > 0.5 else "ВОЛАТИЛЬНОСТЬ НЕ ВЫРАСТЕТ"

    print(f"Тикер: {ticker}")
    print(f"Дата: {last_date.date()}")
    print(f"Вероятность роста волатильности: {proba:.2%}")
    print(f"Предсказание: {prediction}")

    return proba


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--model_path", default="models/lgbm_volatility.pkl")
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()
    predict_for_ticker(args.ticker, args.model_path, args.horizon)