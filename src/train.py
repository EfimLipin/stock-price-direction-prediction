import argparse
import json
import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import mlflow

from src.data_loader import load_single_ticker, load_multiple_tickers
from src.features import create_features, FEATURES


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение модели предсказания волатильности")
    parser.add_argument("--ticker", type=str, default=None, help="Один тикер (например, AAPL)")
    parser.add_argument("--tickers", type=str, nargs="+", default=None, help="Список тикеров через пробел")
    parser.add_argument("--horizon", type=int, default=5, help="Горизонт предсказания (дней)")
    parser.add_argument("--model_type", choices=["lgbm", "xgb"], default="lgbm", help="Тип модели")
    parser.add_argument("--output", type=str, default="models", help="Папка для сохранения")
    parser.add_argument("--n_estimators", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--num_leaves", type=int, default=31)
    parser.add_argument("--experiment_name", type=str, default="volatility_prediction")
    return parser.parse_args()


def main():
    args = parse_args()

    # Загрузка данных
    if args.ticker:
        df = load_single_ticker(args.ticker)
        print(f"Загружен тикер: {args.ticker}")
    elif args.tickers:
        df = load_multiple_tickers(args.tickers)
        print(f"Загружены тикеры: {args.tickers}")
    else:
        raise ValueError("Необходимо указать --ticker или --tickers")

    # Создание признаков
    df_feat = create_features(df, horizon=args.horizon)
    print(f"Размер данных после feature engineering: {df_feat.shape}")

    # Разделение по времени
    split_idx = int(len(df_feat) * 0.8)
    train = df_feat.iloc[:split_idx]
    test = df_feat.iloc[split_idx:]

    X_train, y_train = train[FEATURES], train["Target"]
    X_test, y_test = test[FEATURES], test["Target"]

    # Кросс-валидация
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []

    for tr_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        model = lgb.LGBMClassifier(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            num_leaves=args.num_leaves,
            random_state=42,
            class_weight='balanced'
        )
        model.fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        cv_scores.append(auc)

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"CV ROC-AUC: {cv_mean:.4f} ± {cv_std:.4f}")

    # Финальное обучение на всём train
    final_model = lgb.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        num_leaves=args.num_leaves,
        random_state=42,
        class_weight='balanced'
    )
    final_model.fit(X_train, y_train)

    # Оценка на тесте
    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1]

    test_auc = roc_auc_score(y_test, y_proba)
    test_acc = accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred)

    print(f"\nTest ROC-AUC: {test_auc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1: {test_f1:.4f}")

    # Логирование в mlflow
    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run():
        mlflow.log_params({
            "tickers": args.tickers if args.tickers else [args.ticker],
            "horizon": args.horizon,
            "model_type": args.model_type,
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "max_depth": args.max_depth,
            "num_leaves": args.num_leaves
        })
        mlflow.log_metrics({
            "cv_roc_auc_mean": cv_mean,
            "cv_roc_auc_std": cv_std,
            "test_roc_auc": test_auc,
            "test_accuracy": test_acc,
            "test_f1": test_f1
        })
        mlflow.sklearn.log_model(
            sk_model=final_model,
            name="model",
            skops_trusted_types=[
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier"
            ]
        )

    # Сохранение модели и метрик
    os.makedirs(args.output, exist_ok=True)
    model_filename = f"{args.output}/lgbm_volatility.pkl"
    pd.to_pickle(final_model, model_filename)

    metrics = {
        "cv_roc_auc_mean": cv_mean,
        "cv_roc_auc_std": cv_std,
        "test_roc_auc": test_auc,
        "test_accuracy": test_acc,
        "test_f1": test_f1
    }
    with open(f"{args.output}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"\nМодель сохранена: {model_filename}")


if __name__ == "__main__":
    main()