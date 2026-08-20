import argparse
import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, classification_report, roc_curve
import shap
import joblib

from src.data_loader import load_single_ticker, load_multiple_tickers
from src.features import create_features, FEATURES


def plot_confusion_matrix(cm, save_path=None):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Матрица ошибок')
    plt.ylabel('Истинный класс')
    plt.xlabel('Предсказанный класс')
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, features, save_path=None):
    importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance.head(15), x='importance', y='feature')
    plt.title('Топ-15 важных признаков')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_proba, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'ROC-AUC = {roc_auc_score(y_true, y_proba):.4f}')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC-кривая')
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def plot_shap_summary(model, X_sample, save_path=None):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Оценка модели и создание отчётов")
    parser.add_argument("--ticker", type=str, default=None)
    parser.add_argument("--tickers", type=str, nargs="+", default=None)
    parser.add_argument("--model_path", type=str, default="models/lgbm_volatility.pkl")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--figures_dir", type=str, default="reports/figures")
    args = parser.parse_args()

    # Загрузка данных
    if args.ticker:
        df = load_single_ticker(args.ticker)
    elif args.tickers:
        df = load_multiple_tickers(args.tickers)
    else:
        df = load_single_ticker("AAPL")  # fallback

    df_feat = create_features(df, horizon=args.horizon)

    split_idx = int(len(df_feat) * 0.8)
    test = df_feat.iloc[split_idx:]

    X_test = test[FEATURES]
    y_test = test["Target"]

    # Загрузка модели
    model = joblib.load(args.model_path)

    # Предсказания
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Метрики
    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }

    print("\n=== Результаты на тестовом наборе ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Down", "Up"]))

    # Бенчмарки
    baseline_always_up = np.ones_like(y_test)
    baseline_prev_vol = (X_test["rolling_vol_5d"] > X_test["rolling_vol_21d"]).astype(int)

    bench_metrics = {
        "always_up_auc": roc_auc_score(y_test, baseline_always_up),
        "prev_vol_auc": roc_auc_score(y_test, baseline_prev_vol)
    }
    print("\n=== Бенчмарки ===")
    print(f"Always Up ROC-AUC: {bench_metrics['always_up_auc']:.4f}")
    print(f"5d > 21d ROC-AUC: {bench_metrics['prev_vol_auc']:.4f}")

    # Сохранение метрик
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    all_metrics = {**metrics, **bench_metrics}
    with open(os.path.join(os.path.dirname(args.model_path), "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=4)

    # Создание графиков
    os.makedirs(args.figures_dir, exist_ok=True)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    plot_confusion_matrix(cm, save_path=os.path.join(args.figures_dir, "confusion_matrix.png"))

    # Feature importance
    plot_feature_importance(model, FEATURES, save_path=os.path.join(args.figures_dir, "feature_importance.png"))

    # ROC curve
    plot_roc_curve(y_test, y_proba, save_path=os.path.join(args.figures_dir, "roc_curve.png"))

    # SHAP summary
    sample = X_test.sample(min(100, len(X_test)), random_state=42)
    plot_shap_summary(model, sample, save_path=os.path.join(args.figures_dir, "shap_summary.png"))

    print(f"\nГрафики сохранены в {args.figures_dir}")


if __name__ == "__main__":
    main()