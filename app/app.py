import os
import sys

# Нахождение корня проекта (для Docker) (на один уровень выше папки app/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Принудительное добавление корня в пути поиска модулей (для Docker)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


import streamlit as st
import pandas as pd
import joblib
from src.data_loader import load_single_ticker
from src.features import create_features, FEATURES

# Настройка страницы
st.set_page_config(page_title="Volatility Predictor", layout="wide")
st.title("Прогноз волатильности акций")

# Информация о модели
st.info("Модель предсказывает, вырастет ли 5-дневная волатильность по сравнению с текущей 5-дневной волатильностью.")

# Боковая панель выбора тикера
ticker = st.sidebar.selectbox("Выберите тикер", ["AAPL", "MSFT", "TSLA"])

# Фиксированный горизонт модели
HORIZON = 5

# Загрузка данных с кэшированием
@st.cache_data
def load_data(ticker: str) -> pd.DataFrame:
    """Загружает исходные данные тикера."""
    return load_single_ticker(ticker)

@st.cache_data
def load_features(ticker: str, horizon: int) -> pd.DataFrame:
    """Создаёт признаки для тикера."""
    df_raw = load_data(ticker)
    return create_features(df_raw, horizon)

# Загрузка модели с кэшированием ресурсов
@st.cache_resource
def load_model(model_path: str):
    """Загружает модель из файла."""
    try:
        model = joblib.load(model_path)
        return model
    except FileNotFoundError:
        st.error(f"Модель не найдена по пути: {model_path}. Сначала обучите модель с помощью `python -m src.train --ticker {ticker}`.")
        st.stop()

# Путь к модели (предполагаем одну модель)
MODEL_PATH = "models/lgbm_volatility.pkl"
model = load_model(MODEL_PATH)

# Загрузка данных
df_raw = load_data(ticker)
df_feat = load_features(ticker, HORIZON)

# График цены закрытия
st.subheader("Цена закрытия")
st.line_chart(df_raw.set_index("Date")["Close"].tail(500))

# График волатильности (5-дневная, соответствует горизонту модели)
st.subheader("Историческая 5-дневная волатильность")
st.line_chart(df_feat.set_index("Date")["rolling_vol_5d"].tail(500))

# Предсказание на последней доступной дате
last_row = df_feat[FEATURES].iloc[[-1]]
proba = model.predict_proba(last_row)[0, 1]
prediction = "ВЫРАСТЕТ" if proba > 0.5 else "НЕ ВЫРАСТЕТ"

# Отображение метрик
col1, col2 = st.columns(2)
col1.metric("Вероятность роста волатильности", f"{proba:.1%}")
col2.metric("Предсказание", prediction)

# Важность признаков
st.subheader("Топ-10 важных признаков")
importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False).head(10)

st.bar_chart(importance.set_index("feature"))

# Примечание о данных
st.caption(f"Данные: {ticker} (2000–2021). Модель обучена на {ticker} с горизонтом {HORIZON} дней.")