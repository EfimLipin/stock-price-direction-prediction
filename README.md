# Stock Volatility Prediction

Предсказание роста краткосрочной волатильности на основе исторических данных.

## Задача
Предсказать, вырастет ли 5-дневная волатильность доходностей по сравнению с текущей. Бинарная классификация.

## Данные
Источник: [Kaggle: Price Volume Data for all US Stocks & ETFs](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)

Используемые тикеры: AAPL, MSFT и TSLA.

## Методология
1. **EDA:** анализ цен, доходностей, распределений, сезонности.
2. **Feature Engineering:** 30+ признаков (лаги, SMA, волатильность, RSI, MACD, Bollinger Bands, календарные).
3. **Модели:** Logistic Regression (baseline), LightGBM.
4. **Валидация:** TimeSeriesSplit (5 фолдов), тест на последних 20% данных.
5. **Интерпретация:** SHAP, важность признаков.

## Результаты

| Model                | ROC-AUC | Accuracy | F1    |
|----------------------|---------|----------|-------|
| Always Up (baseline) | 0.500   | 0.503    | 0.669 |
| Logistic Regression  | 0.623   | 0.566    | 0.345 |
| **LightGBM**         | **0.745** | **0.675** | **0.702** |

## Установка и запуск

### Локально
```bash
git clone https://github.com/EfimLipin/stock-volatility-prediction
cd stock-volatility-prediction
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt