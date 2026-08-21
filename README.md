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
```

### Обучение
```bash
python -m src.train --ticker AAPL
# или для нескольких тикеров:
python -m src.train --tickers AAPL MSFT TSLA
```
### Оценка
```bash
python -m src.evaluate --tickers AAPL MSFT TSLA
```

### Предсказание
```bash
python -m src.predict --ticker AAPL
python -m src.predict --ticker MSFT
python -m src.predict --ticker TSLA
```

### Демо (Streamlit)
```bash
streamlit run app/app.py
```

### Docker
```bash
docker build -t volatility-predictor .
docker run -p 8501:8501 volatility-predictor
```

### Тесты
```bash
pytest tests/ -v
```

## Выводы
    Волатильность кластеризуется: текущая волатильность - сильнейший предиктор.

    Бенчмарк «5d > 21d» (текущая волатильность выше долгосрочной) дал ROC-AUC 0.26, что указывает на эффект возврата к среднему: после периодов высокой волатильности она чаще снижается. LightGBM (ROC-AUC 0.71) учитывает этот эффект и существенно превосходит инвертированное правило, что эквивалентно AUC 0.74.

    LightGBM достигает ROC-AUC 0.745, значительно лучше случайного уровня и простых бенчмарков.

    Предсказание направления цены не дало результата (ROC-AUC ~0.50) - подтверждение гипотезы эффективного рынка.

## Автор
Студент МИРЭА, ИИТ, 4 курс.
GitHub: EfimLipin