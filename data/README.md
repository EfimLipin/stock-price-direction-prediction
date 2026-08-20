# Данные

## Источник
Kaggle: [Price Volume Data for all US Stocks & ETFs](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)

## Файлы
- aapl.us.txt — Apple Inc.
- msft.us.txt — Microsoft Corp.
- tsla.us.txt — Tesla Inc.
- (можно добавить доп. тикеры)

## Формат
CSV с разделителем запятая, колонки:
- Date: YYYY-MM-DD
- Open, High, Low, Close: float, USD
- Volume: int, количество акций
- OpenInt: int (всегда 0 для акций)

## Ограничения
- Цены не скорректированы на дивиденды и сплиты.
- Данные содержат только дневные бары.
- Нет данных премаркета/постмаркета.