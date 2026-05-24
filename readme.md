@@ -13,25 +13,46 @@ This command returns a dataframe which can be further modified to add new column
``` python
tata_power = YahooFinance('TATAPOWER.NS', result_range='1mo', interval='15m', dropna='True').result
```


### Demo
![Alt Text](/res/demo.gif)

## Installation

``` bash
git clone https://github.com/mayankwadhwa/yahoo_finance_api.git
cd yahoo_finance_api
python setup.py install
```

### Requirements

- Pandas
- Request

### Note

Make sure to use TICKER symbol from yahoo finance website
https://in.finance.yahoo.com/ 

## Forecast model example (Gradient Boosting)

```python
from yahoo_finance_api import StockForecastModel

model = StockForecastModel(
    stock_ticker="AAPL",
    market_cap_usd=2_900_000_000_000,
    category_label="technology"
)

artifacts = model.train()
print("MAE:", artifacts.mae)
print("R2:", artifacts.r2)
print("Predicted next 1-month change:", model.predict_latest())
```

The model uses daily OHLCV, 20/120/200-day moving averages, price-weighted
volume for 1-week and 1-month windows, weekly gold and VIX changes, and a
large-cap (>10B) indicator with stock category encoding.