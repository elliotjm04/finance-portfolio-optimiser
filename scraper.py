import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

time_window = "6mo"
normalise = True #True = % growth (starting at 100), False = raw USD prices
#list of tickers, add specific ones in same notation as below
#limit to 20 tickers at a time
tickers = {
	"SPY": "S&P 500 ETF",
    "QQQ": "NASDAQ ETF",
    "DIA": "Dow Jones ETF",
    "IWM": "Russell 2000 ""ETF",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "TSLA": "Tesla",
    "AMZN": "Amazon",
    "NVDA": "Nvidia",
    "INTC": "Intel",
    "META": "Meta",
    "GOOG": "Google",
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum"

}

# download last 1yr of daily data
data = yf.download(list(tickers.keys()), period="1y", interval="1d")['Close']

data.to_csv("market_indices.csv")

window_map = {
	"1w": "7D",
	"2w": "14D",
	"1mo": "30D",
	"3mo": "90D",
	"6mo": "180D",
	"1y": "365D"
}

if time_window in window_map:
	filtered_data = data.last(window_map[time_window])
else:
	filtered_data = data #default

if normalise:
	filtered_data = filtered_data / filtered_data.iloc[0] * 100
	ylabel = "Normalised Value (Start = 100)"
else:
	ylabel = "Index Value (USD)"

filtered_data = filtered_data.fillna(method="ffill")

plt.figure(figsize=(12, 6))
for ticker, name in tickers.items():
	plt.plot(filtered_data.index, filtered_data[ticker], label=name)

plt.title(f"Market Assets - Closing Prices ({time_window}, normalise={normalise})")
plt.xlabel("Date")
plt.ylabel(ylabel)
plt.legend(loc="upper left", fontsize=8)
plt.grid(True)

# plt.savefig("market_assets_{time_window}_norm{normalise}.png", dpi=300)
plt.show()

#expected returns and covariant matrix
returns = filtered_data.pct_change().dropna()
expected_returns = returns.mean() * 252 #252 trading days /yr
cov_matrix = returns.cov() * 252

#portfolio metrics
weights = np.array([1/len(expected_returns)] * len(expected_returns))
port_return = np.dot(weights, expected_returns)
port_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

