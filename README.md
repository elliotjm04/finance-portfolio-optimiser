# Ubuntu Financial Analytics

This project combines **Python, quantitative finance, and data science** to fetch live market data, analyse returns, and build **Markowitz portfolio optimisations**.

Developed initially on a Raspberry Pi 5, the project demonstrates resourceful computing, scalable data analysis, and practical application of financial theory.

---

## Features
- Fetches stock, ETF, and crypto prices using Yahoo Finance (`yfinance`)
- Cleans and forward-fills missing data for continuous analysis
- Normalises and plots performance with user-defined time windows
- Calculates expected annual returns and covariance matrix of assets
- Builds Efficient Frontier portfolios and finds **Max Sharpe Ratio portfolio**
- Outputs optimal portfolio weights and metrics (`.csv` + visualisations)

---

## Example Outputs
- `efficient_frontier.png`
  Shows random portfolios (scatter cloud), efficient frontier (curve), and optimal Sharpe portfolio (star).

- `optimal_weights.csv`
  Asset allocation in the max-Sharpe portfolio.

---

## How It Works
1. **Data ingestion**: Yahoo Finance API → cleaned dataframe of asset prices 
2. **Returns & risk metrics**: Daily % returns → annualised expected returns + covariance 
3. **Optimisation**: SciPy’s `minimize` with constraints (weights ≥ 0, sum to 1) 
4. **Efficient Frontier**: Sweep of target returns → minimum-volatility portfolio 
5. **Random Portfolios**: Monte Carlo sampling → comparison cloud 
6. **Sharpe Optimisation**: Portfolio with the best risk-adjusted return 

---

## Limitations & Notes
- Missing values can cause gaps → fixed with forward-filling (`ffill`) 
- If expected returns are very low relative to the **risk-free rate**, the optimiser may assign 0% to all assets 
- Highly correlated assets (e.g. tech-heavy portfolio) can make the covariance matrix nearly singular → optimiser becomes sensitive 
- No transaction costs, liquidity constraints, or leverage limits are modelled 
- Results are **historical and purely illustrative** — not investment advice! 

---

## Requirements
Tested on **Ubuntu 23.04** and **Raspberry Pi 5 (Debian Bookworm)**. 

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas matplotlib yfinance scipy

