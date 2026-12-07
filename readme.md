# CQF Coursework Repository

This repository contains coursework and assignments for the Certificate in Quantitative Finance (CQF) program, focusing on financial modeling, derivatives pricing, and portfolio optimization.

## Module 1: Financial Analytics and Derivatives Pricing

This module covers fundamental tools for financial data analysis and derivative pricing models.

### Key Components:
- **Market Analytics**: Tools for loading, processing, and analyzing financial time series data, including returns computation, volatility statistics, and visual diagnostics.
- **Binomial Option Pricing**: Implementation of the Cox-Ross-Rubinstein binomial tree model for pricing European and American options, with support for Greeks calculation.
- **Stochastic Simulations**: Simulation helpers for Geometric Brownian Motion (GBM) and Ornstein-Uhlenbeck processes, including correlated multi-asset simulations.

### Files:
- `binomial_option_tree.py`
- `market_analytics.py`
- `price_simulator.py`

## Module 2: Portfolio Theory and Optimization

This module demonstrates modern portfolio theory and optimization techniques using convex optimization, along with comprehensive risk analytics.

### Key Features:
- **Portfolio Optimization Strategies**: Maximum Sharpe Ratio, Minimum Variance, and Maximum Return portfolios
- **Efficient Frontier**: Calculation and visualization of optimal portfolios along the risk-return spectrum
- **Risk Analytics**: Multiple Value at Risk (VaR) methodologies including Parametric, Historical, Monte Carlo, Modified (Cornish-Fisher), and Conditional VaR
- **Real-time Data Integration**: Automated data retrieval and analysis for various asset classes
- **Interactive Visualizations**: Plotly-based charts for portfolio statistics and efficient frontier

### Files:
- `portfolio_optimizer.py`
- `risk_analytics.py`

## Module 3: Black-Scholes Option Pricing

This module provides a comprehensive framework for pricing various option types using analytical and numerical methods.

### Key Features:
- **Analytical Pricing**: Closed-form Black-Scholes pricing for European options
- **Monte Carlo Simulation**: Variance reduction techniques for pricing European, Asian, and Barrier options
- **Greeks Calculation**: Delta, Gamma, Vega, Theta, Rho for risk management
- **Implied Volatility**: Calculation from market prices
- **Market Data Integration**: Real-time options data retrieval
- **Visualization**: Interactive plots for option analysis

### Files:
- `bs_option_pricer.py`

## Module 4: Machine Learning

This module contains examples of optimization, regression, classification,
feature selection, decision trees, and boosting.

### Key Components:
- **Regression and Optimization**: Linear regression model comparisons, logistic regression, and batch gradient descent
- **Classification**: K-nearest neighbors, loan-status decision-tree classification, and market-trend logistic and XGBoost classifiers
- **Macroeconomic Forecasting**: Rolling one-period-ahead forecasts using AR, linear regression, decision tree, random forest, and XGBoost, evaluated across configured economic periods
- **Boosting**: A from-scratch residual-based regression boosting example and an XGBoost classification workflow with randomized hyperparameter search and time-series cross-validation
- **Feature Preparation and Selection**: Percentile-based outlier clipping, correlation filtering, VIF, SelectKBest, RFE, and RFECV
- **Model Evaluation**: Classification and regression metrics, visualizations, and a basic trading-signal analysis

See [`module_4/README.md`](./module_4/README.md) for an inventory of the Python modules and a detailed explanation of estimation, prediction, boosting formulas, parameter search, and the distinction between logloss and ROC-AUC.

## Module 5: NLP in Finance and Reinforcement Learning for Trading

This module covers NLP techniques applied to financial text, and
reinforcement learning (RL) for sequential decision-making in trading and
asset allocation, plus a neural-network price-prediction baseline.

### Key Components:
- **NLP in Finance**: A notebook tour of nine frameworks, from classical bag-of-words models and sentiment classifiers to clustering/topic models, word embeddings, RNNs/LSTMs, transformers, pretrained encoders (BERT/FinBERT/FinEAS), LLMs, and quant-application pitfalls such as signal-search leakage
- **RL Trading Agents**: A custom Gymnasium environment trained with Stable-Baselines3 (PPO/A2C) on NIFTY 50 data, benchmarked against buy-and-hold, plus a minimal hand-rolled two-asset allocation environment with a random agent
- **LSTM Price Forecasting**: A Keras 3 LSTM model for next-day index-level prediction as a non-RL benchmark
- **TDBP**: A TensorFlow replication of temporal-difference backpropagation pricing for vanilla, barrier, discrete-dividend and daily-price-limit payoffs

### Files:
- `NLP.ipynb`
- `agent_stock_trading.py`
- `neural_nets.py`
- `random_agent.py`
- `TDBP/`

See [`module_5/README.md`](./module_5/README.md) and
[`module_5/TDBP/README.md`](./module_5/TDBP/README.md) for details.

## Module 6: Interest Rate and Credit Derivatives

This module contains examples of short-rate/bond-option Monte Carlo pricing,
HJM forward-rate modelling calibrated via PCA, and CDS credit-spread/hazard-rate
bootstrapping.

### Key Components:
- **Bond and Bond-Option Pricing**: Monte-Carlo pricing of a zero-coupon bond under a short-rate model, and of a European call option on a bond via the forward-bond measure
- **HJM Rate Modelling**: Forward-rate model calibrated via PCA on historical forward-rate curves under the Musiela parametrisation, with Monte-Carlo simulation and plotting utilities
- **Credit Derivatives**: CDS pricing and hazard-rate bootstrapping (flat or piecewise-constant), with default/premium legs priced both numerically and in closed form

### Files:
- `bond_option_pricing.py`
- `rates.py`
- `credit.py`

See [`module_6/README.md`](./module_6/README.md) for the bootstrapping formula and a detailed module overview.

## Requirements

- Python 3.x
- Required packages: pandas, numpy, matplotlib, scipy, cvxpy, plotly, yfinance, quantmod, gymnasium, stable-baselines3, keras/tensorflow, scikit-learn (and others as specified in individual modules)

## Usage

Each module contains standalone scripts. Refer to the individual README.md files in each module folder for detailed usage instructions and examples.