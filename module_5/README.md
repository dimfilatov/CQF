# Module 5: NLP in Finance and Reinforcement Learning for Trading

This module covers two topics: natural language processing (NLP) techniques
applied to financial text, and reinforcement learning (RL) for sequential
decision-making in trading and asset allocation, including a neural-network
price-prediction baseline.

## Key Components

- **NLP in Finance**: A single notebook walking through nine frameworks for
  turning financial text into trading-relevant signals, from classical
  bag-of-words models to transformers and large language models.
- **RL Trading Agents**: A custom Gymnasium environment trained with
  Stable-Baselines3 (PPO/A2C) to trade NIFTY 50 data, benchmarked against
  buy-and-hold, plus a minimal hand-rolled environment with a random agent for
  a two-asset (risky index / risk-free bond) allocation problem.
- **LSTM Price Forecasting**: A Keras 3 LSTM model for next-day index-level
  prediction, used as a non-RL benchmark for the sequential-decision setting.
- **TDBP** (see [`TDBP/README.md`](./TDBP/README.md)): A TensorFlow
  replication of temporal-difference backpropagation (TDBP) pricing for
  vanilla, barrier, discrete-dividend and daily-price-limit payoffs.

## Files

| File | Summary |
| --- | --- |
| `NLP.ipynb` | Nine-framework tour of NLP for finance: (1) classical text representations (TF-IDF, term-document matrices, cosine similarity), (2) lexicons, sentiment and classical classifiers (sparse logistic regression), (3) unsupervised structure (clustering, topic models), (4) distributional semantics and word embeddings (LSA), (5) sequence models (RNN/LSTM gradient propagation), (6) the transformer and attention scaling, (7) pretrained encoders (BERT, FinBERT, FinEAS), (8) large language models and next-word prediction, and (9) quant applications, evaluation and model-risk pitfalls (e.g. train/test leakage in signal search, IC decay with horizon). |
| `agent_stock_trading.py` | `StockTradingEnv`: a Gymnasium environment over OHLC price data (buy/sell-all/hold, discrete actions) trained with PPO or A2C (Stable-Baselines3) across multiple seeds, compared against a buy-and-hold benchmark on cumulative P&L and max drawdown. |
| `neural_nets.py` | `NN`: a Keras 3 LSTM model for next-day index-level prediction (S&P 500 / NIFTY, via `quantmod`), with a chronological train/validation/test split, MinMax scaling fit on the training set only, early stopping, and RMSE/MAE/R² evaluation on the test block. |
| `random_agent.py` | `Investing`: a minimal hand-rolled environment (no Gymnasium dependency) simulating a GBM risky asset and a risk-free bond, stepped by a random allocation agent as a baseline for portfolio-allocation RL. |

## Data

- `data/nifty50.csv`: NIFTY 50 OHLC data used by `agent_stock_trading.py`.
- `data/results/`: saved model checkpoints (e.g. `model.keras` from
  `neural_nets.py`).

## Requirements

Beyond the root-level requirements, this module additionally needs:
`gymnasium`, `stable-baselines3`, `keras` (3.x, TensorFlow backend),
`quantmod`, and `scikit-learn`. See [`TDBP/requirements.txt`](./TDBP/requirements.txt)
for the TDBP sub-project's dependencies.

## Usage

```
python agent_stock_trading.py --algo A2C --seeds 5 --timesteps 100000
python neural_nets.py
python random_agent.py
```

`NLP.ipynb` is run as a Jupyter notebook. For TDBP, see
[`TDBP/README.md`](./TDBP/README.md) for its own run instructions.
