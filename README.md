# Solana Memecoin LSTM Forecasting Layer

A machine learning pipeline that forecasts short-horizon price dynamics for Solana
memecoins by fusing OHLCV data with on-chain wallet behaviour signals.

The model predicts four targets 4 candles (20 minutes) ahead from a 100-minute
input window of price, volume, and on-chain features.

---

## Tokens Covered

| Token    | Mint Address |
|----------|-------------|
| BONK     | `DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263` |
| FARTCOIN | `9BB6NFEcjBCtnNLFko2FqVQBq8HHM13kCyYcdQbgpump` |
| PENGU    | `2zMMhcVQEXDtdE6vsFS7S7D5oUodfJHE8vd1gnBouauv` |
| POPCAT   | `7GCihgDB8fe6KNjn2MYtkzZcRjQy3t9GHdC8uHYmW2hr` |

---

## Project Structure

```
solana-memecoin-forecasting/
├── data/
│   ├── ohlcv/              ← Birdeye 5-min OHLCV CSVs (one per token)
│   ├── onchain/            ← Dune Analytics on-chain feature exports
│   ├── merged/             ← OHLCV + on-chain joined on timestamp
│   └── featured/           ← Final engineered feature set with targets
├── notebooks/
│   ├── 01-OHLCV30d.ipynb   ← Data collection
│   ├── 04-EDA.ipynb        ← Exploratory data analysis
│   ├── 05-model-features.ipynb  ← Feature engineering
│   └── 06-training.ipynb   ← Model training and evaluation
├── models/
│   ├── lstm_weights.pt     ← Trained model weights
│   ├── scaler.pkl          ← Feature StandardScaler
│   └── target_scaler.pkl   ← Target StandardScaler
├── validation_report.md    ← Full results and honest assessment
└── README.md
```

---

## Data Sources

**OHLCV — Birdeye API**
- 5-minute candles for each token
- Columns: `symbol, timestamp, open, high, low, close, volume`

**On-chain features — Dune Analytics (`dex_solana.trades`)**
- Aggregated to 5-minute buckets
- Features per bucket: unique buyers, unique sellers, buy/sell volume,
  buy/sell ratio, total trades, large trade count (> $5,000 USD)

Both datasets are joined on UTC timestamp. Tokens with more than 30% missing
candles (BOME, MEW) were excluded during EDA.

---

## Features (54 total)

**Price and volume**
- Log returns (winsorized at 1st/99th percentile)
- Lag features: close[t-1..t-3], volume[t-1..t-3]
- Rolling mean, std, min, max over 5, 20, 50-period windows on close
- Rolling mean, std over 5, 20-period windows on volume

**Technical indicators**
- RSI (14-period)
- ATR (14-period)
- MACD, MACD signal, MACD histogram
- Bollinger Band position

**On-chain derived**
- Buy pressure ratio and rolling averages (5, 20-period)
- Buyer and seller momentum (5-period rolling unique wallet counts)
- Net wallet momentum (buyers − sellers)
- Large trade rolling mean (whale/bot signal)
- New wallet proxy (unique buyers / total trades)

**Token identity**
- One-hot encoding across 4 tokens

---

## Targets

All targets are percentage-based relative to `close[t]`, predicted 4 candles
(20 minutes) ahead:

| Target | Definition |
|--------|-----------|
| `highest_high_dist` | (max high[t+1..t+4] − close[t]) / close[t] |
| `lowest_low_dist` | (close[t] − min low[t+1..t+4]) / close[t] |
| `directional_move` | (close[t+4] − close[t]) / close[t] |
| `realized_range` | (max high − min low)[t+1..t+4] / close[t] |

---

## Model

A single-layer LSTM trained jointly across all 4 tokens.

```
Input:   (batch, seq_len=20, features=54)
LSTM:    hidden_size=32, num_layers=1
Dropout: 0.4
Head:    Linear(32 → 4)
```

**Training details**
- Loss: MSE across all 4 targets equally weighted
- Optimizer: Adam, lr=3e-4, weight_decay=1e-3
- Scheduler: ReduceLROnPlateau, patience=5, factor=0.5
- Early stopping: patience=20 epochs
- Gradient clipping: max_norm=1.0
- Train/val/holdout split: 70% / 15% / 15% by time

---

## Validation Results

| Metric | Value |
|--------|-------|
| Directional accuracy (holdout) | 50.1% |
| MAE — highest_high_dist | 0.003567 |
| MAE — lowest_low_dist | 0.003585 |
| MAE — directional_move | 0.005394 |
| MAE — realized_range | 0.003828 |

Directional accuracy of 50.1% is consistent with efficient market behaviour
at 5-minute resolution. See `validation_report.md` for full analysis, known
limitations, and future work.

---

## Usage

### Requirements

```bash
pip install torch pandas numpy scikit-learn
```

### Run the predict interface

```python
import pandas as pd
from notebooks.predict import predict, TOKENS, FEATURE_COLS, SEQ_LEN

# load a featured CSV for any supported token
df = pd.read_csv("data/featured/BONK_featured.csv",
                 parse_dates=["timestamp"], index_col="timestamp").sort_index()

# add token one-hots
for t in TOKENS:
    df[f"token_{t}"] = 1 if t == "BONK" else 0

# take the last SEQ_LEN candles as input window
window = df[FEATURE_COLS].iloc[-SEQ_LEN:]

forecast = predict(window)
print(forecast)
# {
#   "highest_high_dist": 0.0027,
#   "lowest_low_dist":   0.0031,
#   "directional_move": -0.0001,
#   "realized_range":    0.0057
# }
```

### Input requirements

- A DataFrame of exactly 20 rows (100 minutes of 5-min candles)
- All 54 feature columns present (see `FEATURE_COLS` in the predict notebook)
- Rows in chronological order, oldest first
- Features must be pre-computed — the predict function does not engineer features

---

## Limitations

- Training window is ~30 days; behaviour in different market regimes is unknown
- On-chain features cover a shorter window than OHLCV due to API credit constraints
- No true new wallet ratio (approximated via unique_buyers / total_trades)
- Directional signal at 5-minute resolution is noise-dominated

---

## Author

**Ismail Abdulraheem**
GitHub: [@Ismailabdulraheem](https://github.com/Ismailabdulraheem)
Twitter/X: [@spectercule](https://twitter.com/spectercule)