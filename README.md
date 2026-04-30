# Multi-Step Stock Price Forecasting with LSTM — HCLTECH

A deep learning project that uses a multi-layer LSTM network to forecast the next **5 trading days** of closing prices for **HCL Technologies (HCLTECH)** listed on the NSE (National Stock Exchange of India).

---

## Overview

This notebook builds an end-to-end time-series forecasting pipeline:

- Loads and cleans historical OHLCV data for HCLTECH (2000–present, ~5,300 records)
- Engineers sequences using a sliding window approach (5 days in → 5 days out)
- Trains a 2-layer LSTM model with dropout regularization
- Evaluates predictions using MSE, MAE, and R² metrics
- Visualizes actual vs. predicted closing prices on the test set

---

## Dataset

**File:** `HCLTECH.csv`

**Source:** NSE historical data

**Columns used:**

| Column | Description |
|---|---|
| Date | Trading date |
| Prev Close | Previous day's closing price |
| Open | Opening price |
| High | Intraday high |
| Low | Intraday low |
| Last | Last traded price |
| Close | Closing price (prediction target) |
| VWAP | Volume Weighted Average Price |
| Volume | Number of shares traded |
| Turnover | Total traded value |
| %Deliverble | Percentage of deliverable volume |

Missing values in `Trades`, `Deliverable Volume`, and `%Deliverble` are filled using forward-fill followed by back-fill.

---

## Model Architecture

| Parameter | Value |
|---|---|
| Model type | LSTM (PyTorch) |
| Input size | 11 features |
| Hidden size | 128 |
| Number of LSTM layers | 2 |
| Dropout | 0.2 |
| Output | 5-day closing price sequence |

---

## Key Hyperparameters

| Parameter | Value |
|---|---|
| Input window (`INPUT_DAYS`) | 5 days |
| Forecast horizon (`OUTPUT_DAYS`) | 5 days |
| Batch size | 64 |
| Train/test split | 80% / 20% |
| Feature scaling | MinMaxScaler (fit on train only) |

---

## Requirements

```
python >= 3.10
torch
numpy
pandas
scikit-learn
matplotlib
```

Install dependencies:

```bash
pip install torch numpy pandas scikit-learn matplotlib
```

---

## Usage

1. Place `HCLTECH.csv` in the same directory as the notebook.
2. Open and run `MultiForcast-LSTM_HCLTECH_.ipynb` top to bottom.
3. The notebook will train the model and display an **Actual vs Predicted (5-Day Ahead)** plot.

The model runs on GPU automatically if CUDA is available; otherwise it falls back to CPU.

---

## Output

- Training loss printed per epoch
- Evaluation metrics (MSE, MAE, R²) on the test set
- Line chart comparing actual vs. predicted closing prices for the test period, with error highlighted

---

## Notes

- The scaler is fit **only on training data** to prevent data leakage into the test set.
- Predictions represent the closing price **5 trading days ahead** from each input window.
- The model is not intended for live trading; it is a research/educational implementation.
