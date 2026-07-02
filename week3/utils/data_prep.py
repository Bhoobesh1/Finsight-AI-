"""
utils/data_prep.py
-------------------
Reads stock prices from the SQLite database and converts them into
sliding-window sequences ready to feed into the LSTM.

Example: with lookback=60 and horizon=5, a stock with 250 days of data
produces about 185 training samples, each one:
    X = 60 consecutive days of closing prices
    y = the next 5 days of closing prices
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import SessionLocal, StockPrice


def load_prices_from_db(symbol: str) -> pd.DataFrame:
    """
    Loads all closing prices for a symbol, sorted by date ascending.
    Returns a DataFrame with columns: date, close
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(StockPrice.date, StockPrice.close)
            .filter(StockPrice.symbol == symbol)
            .order_by(StockPrice.date.asc())
            .all()
        )
    finally:
        session.close()

    if not rows:
        raise ValueError(f"No price data found for {symbol}. Check your database.")

    df = pd.DataFrame(rows, columns=["date", "close"])
    return df


def create_sequences(prices: np.ndarray, lookback: int = 60, horizon: int = 5):
    """
    Turns a 1D array of prices into sliding-window (X, y) pairs.

    prices   : normalised price array, shape (n_days,)
    lookback : how many past days the model sees (60)
    horizon  : how many future days the model predicts (5)

    Returns:
        X: shape (n_samples, lookback, 1)
        y: shape (n_samples, horizon)
    """
    X, y = [], []

    # Slide a window across the price series
    for i in range(len(prices) - lookback - horizon + 1):
        X.append(prices[i : i + lookback])
        y.append(prices[i + lookback : i + lookback + horizon])

    X = np.array(X).reshape(-1, lookback, 1)   # add feature dimension
    y = np.array(y)

    return X, y


def prepare_stock_data(symbol: str, lookback: int = 60, horizon: int = 5,
                        train_split: float = 0.8):
    """
    Full pipeline for one stock:
      1. Load prices from DB
      2. Scale to [0, 1] range
      3. Create sliding-window sequences
      4. Split into train/test sets

    Returns a dict with everything needed for training and evaluation,
    including the scaler (needed later to un-normalise predictions).
    """
    df = load_prices_from_db(symbol)

    if len(df) < lookback + horizon + 10:
        raise ValueError(
            f"{symbol} has only {len(df)} days of data. "
            f"Need at least {lookback + horizon + 10} for meaningful training."
        )

    # Scale prices to [0, 1] — LSTMs train much better on normalised data
    scaler = MinMaxScaler(feature_range=(0, 1))
    prices_raw    = df["close"].values.reshape(-1, 1)
    prices_scaled = scaler.fit_transform(prices_raw).flatten()

    # Build sliding window sequences
    X, y = create_sequences(prices_scaled, lookback=lookback, horizon=horizon)

    # Train / test split — keep chronological order (no shuffling!)
    # Shuffling would let the model "see the future" which is cheating.
    split_idx = int(len(X) * train_split)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    return {
        "symbol"  : symbol,
        "X_train" : X_train,
        "y_train" : y_train,
        "X_test"  : X_test,
        "y_test"  : y_test,
        "scaler"  : scaler,
        "dates"   : df["date"].values,
        "raw_prices": prices_raw.flatten(),
    }


if __name__ == "__main__":
    # Quick test using one stock from your database
    data = prepare_stock_data("INFY.NS")
    print(f"Symbol         : {data['symbol']}")
    print(f"Total days     : {len(data['raw_prices'])}")
    print(f"Train samples  : {data['X_train'].shape}")
    print(f"Test samples   : {data['X_test'].shape}")
    print(f"y_train shape  : {data['y_train'].shape}")
    print("Data prep test passed.")
