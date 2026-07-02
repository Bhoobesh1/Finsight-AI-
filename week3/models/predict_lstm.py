"""
models/predict_lstm.py
------------------------
Loads a trained LSTM model for a stock and predicts the next 5 days
of closing prices, using the most recent 60 days from your database.

Usage:
    python models/predict_lstm.py INFY.NS
"""

import torch
import numpy as np
import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.lstm_model import StockLSTM
from utils.data_prep   import load_prices_from_db

SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

LOOKBACK = 60
HORIZON  = 5
HIDDEN_SIZE = 64
NUM_LAYERS  = 2


def load_trained_model(symbol: str):
    """
    Loads the saved LSTM weights and scaler for a stock.
    Raises a clear error if the model hasn't been trained yet.
    """
    model_path  = os.path.join(SAVED_MODELS_DIR, f"{symbol}_lstm.pt")
    scaler_path = os.path.join(SAVED_MODELS_DIR, f"{symbol}_scaler.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found for {symbol}. "
            f"Run 'python models/train_lstm.py' first."
        )

    model = StockLSTM(
        input_size  = 1,
        hidden_size = HIDDEN_SIZE,
        num_layers  = NUM_LAYERS,
        output_size = HORIZON,
    )
    model.load_state_dict(torch.load(model_path))
    model.eval()

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


def predict_next_days(symbol: str, verbose: bool = True) -> dict:
    """
    Predicts the next 5 days of closing prices for a stock.

    Returns a dict with:
        symbol           : the stock symbol
        last_known_price : most recent actual closing price
        last_known_date  : date of that price
        predicted_prices : list of 5 predicted future prices
    """
    model, scaler = load_trained_model(symbol)

    # Load the most recent prices from the database
    df = load_prices_from_db(symbol)

    if len(df) < LOOKBACK:
        raise ValueError(f"{symbol} needs at least {LOOKBACK} days of data to predict.")

    # Take the last 60 days
    recent_prices = df["close"].values[-LOOKBACK:].reshape(-1, 1)
    recent_scaled = scaler.transform(recent_prices).flatten()

    # Reshape for the model: (1 sample, 60 timesteps, 1 feature)
    input_tensor = torch.FloatTensor(recent_scaled).reshape(1, LOOKBACK, 1)

    # Run prediction
    with torch.no_grad():
        prediction_scaled = model(input_tensor).numpy().flatten()

    # Convert back to real price scale
    prediction_real = scaler.inverse_transform(
        prediction_scaled.reshape(-1, 1)
    ).flatten()

    last_known_price = float(df["close"].values[-1])
    last_known_date  = df["date"].values[-1]

    result = {
        "symbol"          : symbol,
        "last_known_price": round(last_known_price, 2),
        "last_known_date" : last_known_date,
        "predicted_prices": [round(float(p), 2) for p in prediction_real],
    }

    if verbose:
        print(f"\n{symbol}")
        print(f"  Last known price ({last_known_date}): {result['last_known_price']}")
        print(f"  Predicted next {HORIZON} days:")
        for i, price in enumerate(result["predicted_prices"], 1):
            change = price - last_known_price
            pct    = (change / last_known_price) * 100
            arrow  = "up" if change > 0 else "down"
            print(f"    Day {i}: {price:>10.2f}  ({arrow} {pct:+.2f}%)")

    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        symbol = sys.argv[1]
        predict_next_days(symbol)
    else:
        print("Usage: python models/predict_lstm.py SYMBOL")
        print("Example: python models/predict_lstm.py INFY.NS")
        print("\nRunning demo prediction for INFY.NS ...")
        predict_next_days("INFY.NS")
