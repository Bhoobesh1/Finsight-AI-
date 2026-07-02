"""
models/evaluate.py
---------------------
Evaluates how good your trained LSTM models actually are, using
proper ML metrics rather than just eyeballing the loss number.

Metrics computed:
    RMSE                  : Root Mean Squared Error (in actual price units)
    MAE                    : Mean Absolute Error (in actual price units)
    MAPE                    : Mean Absolute Percentage Error
    Directional Accuracy    : % of times the model got the up/down direction right

Directional accuracy matters most for a finance demo — even if the
exact price is off, getting the direction right (up vs down) is
what investors actually care about.
"""

import torch
import numpy as np
import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.lstm_model import StockLSTM
from utils.data_prep   import prepare_stock_data

SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

LOOKBACK = 60
HORIZON  = 5
HIDDEN_SIZE = 64
NUM_LAYERS  = 2

WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "LT.NS", "SBIN.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
    "AAPL", "GOOGL", "MSFT", "AMZN",
]


def calculate_metrics(y_true_real: np.ndarray, y_pred_real: np.ndarray) -> dict:
    """
    Computes RMSE, MAE, MAPE, and directional accuracy between
    true and predicted prices (both already in real price scale,
    not normalised).

    Shapes: (n_samples, horizon)
    """
    rmse = np.sqrt(np.mean((y_true_real - y_pred_real) ** 2))
    mae  = np.mean(np.abs(y_true_real - y_pred_real))
    mape = np.mean(np.abs((y_true_real - y_pred_real) / y_true_real)) * 100

    # Directional accuracy: did the model predict the right up/down direction
    # for each step, compared to the previous actual value in the sequence?
    true_direction = np.diff(y_true_real, axis=1) > 0
    pred_direction = np.diff(y_pred_real, axis=1) > 0
    directional_accuracy = np.mean(true_direction == pred_direction) * 100

    return {
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "mape_pct": round(float(mape), 2),
        "directional_accuracy_pct": round(float(directional_accuracy), 2),
    }


def evaluate_one_stock(symbol: str, verbose: bool = True) -> dict:
    """
    Loads a trained model, runs it on the test set, and computes metrics.
    """
    model_path  = os.path.join(SAVED_MODELS_DIR, f"{symbol}_lstm.pt")
    scaler_path = os.path.join(SAVED_MODELS_DIR, f"{symbol}_scaler.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model for {symbol}. Run train_lstm.py first.")

    # Load model
    model = StockLSTM(
        input_size=1, hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS, output_size=HORIZON,
    )
    model.load_state_dict(torch.load(model_path))
    model.eval()

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    # Load test data (same split logic as training)
    data = prepare_stock_data(symbol, lookback=LOOKBACK, horizon=HORIZON)
    X_test = torch.FloatTensor(data["X_test"])
    y_test = data["y_test"]   # numpy, still scaled 0-1

    if len(X_test) == 0:
        raise ValueError(f"{symbol} has no test samples — too little data.")

    # Run predictions
    with torch.no_grad():
        y_pred_scaled = model(X_test).numpy()

    # Convert both true and predicted values back to real price scale
    y_true_real = scaler.inverse_transform(y_test)
    y_pred_real = scaler.inverse_transform(y_pred_scaled)

    metrics = calculate_metrics(y_true_real, y_pred_real)
    metrics["symbol"] = symbol
    metrics["test_samples"] = len(X_test)

    if verbose:
        print(f"\n{symbol}")
        print(f"  Test samples           : {metrics['test_samples']}")
        print(f"  RMSE                    : {metrics['rmse']}")
        print(f"  MAE                     : {metrics['mae']}")
        print(f"  MAPE                    : {metrics['mape_pct']}%")
        print(f"  Directional accuracy    : {metrics['directional_accuracy_pct']}%")

    return metrics


def evaluate_all_stocks():
    """
    Evaluates every trained model and prints a summary table.
    """
    print(f"\n{'#'*55}")
    print(f"  FinSight AI — Model Evaluation Report")
    print(f"{'#'*55}")

    all_metrics = []

    for symbol in WATCHLIST:
        try:
            metrics = evaluate_one_stock(symbol, verbose=True)
            all_metrics.append(metrics)
        except (FileNotFoundError, ValueError) as e:
            print(f"\n  SKIPPED {symbol}: {e}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"  Summary — all models")
    print(f"{'='*70}")
    print(f"  {'Symbol':<15} {'RMSE':<10} {'MAE':<10} {'MAPE%':<10} {'Dir.Acc%':<10}")
    print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for m in all_metrics:
        print(f"  {m['symbol']:<15} {m['rmse']:<10} {m['mae']:<10} "
              f"{m['mape_pct']:<10} {m['directional_accuracy_pct']:<10}")

    if all_metrics:
        avg_mape = np.mean([m["mape_pct"] for m in all_metrics])
        avg_dir  = np.mean([m["directional_accuracy_pct"] for m in all_metrics])
        print(f"\n  Average MAPE across all stocks      : {avg_mape:.2f}%")
        print(f"  Average directional accuracy        : {avg_dir:.2f}%")

    return all_metrics


if __name__ == "__main__":
    evaluate_all_stocks()
