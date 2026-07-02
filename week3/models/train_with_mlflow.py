"""
models/train_with_mlflow.py
------------------------------
Same LSTM training as train_lstm.py, but logs every run to MLflow
so you can track experiments, compare hyperparameters, and show
interviewers a proper experiment history.

Run this INSTEAD of train_lstm.py if you want MLflow tracking:
    python models/train_with_mlflow.py

Then view your experiments at:
    mlflow ui
(opens at http://localhost:5000)
"""

import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.lstm_model import StockLSTM
from utils.data_prep   import prepare_stock_data
from models.evaluate    import calculate_metrics

WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "LT.NS", "SBIN.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
    "AAPL", "GOOGL", "MSFT", "AMZN",
]

SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

# Hyperparameters — same as train_lstm.py, but now tracked in MLflow
LOOKBACK      = 60
HORIZON       = 5
HIDDEN_SIZE   = 64
NUM_LAYERS    = 2
DROPOUT       = 0.2
EPOCHS        = 50
LEARNING_RATE = 0.001
BATCH_SIZE    = 16

# MLflow will create a local "mlruns" folder — no server or signup needed
mlflow.set_experiment("FinSight_LSTM_Price_Prediction")


def train_one_stock_tracked(symbol: str):
    """
    Trains one stock's LSTM model with full MLflow tracking:
    logs hyperparameters, per-epoch loss, final metrics, and the
    saved model file as an artifact.
    """
    with mlflow.start_run(run_name=f"LSTM_{symbol}"):

        # Log hyperparameters
        mlflow.log_params({
            "symbol": symbol,
            "lookback": LOOKBACK,
            "horizon": HORIZON,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
        })

        # Prepare data
        data = prepare_stock_data(symbol, lookback=LOOKBACK, horizon=HORIZON)
        X_train = torch.FloatTensor(data["X_train"])
        y_train = torch.FloatTensor(data["y_train"])
        X_test  = torch.FloatTensor(data["X_test"])
        y_test  = data["y_test"]

        mlflow.log_params({
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        })

        # Build and train model
        model = StockLSTM(
            input_size=1, hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS, output_size=HORIZON, dropout=DROPOUT,
        )
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        model.train()
        n_batches = max(1, len(X_train) // BATCH_SIZE)

        for epoch in range(EPOCHS):
            epoch_loss = 0.0
            permutation = torch.randperm(len(X_train))

            for i in range(0, len(X_train), BATCH_SIZE):
                indices = permutation[i : i + BATCH_SIZE]
                batch_X = X_train[indices]
                batch_y = y_train[indices]

                optimizer.zero_grad()
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / n_batches

            # Log loss for every epoch — this builds the training curve in MLflow
            mlflow.log_metric("train_loss", avg_loss, step=epoch)

        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(X_test).numpy()

        y_true_real = data["scaler"].inverse_transform(y_test)
        y_pred_real = data["scaler"].inverse_transform(y_pred_scaled)

        metrics = calculate_metrics(y_true_real, y_pred_real)

        # Log final evaluation metrics
        mlflow.log_metrics({
            "final_rmse": metrics["rmse"],
            "final_mae": metrics["mae"],
            "final_mape_pct": metrics["mape_pct"],
            "directional_accuracy_pct": metrics["directional_accuracy_pct"],
        })

        # Save model file as MLflow artifact + locally for predict_lstm.py
        os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
        model_path = os.path.join(SAVED_MODELS_DIR, f"{symbol}_lstm.pt")
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(model_path)

        import pickle
        scaler_path = os.path.join(SAVED_MODELS_DIR, f"{symbol}_scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(data["scaler"], f)
        mlflow.log_artifact(scaler_path)

        print(f"{symbol}: RMSE={metrics['rmse']}, "
              f"Directional Accuracy={metrics['directional_accuracy_pct']}%")

        return metrics


def train_all_with_mlflow():
    """
    Trains all stocks with MLflow tracking enabled.
    """
    print(f"\n{'#'*55}")
    print(f"  Training all stocks with MLflow tracking")
    print(f"{'#'*55}\n")

    results = []
    for symbol in WATCHLIST:
        try:
            metrics = train_one_stock_tracked(symbol)
            results.append(metrics)
        except Exception as e:
            print(f"  ERROR training {symbol}: {e}")

    print(f"\n{'='*55}")
    print(f"  Done. Trained {len(results)}/{len(WATCHLIST)} models.")
    print(f"  View results: run 'mlflow ui' then open http://localhost:5000")
    print(f"{'='*55}")


if __name__ == "__main__":
    train_all_with_mlflow()
