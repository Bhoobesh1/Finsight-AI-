import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.lstm_model import StockLSTM
from utils.data_prep   import prepare_stock_data

# All stocks from your Week 2 watchlist
WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "LT.NS", "SBIN.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
    "AAPL", "GOOGL", "MSFT", "AMZN",
]

SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

# Training hyperparameters
LOOKBACK   = 60      # days of history the model sees
HORIZON    = 5        # days into the future it predicts
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.2
EPOCHS      = 50
LEARNING_RATE = 0.001
BATCH_SIZE  = 16


def train_one_stock(symbol: str, verbose: bool = True):

    if verbose:
        print(f"\n{'='*55}")
        print(f"  Training LSTM for {symbol}")
        print(f"{'='*55}")

    # Step 1: Load and prepare data
    data = prepare_stock_data(symbol, lookback=LOOKBACK, horizon=HORIZON)

    X_train = torch.FloatTensor(data["X_train"])
    y_train = torch.FloatTensor(data["y_train"])
    X_test  = torch.FloatTensor(data["X_test"])
    y_test  = torch.FloatTensor(data["y_test"])

    if verbose:
        print(f"  Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # Step 2: Build model
    model = StockLSTM(
        input_size  = 1,
        hidden_size = HIDDEN_SIZE,
        num_layers  = NUM_LAYERS,
        output_size = HORIZON,
        dropout     = DROPOUT,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Step 3: Training loop
    model.train()
    train_losses = []

    n_batches = max(1, len(X_train) // BATCH_SIZE)

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        # Simple mini-batch training (no DataLoader needed for this size)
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
        train_losses.append(avg_loss)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3}/{EPOCHS} | Train loss: {avg_loss:.6f}")

    # Step 4: Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_predictions = model(X_test)
        test_loss = criterion(test_predictions, y_test).item()

    if verbose:
        print(f"  Final train loss: {train_losses[-1]:.6f}")
        print(f"  Final test loss : {test_loss:.6f}")

    # Step 5: Save model weights and scaler
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    model_path  = os.path.join(SAVED_MODELS_DIR, f"{symbol}_lstm.pt")
    scaler_path = os.path.join(SAVED_MODELS_DIR, f"{symbol}_scaler.pkl")

    torch.save(model.state_dict(), model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump(data["scaler"], f)

    if verbose:
        print(f"  Saved model  -> {model_path}")
        print(f"  Saved scaler -> {scaler_path}")

    return {
        "symbol": symbol,
        "final_train_loss": train_losses[-1],
        "final_test_loss": test_loss,
    }


def train_all_stocks():
    print(f"\n{'#'*55}")
    print(f"  FinSight AI — Week 3: Training {len(WATCHLIST)} LSTM models")
    print(f"{'#'*55}")

    results = []

    for symbol in WATCHLIST:
        try:
            result = train_one_stock(symbol, verbose=True)
            results.append(result)
        except ValueError as e:
            print(f"\n  SKIPPED {symbol}: {e}")
        except Exception as e:
            print(f"\n  ERROR training {symbol}: {e}")

    # Summary table
    print(f"\n{'='*55}")
    print(f"  Training summary")
    print(f"{'='*55}")
    print(f"  {'Symbol':<15} {'Train Loss':<14} {'Test Loss':<14}")
    print(f"  {'-'*15} {'-'*14} {'-'*14}")
    for r in results:
        print(f"  {r['symbol']:<15} {r['final_train_loss']:<14.6f} {r['final_test_loss']:<14.6f}")

    print(f"\n  Trained {len(results)}/{len(WATCHLIST)} models successfully.")
    print(f"  Models saved in: {SAVED_MODELS_DIR}")


if __name__ == "__main__":
    train_all_stocks()
