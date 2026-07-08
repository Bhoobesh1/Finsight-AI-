"""
tools/ml_tools.py
------------------
PART 1 — ML Model Tools

These functions wrap your Week 3 trained models so agents can
call them as tools during a conversation.

The Analysis Agent calls these to get:
  - LSTM price forecast for the next 5 days
  - XGBoost risk score with SHAP explanation

IMPORTANT: Copy your week3/saved_models/ folder into week5/saved_models/
before running. The agents need those trained .pt and .pkl files.
"""

import torch
import pickle
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import SessionLocal, StockPrice

SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

LOOKBACK     = 60
HORIZON      = 5
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2


# ── Inline LSTM definition (avoids importing from week3) ──────────────────────
import torch.nn as nn

class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2,
                 output_size=5, dropout=0.2):
        super(StockLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm    = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                               num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        lstm_out, _ = self.lstm(x, (h0, c0))
        last_step   = lstm_out[:, -1, :]
        last_step   = self.dropout(last_step)
        return self.fc(last_step)


def get_price_forecast(symbol: str) -> dict:
    """
    Loads the trained LSTM for a symbol and returns a 5-day price forecast.
    Returns the predicted prices plus trend direction summary.
    """
    model_path  = os.path.join(SAVED_MODELS_DIR, f"{symbol}_lstm.pt")
    scaler_path = os.path.join(SAVED_MODELS_DIR, f"{symbol}_scaler.pkl")

    if not os.path.exists(model_path):
        return {
            "error": f"No trained LSTM found for {symbol}. "
                     f"Make sure you copied saved_models/ from week3."
        }

    # Load model and scaler
    model = StockLSTM(input_size=1, hidden_size=HIDDEN_SIZE,
                      num_layers=NUM_LAYERS, output_size=HORIZON)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    # Load last 60 days from DB
    session = SessionLocal()
    try:
        rows = (
            session.query(StockPrice.date, StockPrice.close)
            .filter(StockPrice.symbol == symbol)
            .order_by(StockPrice.date.desc())
            .limit(LOOKBACK)
            .all()
        )
    finally:
        session.close()

    if len(rows) < LOOKBACK:
        return {"error": f"{symbol} needs {LOOKBACK} days of data, only {len(rows)} found."}

    prices = np.array([r.close for r in reversed(rows)]).reshape(-1, 1)
    last_date  = rows[0].date
    last_price = float(rows[0].close)

    # Normalise, predict, denormalise
    prices_scaled = scaler.transform(prices).flatten()
    input_tensor  = torch.FloatTensor(prices_scaled).reshape(1, LOOKBACK, 1)

    with torch.no_grad():
        pred_scaled = model(input_tensor).numpy().flatten()

    predicted = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    predicted = [round(float(p), 2) for p in predicted]

    # Trend summary
    avg_pred   = sum(predicted) / len(predicted)
    trend      = "UPWARD" if avg_pred > last_price else "DOWNWARD"
    pct_change = round((predicted[-1] - last_price) / last_price * 100, 2)

    return {
        "symbol"          : symbol,
        "last_known_price": last_price,
        "last_known_date" : last_date,
        "predicted_day1"  : predicted[0],
        "predicted_day2"  : predicted[1],
        "predicted_day3"  : predicted[2],
        "predicted_day4"  : predicted[3],
        "predicted_day5"  : predicted[4],
        "trend"           : trend,
        "expected_change_pct": pct_change,
    }


def get_risk_score(symbol: str) -> dict:
    """
    Loads the trained XGBoost risk model and returns a risk score
    with SHAP feature contributions for the given stock.
    """
    import pandas as pd

    model_path   = os.path.join(SAVED_MODELS_DIR, "risk_scorer.json")
    columns_path = os.path.join(SAVED_MODELS_DIR, "risk_scorer_columns.pkl")

    if not os.path.exists(model_path):
        return {
            "error": "No trained risk model found. "
                     "Make sure you copied saved_models/ from week3."
        }

    import xgboost as xgb
    import shap

    model = xgb.XGBRegressor()
    model.load_model(model_path)

    with open(columns_path, "rb") as f:
        feature_columns = pickle.load(f)

    # Load prices and engineer features
    session = SessionLocal()
    try:
        rows = (
            session.query(StockPrice.close)
            .filter(StockPrice.symbol == symbol)
            .order_by(StockPrice.date.asc())
            .all()
        )
    finally:
        session.close()

    if len(rows) < 30:
        return {"error": f"Not enough price data for {symbol}"}

    prices  = np.array([r.close for r in rows])
    returns = pd.Series(prices).pct_change().dropna()

    cummax   = pd.Series(prices).cummax()
    drawdown = ((pd.Series(prices) - cummax) / cummax).min()

    recent_vol   = returns.tail(20).std()
    momentum_20d = (prices[-1] - prices[-20]) / prices[-20] if len(prices) >= 20 else 0

    features = pd.DataFrame([{
        "daily_return_std" : returns.std(),
        "max_drawdown"     : abs(drawdown),
        "avg_daily_return" : returns.mean(),
        "price_range_pct"  : (prices.max() - prices.min()) / prices.min(),
        "recent_volatility": recent_vol,
        "momentum_20d"     : momentum_20d,
    }])[feature_columns]

    risk_score = float(model.predict(features)[0])
    risk_score = round(min(max(risk_score, 0), 100), 1)

    # SHAP values
    explainer   = shap.Explainer(model)
    shap_values = explainer(features)

    contributions = {
        col: round(float(val), 3)
        for col, val in zip(feature_columns, shap_values.values[0])
    }
    top_factor = max(contributions, key=lambda k: abs(contributions[k]))

    if risk_score < 30:
        risk_level = "LOW"
    elif risk_score < 60:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "symbol"          : symbol,
        "risk_score"      : risk_score,
        "risk_level"      : risk_level,
        "top_risk_factor" : top_factor,
        "shap_contributions": contributions,
    }


if __name__ == "__main__":
    print("=== Testing ML Tools ===\n")
    print("Price forecast (INFY.NS):")
    r = get_price_forecast("INFY.NS")
    if "error" not in r:
        print(f"  Last price: {r['last_known_price']} on {r['last_known_date']}")
        print(f"  Trend: {r['trend']}  Expected change: {r['expected_change_pct']}%")
        for i in range(1, 6):
            print(f"  Day {i}: {r[f'predicted_day{i}']}")
    else:
        print(f"  {r['error']}")

    print("\nRisk score (INFY.NS):")
    r = get_risk_score("INFY.NS")
    if "error" not in r:
        print(f"  Score: {r['risk_score']}/100  Level: {r['risk_level']}")
        print(f"  Top risk factor: {r['top_risk_factor']}")
    else:
        print(f"  {r['error']}")
