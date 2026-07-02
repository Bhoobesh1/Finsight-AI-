"""
models/risk_scorer.py
------------------------
Builds an XGBoost model that scores each stock's investment risk
on a 0-100 scale, using engineered features from price history.

Also generates SHAP explainability values so you can show WHY
a stock got a particular risk score — this is the part interviewers
love because it shows you understand explainable AI, not just black-box ML.

Risk score interpretation:
    0-30   : Low risk    (stable, low volatility)
    30-70  : Medium risk (normal market movement)
    70-100 : High risk   (high volatility, sharp recent moves)

Note: This is a feature-engineered heuristic risk score, not a
prediction of future returns. It's a common, explainable way to
quantify volatility-based risk for a portfolio dashboard.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_prep import load_prices_from_db

SAVED_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models"
)

WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "LT.NS", "SBIN.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
    "AAPL", "GOOGL", "MSFT", "AMZN",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates risk-relevant features from raw closing prices.

    Features:
        daily_return_std   : volatility (std dev of daily % returns)
        max_drawdown        : largest peak-to-trough decline
        avg_daily_return     : average daily % change
        price_range_pct      : (max-min)/min over the period
        recent_volatility    : volatility in just the last 20 days
        momentum_20d          : % change over the last 20 days
    """
    prices  = df["close"].values
    returns = pd.Series(prices).pct_change().dropna()

    # Volatility: how much daily returns swing around the average
    daily_return_std = returns.std()

    # Max drawdown: worst decline from a peak
    cumulative_max = pd.Series(prices).cummax()
    drawdown       = (pd.Series(prices) - cumulative_max) / cumulative_max
    max_drawdown   = drawdown.min()

    avg_daily_return = returns.mean()
    price_range_pct  = (prices.max() - prices.min()) / prices.min()

    # Recent volatility (last 20 days) — more relevant to current risk
    recent_returns     = returns.tail(20)
    recent_volatility  = recent_returns.std() if len(recent_returns) > 1 else daily_return_std

    # Momentum: % change over last 20 days
    if len(prices) >= 20:
        momentum_20d = (prices[-1] - prices[-20]) / prices[-20]
    else:
        momentum_20d = 0.0

    return pd.DataFrame([{
        "daily_return_std" : daily_return_std,
        "max_drawdown"     : abs(max_drawdown),
        "avg_daily_return" : avg_daily_return,
        "price_range_pct"  : price_range_pct,
        "recent_volatility": recent_volatility,
        "momentum_20d"     : momentum_20d,
    }])


def compute_heuristic_risk_label(features: pd.DataFrame) -> float:
    """
    Computes a 0-100 risk score using a weighted formula on the
    engineered features. This becomes the TARGET that XGBoost learns
    to predict from the features — so later, new stocks can get a
    risk score without recomputing this formula by hand.
    """
    row = features.iloc[0]

    # Weighted combination — higher volatility/drawdown = higher risk
    score = (
        row["daily_return_std"]  * 1500 +   # volatility matters most
        row["max_drawdown"]      * 100  +   # big past declines = risk
        row["recent_volatility"] * 1200 +   # recent risk weighted high
        abs(row["momentum_20d"]) * 50       # sharp moves (up or down) = risk
    )

    # Clip to 0-100 range
    return float(np.clip(score, 0, 100))


def build_training_dataset():
    """
    Builds a feature matrix (X) and risk score target (y) across
    all stocks in the watchlist — this is what XGBoost trains on.
    """
    feature_rows = []
    risk_scores  = []
    symbols      = []

    for symbol in WATCHLIST:
        try:
            df = load_prices_from_db(symbol)
            if len(df) < 30:
                print(f"  Skipping {symbol}: not enough data ({len(df)} days)")
                continue

            features  = engineer_features(df)
            risk_score = compute_heuristic_risk_label(features)

            feature_rows.append(features)
            risk_scores.append(risk_score)
            symbols.append(symbol)

        except Exception as e:
            print(f"  Error processing {symbol}: {e}")

    X = pd.concat(feature_rows, ignore_index=True)
    y = np.array(risk_scores)

    return X, y, symbols


def train_risk_model():
    """
    Trains the XGBoost risk regressor on all stocks and saves it.
    """
    print(f"\n{'='*55}")
    print(f"  Training XGBoost Risk Scorer")
    print(f"{'='*55}")

    X, y, symbols = build_training_dataset()

    print(f"\n  Training on {len(X)} stocks")
    print(f"  Features: {list(X.columns)}")

    model = xgb.XGBRegressor(
        n_estimators = 100,
        max_depth    = 3,
        learning_rate= 0.1,
        random_state = 42,
    )
    model.fit(X, y)

    # Save model and feature columns
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    model_path = os.path.join(SAVED_MODELS_DIR, "risk_scorer.json")
    model.save_model(model_path)

    columns_path = os.path.join(SAVED_MODELS_DIR, "risk_scorer_columns.pkl")
    with open(columns_path, "wb") as f:
        pickle.dump(list(X.columns), f)

    print(f"\n  Model saved -> {model_path}")

    # Show predictions vs heuristic targets for sanity check
    predictions = model.predict(X)
    print(f"\n  {'Symbol':<15} {'Heuristic':<12} {'XGBoost Pred':<14}")
    print(f"  {'-'*15} {'-'*12} {'-'*14}")
    for sym, actual, pred in zip(symbols, y, predictions):
        print(f"  {sym:<15} {actual:<12.2f} {pred:<14.2f}")

    return model, X, y, symbols


def explain_risk_score(symbol: str, model=None, feature_columns=None):
    """
    Loads the trained risk model and generates a SHAP explanation
    for one stock — shows exactly which features pushed the risk
    score up or down, and by how much.
    """
    if model is None:
        model_path = os.path.join(SAVED_MODELS_DIR, "risk_scorer.json")
        model = xgb.XGBRegressor()
        model.load_model(model_path)

    if feature_columns is None:
        columns_path = os.path.join(SAVED_MODELS_DIR, "risk_scorer_columns.pkl")
        with open(columns_path, "rb") as f:
            feature_columns = pickle.load(f)

    df = load_prices_from_db(symbol)
    features = engineer_features(df)
    features = features[feature_columns]  # ensure correct column order

    risk_score = float(model.predict(features)[0])

    # SHAP explanation — how much each feature contributed
    explainer   = shap.Explainer(model)
    shap_values = explainer(features)

    contributions = {
        col: round(float(val), 3)
        for col, val in zip(feature_columns, shap_values.values[0])
    }

    # Sort by absolute impact, biggest first
    sorted_contributions = dict(
        sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    )

    print(f"\n{symbol} — Risk Score: {risk_score:.1f}/100")
    print(f"  Feature contributions (SHAP values):")
    for feature, impact in sorted_contributions.items():
        direction = "increases risk" if impact > 0 else "decreases risk"
        print(f"    {feature:<20}: {impact:+.3f}  ({direction})")

    return {
        "symbol": symbol,
        "risk_score": round(risk_score, 1),
        "shap_contributions": sorted_contributions,
    }


if __name__ == "__main__":
    model, X, y, symbols = train_risk_model()

    print(f"\n{'='*55}")
    print(f"  SHAP Explanation Example")
    print(f"{'='*55}")
    explain_risk_score(symbols[0], model=model, feature_columns=list(X.columns))
