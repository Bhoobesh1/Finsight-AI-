"""
models/anomaly_detector.py
----------------------------
PART 2 — Isolation Forest Anomaly Detector

Reads stock price history from finsight.db, engineers features
from daily returns, and uses scikit-learn's Isolation Forest to
identify trading days where the price moved unusually.

How Isolation Forest works:
  It learns what "normal" price movement looks like for each stock
  by building decision trees that try to isolate data points.
  Points that are easy to isolate (take fewer splits) are anomalies.
  It outputs a score — the more negative, the more anomalous.

Detected anomalies are saved to the anomaly_alerts table with:
  - The date and closing price
  - The actual daily % return
  - A z-score (how many std deviations from mean)
  - The raw Isolation Forest score
"""

import numpy as np
import pandas as pd
from sklearn.ensemble      import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy.exc        import IntegrityError
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import SessionLocal, StockPrice, AnomalyAlert, init_db

WATCHLIST = [
    "RELIANCE.NS", "TCS.NS",    "INFY.NS",      "WIPRO.NS",
    "HDFCBANK.NS", "ICICIBANK.NS","LT.NS",       "SBIN.NS",
    "BAJFINANCE.NS","HINDUNILVR.NS","AAPL",      "GOOGL",
    "MSFT",        "AMZN",
]

# Isolation Forest config
CONTAMINATION = 0.05   # assume ~5% of trading days are anomalous
RANDOM_STATE  = 42


def load_price_df(symbol: str) -> pd.DataFrame:
    """
    Loads sorted price history for a symbol from the database.
    Returns a DataFrame with date and OHLCV columns.
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(
                StockPrice.date,
                StockPrice.open_price,
                StockPrice.high_price,
                StockPrice.low_price,
                StockPrice.close,
                StockPrice.volume,
            )
            .filter(StockPrice.symbol == symbol)
            .order_by(StockPrice.date.asc())
            .all()
        )
    finally:
        session.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=["date","open","high","low","close","volume"])
    return df


def engineer_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers features that capture unusual price movement patterns.

    Features per trading day:
      daily_return   : % change in close price from previous day
      high_low_range : (high - low) / low — intraday volatility
      volume_change  : % change in volume from previous day
      return_zscore  : how many std deviations from the mean daily return
    """
    df = df.copy()
    df["daily_return"]   = df["close"].pct_change() * 100
    df["high_low_range"] = (df["high"] - df["low"]) / df["low"] * 100
    df["volume_change"]  = df["volume"].pct_change() * 100

    mean_return = df["daily_return"].mean()
    std_return  = df["daily_return"].std()
    df["return_zscore"] = (df["daily_return"] - mean_return) / (std_return + 1e-9)

    df = df.replace([float("inf"), float("-inf")], float("nan"))
    df = df.dropna()
    return df


def detect_anomalies_for_symbol(symbol: str) -> int:
    """
    Runs Isolation Forest on one stock and saves flagged days to DB.
    Returns the number of anomalies detected and saved.
    """
    df = load_price_df(symbol)

    if len(df) < 30:
        print(f"  [Anomaly] SKIPPED {symbol}: only {len(df)} rows (need 30+)")
        return 0

    df = engineer_anomaly_features(df)

    # Feature matrix for the model
    feature_cols  = ["daily_return", "high_low_range", "volume_change", "return_zscore"]
    X             = df[feature_cols].values

    # Normalise features — Isolation Forest works better on scaled data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    iso_forest = IsolationForest(
        contamination = CONTAMINATION,
        random_state  = RANDOM_STATE,
        n_estimators  = 100,
    )
    iso_forest.fit(X_scaled)

    # Predict: -1 = anomaly, 1 = normal
    predictions    = iso_forest.predict(X_scaled)
    anomaly_scores = iso_forest.score_samples(X_scaled)   # more negative = more anomalous

    df["is_anomaly"]    = predictions == -1
    df["anomaly_score"] = anomaly_scores

    anomaly_df = df[df["is_anomaly"]].copy()

    print(f"  [Anomaly] {symbol}: {len(anomaly_df)} anomalous days detected "
          f"out of {len(df)} total trading days")

    if anomaly_df.empty:
        return 0

    # Save to database
    session  = SessionLocal()
    inserted = 0

    try:
        for _, row in anomaly_df.iterrows():
            alert = AnomalyAlert(
                symbol        = symbol,
                date          = row["date"],
                close         = round(float(row["close"]), 2),
                daily_return  = round(float(row["daily_return"]), 4),
                zscore        = round(float(row["return_zscore"]), 4),
                anomaly_score = round(float(row["anomaly_score"]), 6),
            )
            session.add(alert)
            try:
                session.commit()
                inserted += 1
            except IntegrityError:
                session.rollback()
    except Exception as e:
        session.rollback()
        print(f"  [Anomaly] ERROR saving {symbol}: {e}")
    finally:
        session.close()

    return inserted


def detect_all_anomalies() -> dict:
    """
    Runs anomaly detection on all stocks in WATCHLIST.
    Returns a summary dict.
    """
    print(f"\n{'='*55}")
    print(f"  Isolation Forest — Anomaly Detection")
    print(f"{'='*55}\n")

    total_anomalies = 0
    results         = {}

    for symbol in WATCHLIST:
        count = detect_anomalies_for_symbol(symbol)
        total_anomalies += count
        results[symbol]  = count

    print(f"\n[Anomaly] Detection complete. Total alerts saved: {total_anomalies}")
    return results


def print_anomaly_report():
    """
    Prints the top anomalous days across all stocks — sorted by
    most extreme anomaly score (most unusual days first).
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(AnomalyAlert)
            .order_by(AnomalyAlert.anomaly_score.asc())   # most anomalous first
            .limit(20)
            .all()
        )
    finally:
        session.close()

    print(f"\n{'='*75}")
    print(f"  Top 20 most anomalous trading days across all stocks")
    print(f"{'='*75}")
    print(f"  {'Symbol':<15} {'Date':<12} {'Close':>10} {'Return%':>10} {'Z-Score':>10}")
    print(f"  {'-'*15} {'-'*12} {'-'*10} {'-'*10} {'-'*10}")

    for r in rows:
        direction = "▲" if r.daily_return > 0 else "▼"
        print(
            f"  {r.symbol:<15} {r.date:<12} {r.close:>10.2f} "
            f"{r.daily_return:>+9.2f}% {direction}  "
            f"{r.zscore:>+9.2f}σ"
        )


if __name__ == "__main__":
    init_db()
    detect_all_anomalies()
    print_anomaly_report()
