"""
tools/db_tools.py
------------------
PART 1 — Database Tools

These are plain Python functions the Research Agent calls as tools.
Each function queries finsight.db and returns a clean dict the agent
can read and pass to other agents.

Tools available:
  get_stock_prices      : last N days of OHLCV data for a symbol
  get_sentiment_summary : positive/negative/neutral counts + score
  get_recent_news       : latest headlines with sentiment labels
  get_anomaly_alerts    : flagged unusual trading days
  get_all_symbols       : list of all tracked stocks
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.database import SessionLocal, StockPrice, NewsArticle, SentimentScore, AnomalyAlert
from sqlalchemy  import func


def get_stock_prices(symbol: str, days: int = 30) -> dict:
    """
    Returns the last `days` closing prices for a stock.
    Used by the Analysis Agent to feed into the LSTM predictor.
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(StockPrice.date, StockPrice.close,
                          StockPrice.open_price, StockPrice.high_price,
                          StockPrice.low_price, StockPrice.volume)
            .filter(StockPrice.symbol == symbol)
            .order_by(StockPrice.date.desc())
            .limit(days)
            .all()
        )
        if not rows:
            return {"error": f"No price data found for {symbol}"}

        prices = [
            {
                "date" : r.date,
                "open" : r.open_price,
                "high" : r.high_price,
                "low"  : r.low_price,
                "close": r.close,
                "volume": r.volume,
            }
            for r in reversed(rows)   # oldest first
        ]

        latest      = prices[-1]["close"]
        oldest      = prices[0]["close"]
        pct_change  = round((latest - oldest) / oldest * 100, 2)

        return {
            "symbol"        : symbol,
            "days_returned" : len(prices),
            "latest_close"  : latest,
            "latest_date"   : prices[-1]["date"],
            "period_change_pct": pct_change,
            "prices"        : prices,
        }
    finally:
        session.close()


def get_sentiment_summary(symbol: str) -> dict:
    """
    Returns sentiment breakdown for a stock from all scored news articles.
    Sentiment score: -1.0 (very negative) to +1.0 (very positive)
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(SentimentScore)
            .filter(SentimentScore.symbol == symbol)
            .all()
        )
        if not rows:
            return {"error": f"No sentiment data for {symbol}"}

        counts = {"positive": 0, "negative": 0, "neutral": 0}
        for r in rows:
            counts[r.label] = counts.get(r.label, 0) + 1

        total          = len(rows)
        sentiment_score = round((counts["positive"] - counts["negative"]) / total, 3)

        if sentiment_score > 0.1:
            outlook = "POSITIVE"
        elif sentiment_score < -0.1:
            outlook = "NEGATIVE"
        else:
            outlook = "NEUTRAL"

        return {
            "symbol"         : symbol,
            "total_articles" : total,
            "positive"       : counts["positive"],
            "negative"       : counts["negative"],
            "neutral"        : counts["neutral"],
            "sentiment_score": sentiment_score,
            "outlook"        : outlook,
        }
    finally:
        session.close()


def get_recent_news(symbol: str, limit: int = 5) -> dict:
    """
    Returns the most recent news headlines with their FinBERT sentiment labels.
    The Report Agent uses these to write a contextual summary.
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(
                NewsArticle.title,
                NewsArticle.published_at,
                NewsArticle.source,
                SentimentScore.label,
                SentimentScore.score,
            )
            .join(SentimentScore, NewsArticle.id == SentimentScore.article_id)
            .filter(NewsArticle.symbol == symbol)
            .order_by(NewsArticle.published_at.desc())
            .limit(limit)
            .all()
        )

        if not rows:
            return {"error": f"No news found for {symbol}"}

        articles = [
            {
                "title"       : r.title,
                "published_at": r.published_at,
                "source"      : r.source,
                "sentiment"   : r.label,
                "confidence"  : round(r.score, 2),
            }
            for r in rows
        ]
        return {"symbol": symbol, "articles": articles}
    finally:
        session.close()


def get_anomaly_alerts(symbol: str) -> dict:
    """
    Returns all flagged anomalous trading days for a stock.
    Sorted by most extreme (lowest anomaly score = most unusual).
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(AnomalyAlert)
            .filter(AnomalyAlert.symbol == symbol)
            .order_by(AnomalyAlert.anomaly_score.asc())
            .all()
        )

        if not rows:
            return {"symbol": symbol, "anomalies": [], "count": 0}

        anomalies = [
            {
                "date"        : r.date,
                "close"       : r.close,
                "daily_return": round(r.daily_return, 2),
                "zscore"      : round(r.zscore, 2),
                "direction"   : "UP" if r.daily_return > 0 else "DOWN",
            }
            for r in rows
        ]

        most_extreme = anomalies[0]
        return {
            "symbol"      : symbol,
            "count"       : len(anomalies),
            "most_extreme": most_extreme,
            "anomalies"   : anomalies[:5],   # top 5 most extreme
        }
    finally:
        session.close()


def get_all_symbols() -> list:
    """Returns all stock symbols tracked in the database."""
    session = SessionLocal()
    try:
        rows = session.query(StockPrice.symbol).distinct().all()
        return [r[0] for r in rows]
    finally:
        session.close()


if __name__ == "__main__":
    print("=== Testing DB Tools ===\n")

    print("Stock prices (INFY.NS, last 5 days):")
    result = get_stock_prices("INFY.NS", days=5)
    for p in result["prices"]:
        print(f"  {p['date']}  close={p['close']}")
    print(f"  Period change: {result['period_change_pct']}%\n")

    print("Sentiment summary (RELIANCE.NS):")
    s = get_sentiment_summary("RELIANCE.NS")
    print(f"  Outlook: {s['outlook']}  Score: {s['sentiment_score']}\n")

    print("Recent news (TCS.NS):")
    n = get_recent_news("TCS.NS", limit=3)
    for a in n["articles"]:
        print(f"  [{a['sentiment']}] {a['title'][:60]}")
    print()

    print("Anomaly alerts (WIPRO.NS):")
    al = get_anomaly_alerts("WIPRO.NS")
    print(f"  Total anomalies: {al['count']}")
    if al["anomalies"]:
        print(f"  Most extreme: {al['most_extreme']['date']}  "
              f"{al['most_extreme']['daily_return']:+.2f}%")
