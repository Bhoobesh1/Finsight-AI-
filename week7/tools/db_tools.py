import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import SessionLocal, StockPrice, NewsArticle, SentimentScore, AnomalyAlert

def get_stock_prices(symbol: str, days: int = 30) -> dict:
    session = SessionLocal()
    try:
        rows = (session.query(StockPrice.date, StockPrice.close, StockPrice.open_price,
                              StockPrice.high_price, StockPrice.low_price, StockPrice.volume)
                .filter(StockPrice.symbol == symbol)
                .order_by(StockPrice.date.desc()).limit(days).all())
        if not rows:
            return {"error": f"No price data found for {symbol}"}
        prices = [{"date": r.date, "open": r.open_price, "high": r.high_price,
                   "low": r.low_price, "close": r.close, "volume": r.volume}
                  for r in reversed(rows)]
        latest, oldest = prices[-1]["close"], prices[0]["close"]
        return {"symbol": symbol, "days_returned": len(prices),
                "latest_close": latest, "latest_date": prices[-1]["date"],
                "period_change_pct": round((latest - oldest) / oldest * 100, 2),
                "prices": prices}
    finally:
        session.close()

def get_sentiment_summary(symbol: str) -> dict:
    session = SessionLocal()
    try:
        rows = session.query(SentimentScore).filter(SentimentScore.symbol == symbol).all()
        if not rows:
            return {"error": f"No sentiment data for {symbol}"}
        counts = {"positive": 0, "negative": 0, "neutral": 0}
        for r in rows:
            counts[r.label] = counts.get(r.label, 0) + 1
        total = len(rows)
        score = round((counts["positive"] - counts["negative"]) / total, 3)
        return {"symbol": symbol, "total_articles": total,
                "positive": counts["positive"], "negative": counts["negative"],
                "neutral": counts["neutral"], "sentiment_score": score,
                "outlook": "POSITIVE" if score > 0.1 else ("NEGATIVE" if score < -0.1 else "NEUTRAL")}
    finally:
        session.close()

def get_recent_news(symbol: str, limit: int = 5) -> dict:
    session = SessionLocal()
    try:
        rows = (session.query(NewsArticle.title, NewsArticle.published_at,
                              NewsArticle.source, SentimentScore.label, SentimentScore.score)
                .join(SentimentScore, NewsArticle.id == SentimentScore.article_id)
                .filter(NewsArticle.symbol == symbol)
                .order_by(NewsArticle.published_at.desc()).limit(limit).all())
        if not rows:
            return {"error": f"No news found for {symbol}"}
        return {"symbol": symbol, "articles": [
            {"title": r.title, "published_at": r.published_at,
             "source": r.source, "sentiment": r.label, "confidence": round(r.score, 2)}
            for r in rows]}
    finally:
        session.close()

def get_anomaly_alerts(symbol: str) -> dict:
    session = SessionLocal()
    try:
        rows = (session.query(AnomalyAlert).filter(AnomalyAlert.symbol == symbol)
                .order_by(AnomalyAlert.anomaly_score.asc()).all())
        if not rows:
            return {"symbol": symbol, "anomalies": [], "count": 0}
        anomalies = [{"date": r.date, "close": r.close,
                      "daily_return": round(r.daily_return, 2),
                      "zscore": round(r.zscore, 2),
                      "direction": "UP" if r.daily_return > 0 else "DOWN"}
                     for r in rows]
        return {"symbol": symbol, "count": len(anomalies),
                "most_extreme": anomalies[0], "anomalies": anomalies[:10]}
    finally:
        session.close()

def get_all_symbols() -> list:
    session = SessionLocal()
    try:
        return sorted([r[0] for r in session.query(StockPrice.symbol).distinct().all()])
    finally:
        session.close()

def get_sentiment_by_date(symbol: str) -> list:
    """Returns daily sentiment counts for trend chart."""
    session = SessionLocal()
    try:
        rows = (session.query(SentimentScore.published_at, SentimentScore.label)
                .filter(SentimentScore.symbol == symbol)
                .order_by(SentimentScore.published_at.asc()).all())
        from collections import defaultdict
        daily = defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0})
        for r in rows:
            date = (r.published_at or "")[:10]
            if date:
                daily[date][r.label] += 1
        return [{"date": d, **counts} for d, counts in sorted(daily.items())]
    finally:
        session.close()
