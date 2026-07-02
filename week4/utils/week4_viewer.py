"""
utils/week4_viewer.py
----------------------
Inspects the sentiment_scores and anomaly_alerts tables
after running Week 4. Run this anytime to check results.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.database           import SessionLocal, SentimentScore, AnomalyAlert
from models.sentiment_analyzer import get_sentiment_summary, print_sentiment_report
from models.anomaly_detector   import print_anomaly_report
from sqlalchemy import func


def show_row_counts():
    session = SessionLocal()
    try:
        s_count = session.query(func.count(SentimentScore.id)).scalar()
        a_count = session.query(func.count(AnomalyAlert.id)).scalar()
        print(f"\n{'='*55}")
        print(f"  Week 4 — Database summary")
        print(f"{'='*55}")
        print(f"  sentiment_scores : {s_count:,} rows")
        print(f"  anomaly_alerts   : {a_count:,} rows")
    finally:
        session.close()


def show_sample_sentiments(symbol: str = "INFY.NS", limit: int = 5):
    session = SessionLocal()
    try:
        rows = (
            session.query(SentimentScore)
            .filter(SentimentScore.symbol == symbol)
            .order_by(SentimentScore.published_at.desc())
            .limit(limit)
            .all()
        )
        print(f"\n  Recent sentiment scores — {symbol}")
        print(f"  {'-'*60}")
        for r in rows:
            emoji = "+" if r.label == "positive" else ("-" if r.label == "negative" else "o")
            print(f"  [{emoji}] {r.label:<9} {r.score:.2f}  {r.title[:55]}")
    finally:
        session.close()


if __name__ == "__main__":
    show_row_counts()
    print_sentiment_report()
    show_sample_sentiments("INFY.NS")
    show_sample_sentiments("TCS.NS")
    print_anomaly_report()
