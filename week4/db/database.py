"""
db/database.py
--------------
Extends the existing finsight.db schema with two new tables:
  - sentiment_scores  : FinBERT results for every news article
  - anomaly_alerts    : Isolation Forest flags for unusual price days

Safe to run multiple times — tables are only created if they don't exist.
"""

from sqlalchemy import (
    create_engine, Column, String, Float,
    Integer, DateTime, Text, UniqueConstraint
)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "db", "finsight.db")
DB_URL   = f"sqlite:///{DB_PATH}"

engine       = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)
Base         = declarative_base()


class StockPrice(Base):
    __tablename__ = "stock_prices"
    id         = Column(Integer, primary_key=True, autoincrement=True)
    symbol     = Column(String(20),  nullable=False)
    date       = Column(String(20),  nullable=False)
    open_price = Column(Float)
    high_price = Column(Float)
    low_price  = Column(Float)
    close      = Column(Float, nullable=False)
    volume     = Column(Float)
    fetched_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("symbol", "date", name="uq_symbol_date"),)


class NewsArticle(Base):
    __tablename__ = "news_articles"
    id           = Column(Integer, primary_key=True, autoincrement=True)
    symbol       = Column(String(20),  nullable=False)
    title        = Column(String(500), nullable=False)
    description  = Column(Text)
    source       = Column(String(200))
    published_at = Column(String(50))
    url          = Column(String(1000))
    fetched_at   = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("symbol", "title", name="uq_symbol_title"),)


# ── NEW: Week 4 Table 1 ────────────────────────────────────────────────────────
class SentimentScore(Base):
    """
    Stores FinBERT sentiment results for each news article.
    One row = one article scored.

    label      : 'positive', 'negative', or 'neutral'
    score      : confidence between 0.0 and 1.0
    article_id : links back to news_articles.id
    """
    __tablename__ = "sentiment_scores"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(Integer, nullable=False)
    symbol     = Column(String(20),  nullable=False)
    title      = Column(String(500))
    label      = Column(String(20),  nullable=False)
    score      = Column(Float,       nullable=False)
    published_at = Column(String(50))
    scored_at  = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("article_id", name="uq_article_sentiment"),
    )

    def __repr__(self):
        return f"<Sentiment {self.symbol} | {self.label} {self.score:.2f} | {self.title[:40]}>"


# ── NEW: Week 4 Table 2 ────────────────────────────────────────────────────────
class AnomalyAlert(Base):
    """
    Stores dates flagged as anomalous by the Isolation Forest model.
    One row = one anomalous trading day for a stock.

    anomaly_score : the raw Isolation Forest score (more negative = more anomalous)
    daily_return  : actual % price change on that day
    zscore        : how many standard deviations from the mean daily return
    """
    __tablename__ = "anomaly_alerts"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    symbol        = Column(String(20), nullable=False)
    date          = Column(String(20), nullable=False)
    close         = Column(Float)
    daily_return  = Column(Float)
    zscore        = Column(Float)
    anomaly_score = Column(Float)
    detected_at   = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("symbol", "date", name="uq_anomaly_symbol_date"),
    )

    def __repr__(self):
        return f"<Anomaly {self.symbol} {self.date} return={self.daily_return:.2f}%>"


def init_db():
    """
    Creates the two new Week 4 tables in your existing finsight.db.
    All existing data is untouched.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    Base.metadata.create_all(engine)
    print(f"[DB] Tables ready: sentiment_scores, anomaly_alerts")
    print(f"[DB] Database: {DB_PATH}")


if __name__ == "__main__":
    init_db()
