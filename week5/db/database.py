"""
db/database.py
--------------
Read-only access to finsight.db — all tables from Week 2, 3, 4.
Week 5 only reads from the database; all writing was done in earlier weeks.
"""

from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, Text, UniqueConstraint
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
    symbol     = Column(String(20), nullable=False)
    date       = Column(String(20), nullable=False)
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
    symbol       = Column(String(20), nullable=False)
    title        = Column(String(500), nullable=False)
    description  = Column(Text)
    source       = Column(String(200))
    published_at = Column(String(50))
    url          = Column(String(1000))
    fetched_at   = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("symbol", "title", name="uq_symbol_title"),)


class SentimentScore(Base):
    __tablename__ = "sentiment_scores"
    id           = Column(Integer, primary_key=True, autoincrement=True)
    article_id   = Column(Integer, nullable=False)
    symbol       = Column(String(20), nullable=False)
    title        = Column(String(500))
    label        = Column(String(20), nullable=False)
    score        = Column(Float, nullable=False)
    published_at = Column(String(50))
    scored_at    = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("article_id", name="uq_article_sentiment"),)


class AnomalyAlert(Base):
    __tablename__ = "anomaly_alerts"
    id            = Column(Integer, primary_key=True, autoincrement=True)
    symbol        = Column(String(20), nullable=False)
    date          = Column(String(20), nullable=False)
    close         = Column(Float)
    daily_return  = Column(Float)
    zscore        = Column(Float)
    anomaly_score = Column(Float)
    detected_at   = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("symbol", "date", name="uq_anomaly_symbol_date"),)
