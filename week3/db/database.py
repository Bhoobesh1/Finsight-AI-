"""
db/database.py
--------------
Same database setup as Week 2. Copied here so Week 3 is self-contained
and can read directly from your existing finsight.db.

Just point this at your real finsight.db file path before running.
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


class FetchLog(Base):
    __tablename__ = "fetch_log"
    id       = Column(Integer, primary_key=True, autoincrement=True)
    job_name = Column(String(100))
    status   = Column(String(20))
    message  = Column(Text)
    ran_at   = Column(DateTime, default=datetime.utcnow)


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    Base.metadata.create_all(engine)
