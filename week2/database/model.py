from sqlalchemy import (
    create_engine, Column, String, Float,
    Integer, DateTime, Text, UniqueConstraint
)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime , UTC
import os

# Database location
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
    fetched_at = Column(DateTime, default=lambda: datetime.now(UTC))

    __table_args__ = (
        UniqueConstraint("symbol", "date", name="uq_symbol_date"),
    )

    def __repr__(self):
        return f"<StockPrice {self.symbol} {self.date} close={self.close}>"


class NewsArticle(Base):
    __tablename__ = "news_articles"

    id           = Column(Integer, primary_key=True, autoincrement=True)
    symbol       = Column(String(20),  nullable=False)
    title        = Column(String(500), nullable=False)
    description  = Column(Text)
    source       = Column(String(200))
    published_at = Column(String(50))
    url          = Column(String(1000))
    fetched_at   = Column(DateTime, default=lambda: datetime.now(UTC))

    __table_args__ = (
        UniqueConstraint("symbol", "title", name="uq_symbol_title"),
    )

    def __repr__(self):
        return f"<NewsArticle {self.symbol} | {self.title[:60]}>"


class FetchLog(Base):
    __tablename__ = "fetch_log"

    id       = Column(Integer, primary_key=True, autoincrement=True)
    job_name = Column(String(100))
    status   = Column(String(20))
    message  = Column(Text)
    ran_at   = Column(DateTime,default=lambda: datetime.now(UTC))

    def __repr__(self):
        return f"<FetchLog {self.job_name} {self.status} @ {self.ran_at}>"


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    Base.metadata.create_all(engine)
    print(f"[DB] Database ready at: {DB_PATH}")
    print(f"[DB] Tables: stock_prices, news_articles, fetch_log")


if __name__ == "__main__":
    init_db()
