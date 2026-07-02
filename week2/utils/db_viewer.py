import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.model import SessionLocal, StockPrice, NewsArticle, FetchLog
from sqlalchemy  import func


def print_separator(title: str):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def show_row_counts():
    print_separator("Row counts per table")
    session = SessionLocal()
    try:
        stock_count = session.query(func.count(StockPrice.id)).scalar()
        news_count  = session.query(func.count(NewsArticle.id)).scalar()
        log_count   = session.query(func.count(FetchLog.id)).scalar()
        print(f"  stock_prices   : {stock_count:,} rows")
        print(f"  news_articles  : {news_count:,} rows")
        print(f"  fetch_log      : {log_count:,} rows")
    finally:
        session.close()


def show_latest_prices(limit_per_symbol: int = 3):
    print_separator("Latest stock prices")
    session = SessionLocal()
    try:
        symbols = [r[0] for r in session.query(StockPrice.symbol).distinct().all()]
        for symbol in symbols:
            rows = (
                session.query(StockPrice)
                .filter(StockPrice.symbol == symbol)
                .order_by(StockPrice.date.desc())
                .limit(limit_per_symbol)
                .all()
            )
            print(f"\n  {symbol}")
            for r in rows:
                print(f"    {r.date}  open={r.open_price:.2f}  "
                      f"close={r.close:.2f}  vol={int(r.volume):,}")
    finally:
        session.close()


def show_latest_news(limit_per_symbol: int = 2):
    print_separator("Latest news headlines")
    session = SessionLocal()
    try:
        symbols = [r[0] for r in session.query(NewsArticle.symbol).distinct().all()]
        for symbol in symbols:
            rows = (
                session.query(NewsArticle)
                .filter(NewsArticle.symbol == symbol)
                .order_by(NewsArticle.published_at.desc())
                .limit(limit_per_symbol)
                .all()
            )
            print(f"\n  {symbol}")
            for r in rows:
                print(f"    [{r.published_at[:10]}] {r.title[:80]}")
    finally:
        session.close()


def show_fetch_log(limit: int = 10):
    print_separator("Recent scheduler logs")
    session = SessionLocal()
    try:
        rows = (
            session.query(FetchLog)
            .order_by(FetchLog.ran_at.desc())
            .limit(limit)
            .all()
        )
        for r in rows:
            print(f"  [{r.ran_at}] {r.job_name:20} {r.status:8} {r.message}")
    finally:
        session.close()


if __name__ == "__main__":
    show_row_counts()
    show_latest_prices()
    show_latest_news()
    show_fetch_log()
    print("\n")
