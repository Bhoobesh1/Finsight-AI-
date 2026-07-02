import requests
import os
from datetime import datetime, timedelta
from sqlalchemy.exc import IntegrityError
from dotenv import load_dotenv

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database.model import SessionLocal, NewsArticle, FetchLog, init_db

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY")
NEWS_API_URL = "https://newsapi.org/v2/everything"

# Maps stock symbol → search keyword for NewsAPI
SYMBOL_TO_KEYWORD = {
    "RELIANCE.NS" : "Reliance Industries",
    "TCS.NS"      : "Tata Consultancy Services TCS",
    "INFY.NS"     : "Infosys",
    "WIPRO.NS"    : "Wipro",
    "HDFCBANK.NS" : "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "LT.NS"       : "Larsen Toubro",
    "SBIN.NS"     : "State Bank of India SBI",
    "BAJFINANCE.NS":"Bajaj Finance",
    "HINDUNILVR.NS":"Hindustan Unilever HUL",
    "AAPL"        : "Apple Inc stock",
    "GOOGL"       : "Google Alphabet stock",
    "MSFT"        : "Microsoft stock",
    "AMZN"        : "Amazon stock",
}


def fetch_news_for_symbol(symbol: str, days_back: int = 7) -> int:
    if not NEWS_API_KEY:
        print("  [News] ERROR: NEWS_API_KEY not set in .env")
        return 0

    keyword  = SYMBOL_TO_KEYWORD.get(symbol, symbol)
    from_dt  = (datetime.today() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    params = {
        "q"          : keyword,
        "from"       : from_dt,
        "sortBy"     : "publishedAt",
        "language"   : "en",
        "pageSize"   : 100,
        "apiKey"     : NEWS_API_KEY,
    }

    print(f"  [News] Fetching news for {symbol} (keyword: '{keyword}') ...")

    try:
        response = requests.get(NEWS_API_URL, params=params, timeout=10)
        response.raise_for_status()
        data     = response.json()
    except requests.RequestException as e:
        print(f"  [News] Request failed for {symbol}: {e}")
        return 0

    articles = data.get("articles", [])

    if not articles:
        print(f"  [News] No articles found for {symbol}.")
        return 0

    inserted = 0
    session  = SessionLocal()

    try:
        for article in articles:
            title = article.get("title", "")
            if not title or title == "[Removed]":
                continue

            record = NewsArticle(
                symbol       = symbol,
                title        = title[:500],
                description  = (article.get("description") or "")[:2000],
                source       = article.get("source", {}).get("name", ""),
                published_at = article.get("publishedAt", ""),
                url          = (article.get("url") or "")[:1000],
            )
            session.add(record)

            try:
                session.commit()
                inserted += 1
            except IntegrityError:
                session.rollback()

        print(f"  [News] {symbol}: {inserted} new articles saved.")
    except Exception as e:
        session.rollback()
        print(f"  [News] ERROR for {symbol}: {e}")
    finally:
        session.close()

    return inserted


def fetch_all_news(days_back: int = 7):
    print(f"\n[News] Running news fetch — {datetime.now():%Y-%m-%d %H:%M}")
    total   = 0
    session = SessionLocal()

    for symbol in SYMBOL_TO_KEYWORD:
        count  = fetch_news_for_symbol(symbol, days_back=days_back)
        total += count
        log    = FetchLog(
            job_name = "fetch_news",
            status   = "success",
            message  = f"{symbol}: {count} articles"
        )
        session.add(log)
        session.commit()

    session.close()
    print(f"[News] Done. Total articles saved: {total}")


if __name__ == "__main__":
    init_db()
    fetch_all_news(days_back=30)
