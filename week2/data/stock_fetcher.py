import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from sqlalchemy.exc import IntegrityError

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database.model import SessionLocal, StockPrice, FetchLog, init_db


# Stocks to track
# .NS suffix = NSE India | no suffix = US stocks
WATCHLIST = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "WIPRO.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "LT.NS",
    "SBIN.NS",
    "BAJFINANCE.NS",
    "HINDUNILVR.NS",
    "AAPL",
    "GOOGL",
    "MSFT",
    "AMZN",
]


def fetch_historical(symbol: str, days: int = 90) -> int:
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=days)

    print(f"  [Stock] Fetching {days}-day history for {symbol} ...")

    ticker = yf.Ticker(symbol)
    df     = ticker.history(start=start_date.strftime("%Y-%m-%d"),
                            end=end_date.strftime("%Y-%m-%d"))

    if df.empty:
        print(f"  [Stock] WARNING: No data returned for {symbol}")
        return 0

    inserted = 0
    session  = SessionLocal()

    try:
        for date_idx, row in df.iterrows():
            record = StockPrice(
                symbol     = symbol,
                date       = date_idx.strftime("%Y-%m-%d"),
                open_price = round(float(row["Open"]),  4),
                high_price = round(float(row["High"]),  4),
                low_price  = round(float(row["Low"]),   4),
                close      = round(float(row["Close"]), 4),
                volume     = float(row["Volume"]),
            )
            session.add(record)

            try:
                session.commit()
                inserted += 1
            except IntegrityError:
                # Row already exists for this symbol + date — skip
                session.rollback()

        print(f"  [Stock] {symbol}: {inserted} new rows saved.")
    except Exception as e:
        session.rollback()
        print(f"  [Stock] ERROR for {symbol}: {e}")
    finally:
        session.close()

    return inserted


def fetch_today(symbol: str) -> int:
    print(f"  [Stock] Fetching today's data for {symbol} ...")

    ticker = yf.Ticker(symbol)
    df     = ticker.history(period="1d")

    if df.empty:
        print(f"  [Stock] No data for {symbol} today (market may be closed).")
        return 0

    inserted = 0
    session  = SessionLocal()

    try:
        for date_idx, row in df.iterrows():
            record = StockPrice(
                symbol     = symbol,
                date       = date_idx.strftime("%Y-%m-%d"),
                open_price = round(float(row["Open"]),  4),
                high_price = round(float(row["High"]),  4),
                low_price  = round(float(row["Low"]),   4),
                close      = round(float(row["Close"]), 4),
                volume     = float(row["Volume"]),
            )
            session.add(record)

            try:
                session.commit()
                inserted += 1
            except IntegrityError:
                session.rollback()
                print(f"  [Stock] {symbol} today already in DB — skipped.")

    except Exception as e:
        session.rollback()
        print(f"  [Stock] ERROR for {symbol}: {e}")
    finally:
        session.close()

    return inserted


def fetch_all_historical(days: int = 90):
    print(f"\n{'='*55}")
    print(f"  Seeding database with {days} days of historical data")
    print(f"  Stocks: {len(WATCHLIST)}")
    print(f"{'='*55}\n")

    total   = 0
    session = SessionLocal()

    for symbol in WATCHLIST:
        count  = fetch_historical(symbol, days=days)
        total += count
        log    = FetchLog(
            job_name = "fetch_historical",
            status   = "success",
            message  = f"{symbol}: {count} rows inserted"
        )
        session.add(log)
        session.commit()

    session.close()
    print(f"\n[Stock] Done. Total rows inserted: {total}")


def fetch_all_today():
    print(f"\n[Stock] Running daily price fetch — {datetime.now():%Y-%m-%d %H:%M}")
    total   = 0
    session = SessionLocal()

    for symbol in WATCHLIST:
        count  = fetch_today(symbol)
        total += count
        log    = FetchLog(
            job_name = "fetch_today",
            status   = "success",
            message  = f"{symbol}: {count} rows"
        )
        session.add(log)
        session.commit()

    session.close()
    print(f"[Stock] Daily fetch complete. {total} new rows.")


if __name__ == "__main__":
    init_db()
    fetch_all_historical(days=365)
