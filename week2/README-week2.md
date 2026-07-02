# FinSight AI — Week 2: Data Pipeline

## What this week builds
A fully automated data pipeline that:
- Pulls **stock prices** (OHLCV) for 14 Indian + US stocks using yfinance
- Pulls **news headlines** for each stock using NewsAPI
- Stores everything in a **local SQLite database**
- Runs a **background scheduler** that keeps data fresh automatically

---

## Folder structure

```
week2/
├── db/
│   └── database.py          # SQLite tables: stock_prices, news_articles, fetch_log
├── data/
│   ├── stock_fetcher.py     # yfinance → SQLite
│   └── news_fetcher.py      # NewsAPI → SQLite
├── scheduler/
│   └── scheduler.py         # APScheduler: runs jobs automatically
├── utils/
│   └── db_viewer.py         # Inspect what's in the database
├── setup_week2.py           # Run once to seed the database
├── requirements-week2.txt
└── .env.example
```

---

## Setup (do this once)

**1. Create your .env file**
```
cp .env.example .env
```
Then open `.env` and paste your actual API keys.

**2. Install dependencies**
```
pip install -r requirements-week2.txt
```

**3. Seed the database**
```
python setup_week2.py
```
This creates `db/finsight.db` and fills it with 90 days of stock data + 7 days of news.

---

## Daily use

**Start the scheduler (keeps data fresh)**
```
python scheduler/scheduler.py
```
Leave this running. It fetches stocks at 6:30 PM IST and news every 6 hours.

**Inspect the database anytime**
```
python utils/db_viewer.py
```

---

## API Keys needed

| Key | Where to get | Cost |
|-----|-------------|------|
| NEWS_API_KEY | newsapi.org | Free (100 req/day) |
| OPENAI_API_KEY | platform.openai.com | Already have it |
| ALPHA_VANTAGE_KEY | alphavantage.co | Free (25 req/day) — optional this week |

---

## Stocks tracked

**Indian (NSE):** Reliance, TCS, Infosys, Wipro, HDFC Bank, ICICI Bank, L&T, SBI, Bajaj Finance, HUL  
**US:** Apple, Google, Microsoft, Amazon
