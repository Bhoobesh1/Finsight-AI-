from database.model      import init_db
from data.stock_fetcher import fetch_all_historical
from data.news_fetcher  import fetch_all_news

print("\n" + "="*55)
print("  FinSight AI — Week 2 Setup")
print("="*55)

print("\nStep 1/3: Initialising database ...")
init_db()

print("\nStep 2/3: Seeding 365 days of stock price history ...")
print("(This may take 1-2 minutes — downloading 14 stocks)\n")
fetch_all_historical(days=365)

print("\nStep 3/3: Seeding last 30 days of news headlines ...")
print("(Requires NEWS_API_KEY in your .env file)\n")
fetch_all_news(days_back=30)

print("\n" + "="*55)
print("  Setup complete!")
print("  - Database  : db/finsight.db")
print("  - Next step : python scheduler/scheduler.py")
print("  - To inspect: python utils/db_viewer.py")
print("="*55 + "\n")
