from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from datetime import datetime
import logging
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.stock_fetcher import fetch_all_today
from data.news_fetcher  import fetch_all_news
from database.model        import init_db

# Logging setup — writes to logs/scheduler.log
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    handlers= [
        logging.FileHandler("logs/scheduler.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def job_fetch_stocks():
    logger.info("=== JOB STARTED: fetch_stocks ===")
    try:
        fetch_all_today()
        logger.info("=== JOB DONE: fetch_stocks ===")
    except Exception as e:
        logger.error(f"=== JOB FAILED: fetch_stocks | {e} ===")


def job_fetch_news():
    logger.info("=== JOB STARTED: fetch_news ===")
    try:
        fetch_all_news(days_back=1)
        logger.info("=== JOB DONE: fetch_news ===")
    except Exception as e:
        logger.error(f"=== JOB FAILED: fetch_news | {e} ===")


def start_scheduler():
    init_db()

    scheduler = BlockingScheduler(timezone="Asia/Kolkata")

    # Stock prices — every day at 6:30 PM IST (NSE closes at 3:30 PM)
    scheduler.add_job(
        job_fetch_stocks,
        trigger = CronTrigger(hour=18, minute=30, timezone="Asia/Kolkata"),
        id      = "stock_daily",
        name    = "Daily stock price fetch",
    )

    # News — every 6 hours (12 AM, 6 AM, 12 PM, 6 PM IST)
    scheduler.add_job(
        job_fetch_news,
        trigger = CronTrigger(hour="0,6,12,18", minute=0, timezone="Asia/Kolkata"),
        id      = "news_6h",
        name    = "News fetch every 6 hours",
    )

    print("\n" + "="*55)
    print("  FinSight AI — Data Pipeline Scheduler")
    print("="*55)
    print(f"  Started at : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Stock job  : Daily at 6:30 PM IST")
    print(f"  News job   : Every 6 hours")
    print(f"  Log file   : logs/scheduler.log")
    print("  Press Ctrl+C to stop")
    print("="*55 + "\n")

    try:
        scheduler.start()
    except KeyboardInterrupt:
        logger.info("Scheduler stopped by user.")
        print("\n[Scheduler] Stopped. Goodbye!")


if __name__ == "__main__":
    start_scheduler()
