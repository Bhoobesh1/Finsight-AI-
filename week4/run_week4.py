"""
run_week4.py
-------------
ONE-SHOT RUNNER — run this file to execute all of Week 4:
  Step 1: Creates the two new DB tables (sentiment_scores, anomaly_alerts)
  Step 2: Scores all 1,297 news articles with FinBERT
  Step 3: Detects price anomalies for all 14 stocks
  Step 4: Prints a full report of results

Run from inside the week4 folder:
    python run_week4.py

NOTE: Step 2 downloads ~500MB of FinBERT weights on first run.
      This is a one-time download — subsequent runs use the cache.
      Scoring 1,297 articles takes about 5-10 minutes on CPU.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from db.database                   import init_db
from models.sentiment_analyzer     import score_all_articles, print_sentiment_report
from models.anomaly_detector       import detect_all_anomalies, print_anomaly_report

print("\n" + "#"*55)
print("  FinSight AI — Week 4: FinBERT + Anomaly Detection")
print("#"*55)

print("\nStep 1/3: Creating new database tables ...")
init_db()

print("\nStep 2/3: Running FinBERT on all news articles ...")
print("          (First run downloads ~500MB — this is normal)")
score_all_articles()

print("\nStep 3/3: Running Isolation Forest anomaly detection ...")
detect_all_anomalies()

print("\n" + "="*55)
print("  Week 4 complete — here are your results:")
print("="*55)
print_sentiment_report()
print_anomaly_report()

print("\n" + "="*55)
print("  Next steps:")
print("  - Inspect results: python utils/week4_viewer.py")
print("  - Upload your updated finsight.db here so I can verify it")
print("="*55 + "\n")
