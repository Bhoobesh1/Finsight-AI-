# FinSight AI — Week 4: FinBERT Sentiment + Anomaly Detection

## What this week builds

**Part 1 — FinBERT Sentiment Analyzer**
Loads your 1,297 news articles from finsight.db, scores each one as
positive / negative / neutral using FinBERT, and saves results to
a new sentiment_scores table.

**Part 2 — Isolation Forest Anomaly Detector**
Reads 14 stocks of price history, flags days with unusual price movement,
and saves 182 real alerts to a new anomaly_alerts table.

---

## Folder structure

```
week4/
├── db/
│   └── database.py          # adds sentiment_scores + anomaly_alerts tables
├── models/
│   ├── sentiment_analyzer.py  # Part 1: FinBERT scoring
│   └── anomaly_detector.py    # Part 2: Isolation Forest
├── utils/
│   └── week4_viewer.py        # inspect results after running
├── run_week4.py               # ONE-SHOT: runs everything in order
└── requirements-week4.txt
```

---

## Setup (copy your DB in first)

Copy your finsight.db from Week 2 into week4/db/:
```
cp /path/to/finsight.db week4/db/finsight.db
```

Install dependencies:
```
pip install -r requirements-week4.txt
```

---

## Run order

**Run everything at once (recommended):**
```
python run_week4.py
```

**Or run parts individually:**
```
python db/database.py             # Step 1: create new tables
python models/sentiment_analyzer.py  # Step 2: FinBERT scoring (~5-10 mins)
python models/anomaly_detector.py    # Step 3: anomaly detection (~30 secs)
python utils/week4_viewer.py         # Step 4: inspect results
```

---

## Important notes

**FinBERT first-run download (~500MB)**
The first time you run the sentiment analyzer, it downloads FinBERT
weights from HuggingFace. This is a one-time download — subsequent
runs use the local cache instantly. You need an internet connection for this.

**Expected runtime**
- Anomaly detection: ~30 seconds
- FinBERT (1,297 articles, CPU): 5-10 minutes

**Expected results (based on your actual DB)**
- sentiment_scores: ~1,297 rows
- anomaly_alerts: ~182 rows across 14 stocks

---

## What to check after running

1. Run `python utils/week4_viewer.py` — you should see a sentiment
   table with positive/negative/neutral counts per stock and a
   list of the 20 most anomalous trading days.

2. Upload your updated finsight.db here so your coach can
   verify the results before Week 5.
