# FinSight AI — Week 7: Streamlit Dashboard

## What this week builds

A full interactive dashboard running on localhost with:
- Chat interface connected to the multi-agent system
- Candlestick price chart + LSTM 5-day forecast overlay
- FinBERT sentiment trend (stacked bar chart)
- Isolation Forest anomaly detection chart
- XGBoost risk gauge + SHAP explainability bars
- Full agent report with download button
- Sidebar with quick stats, memory stats, stock selector

---

## Folder structure

```
week7/
├── dashboard/
│   ├── app.py         # MAIN: full Streamlit app (run this)
│   └── charts.py      # all Plotly chart functions
├── agents/            # same as week6
├── tools/             # db_tools + ml_tools
├── memory/            # FAISS + session memory
├── db/database.py
├── saved_models/      # paste from week3
├── vector_store/      # FAISS index (auto-created)
└── requirements-week7.txt
```

---

## Setup (before running)

1. Copy your database:
   cp /path/to/finsight.db week7/db/finsight.db

2. Copy trained models from week3:
   cp week3/saved_models/* week7/saved_models/

3. Copy your FAISS index from week6 (optional, keeps memory):
   cp week6/vector_store/* week7/vector_store/

4. Set up .env:
   cp .env.example .env  (then paste your OpenAI key)

5. Install:
   pip install -r requirements-week7.txt

---

## Run the dashboard

   streamlit run dashboard/app.py

Then open: http://localhost:8501

---

## What each tab shows

  Price & Forecast  candlestick chart + LSTM 5-day prediction line
  Sentiment         stacked bar of daily pos/neg/neutral headlines
  Anomalies         price line with extreme days highlighted in red/green
  Risk & SHAP       gauge chart + horizontal bar of feature contributions
  Full Report       complete GPT-4o-mini report with download button
