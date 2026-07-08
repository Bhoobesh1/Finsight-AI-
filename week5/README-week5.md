# FinSight AI — Week 5: Multi-Agent System (LangGraph)

## What this week builds

A 4-agent AI system using LangGraph where agents work together
to answer financial questions autonomously.

**Flow:**
User question → Orchestrator → Research Agent → Analysis Agent → Report Agent → Final Report

---

## Folder structure

```
week5/
├── agents/
│   ├── orchestrator.py      # PART 3: LangGraph graph + symbol extraction
│   ├── research_agent.py    # PART 2: queries DB for all stock data
│   ├── analysis_agent.py    # PART 2: runs LSTM + risk scorer
│   └── report_agent.py      # PART 2: GPT-4o writes the report
├── tools/
│   ├── db_tools.py          # PART 1: DB query functions
│   └── ml_tools.py          # PART 1: LSTM + XGBoost wrappers
├── db/
│   └── database.py          # all tables from weeks 2-4
├── saved_models/            # paste your week3 saved_models here
├── run_agent.py             # PART 4: CLI runner
├── .env.example
└── requirements-week5.txt
```

---

## IMPORTANT: Two things to copy before running

1. Your finsight.db (with Week 4 sentiment + anomaly tables):
   cp /path/to/finsight.db week5/db/finsight.db

2. Your trained models from Week 3:
   cp week3/saved_models/* week5/saved_models/

---

## Setup

1. Copy .env.example to .env and add your OpenAI key:
   cp .env.example .env

2. Install dependencies:
   pip install -r requirements-week5.txt

---

## Run

Single question:
   python run_agent.py "Should I invest in TCS this week?"
   python run_agent.py "Analyse Infosys"
   python run_agent.py "What is the risk level of Wipro?"

Interactive mode (keeps asking):
   python run_agent.py

---

## What happens when you ask a question

1. Orchestrator extracts the stock symbol from your question
2. Research Agent fetches prices, sentiment, news, anomaly alerts from DB
3. Analysis Agent runs LSTM forecast + XGBoost risk scorer
4. Report Agent calls GPT-4o with all the data and writes a report
5. You see the full report + a quick stats summary

---

## Notes

- If OpenAI API is unavailable, the system falls back to a template report
  using only the DB and ML data (no LLM) — so the pipeline never crashes
- Supports natural language: "wipro", "Infosys", "tcs", "MSFT" all work
- All 14 stocks are supported
