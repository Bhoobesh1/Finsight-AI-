"""
agents/research_agent.py
--------------------------
PART 3 — Research Agent (Week 6 version)

Same as Week 5 but now checks FAISS long-term memory first.
If relevant past reports exist, they are injected into the state
so the Report Agent can reference them when writing the new report.

New behaviour added:
  - Before querying the DB, searches vector store for past reports
  - Injects up to 2 past reports as "memory_context" in state
  - Report Agent will reference these for richer analysis
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.db_tools      import get_stock_prices, get_sentiment_summary, get_recent_news, get_anomaly_alerts
from memory.vector_store import search_similar_reports


def research_agent_node(state: dict) -> dict:
    """
    LangGraph node — Research Agent with long-term memory retrieval.
    """
    symbol = state.get("symbol", "").upper().strip()
    if not symbol:
        state["error"] = "No symbol provided to Research Agent."
        return state

    print(f"\n[Research Agent] Gathering data for {symbol} ...")

    # ── NEW: Check long-term memory first ────────────────────────────────────
    past_reports = search_similar_reports(
        query  = f"{symbol} stock analysis investment",
        symbol = symbol,
        top_k  = 2,
    )
    if past_reports:
        print(f"  [Memory] Found {len(past_reports)} past report(s) for {symbol}")
        state["memory_context"] = past_reports
    else:
        print(f"  [Memory] No past reports found for {symbol} — fresh analysis")
        state["memory_context"] = []

    # ── Existing DB queries (same as Week 5) ─────────────────────────────────
    price_data = get_stock_prices(symbol, days=30)
    if "error" in price_data:
        state["error"] = price_data["error"]
        return state
    print(f"  Prices: {price_data['days_returned']} days, "
          f"latest={price_data['latest_close']} on {price_data['latest_date']}")

    sentiment_data = get_sentiment_summary(symbol)
    if "error" not in sentiment_data:
        print(f"  Sentiment: {sentiment_data['outlook']} "
              f"(score={sentiment_data['sentiment_score']})")

    news_data    = get_recent_news(symbol, limit=5)
    anomaly_data = get_anomaly_alerts(symbol)
    print(f"  Anomalies: {anomaly_data['count']} flagged days")

    state["price_data"]        = price_data
    state["sentiment_data"]    = sentiment_data
    state["recent_news"]       = news_data
    state["anomaly_data"]      = anomaly_data
    state["research_complete"] = True

    print(f"[Research Agent] Done.")
    return state
