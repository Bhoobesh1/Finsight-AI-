"""
agents/research_agent.py
--------------------------
PART 2 — Research Agent

This agent's job: gather all raw data about a stock from the database.
It calls db_tools functions, collects the results, and stores them
in the shared state for the Analysis Agent to use next.

The Research Agent does NOT analyse — it only fetches and organises.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.db_tools import (
    get_stock_prices,
    get_sentiment_summary,
    get_recent_news,
    get_anomaly_alerts,
)


def research_agent_node(state: dict) -> dict:
    """
    LangGraph node function for the Research Agent.

    Reads from state:
        symbol  : the stock to research (set by orchestrator)

    Writes to state:
        price_data       : last 30 days of prices + period change
        sentiment_data   : positive/negative/neutral counts + outlook
        recent_news      : latest 5 headlines with sentiment labels
        anomaly_data     : flagged unusual trading days
        research_complete: True when done
    """
    symbol = state.get("symbol", "").upper().strip()

    if not symbol:
        state["error"] = "No symbol provided to Research Agent."
        return state

    print(f"\n[Research Agent] Gathering data for {symbol} ...")

    # Tool call 1: Stock prices
    price_data = get_stock_prices(symbol, days=30)
    if "error" in price_data:
        state["error"] = price_data["error"]
        return state
    print(f"  Prices fetched: {price_data['days_returned']} days, "
          f"latest close = {price_data['latest_close']} on {price_data['latest_date']}")

    # Tool call 2: Sentiment summary
    sentiment_data = get_sentiment_summary(symbol)
    if "error" not in sentiment_data:
        print(f"  Sentiment: {sentiment_data['outlook']} "
              f"(score={sentiment_data['sentiment_score']})")

    # Tool call 3: Recent news headlines
    news_data = get_recent_news(symbol, limit=5)
    if "error" not in news_data:
        print(f"  News: {len(news_data['articles'])} recent articles fetched")

    # Tool call 4: Anomaly alerts
    anomaly_data = get_anomaly_alerts(symbol)
    print(f"  Anomalies: {anomaly_data['count']} flagged days found")

    # Write everything into shared state
    state["price_data"]        = price_data
    state["sentiment_data"]    = sentiment_data
    state["recent_news"]       = news_data
    state["anomaly_data"]      = anomaly_data
    state["research_complete"] = True

    print(f"[Research Agent] Done. All data collected for {symbol}.")
    return state
