"""
agents/analysis_agent.py
--------------------------
PART 2 — Analysis Agent

This agent's job: run ML models on the data the Research Agent collected.
It calls ml_tools functions and adds structured analytical results
to the shared state for the Report Agent to use.

The Analysis Agent does NOT write summaries — it only runs numbers.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.ml_tools import get_price_forecast, get_risk_score


def analysis_agent_node(state: dict) -> dict:
    """
    LangGraph node function for the Analysis Agent.

    Reads from state:
        symbol           : the stock to analyse
        research_complete: must be True before this runs

    Writes to state:
        forecast_data    : 5-day LSTM price prediction
        risk_data        : XGBoost risk score + SHAP explanation
        analysis_complete: True when done
    """
    symbol = state.get("symbol", "").upper().strip()

    if not state.get("research_complete"):
        state["error"] = "Analysis Agent requires Research Agent to complete first."
        return state

    print(f"\n[Analysis Agent] Running ML models for {symbol} ...")

    # Tool call 1: LSTM price forecast
    forecast_data = get_price_forecast(symbol)
    if "error" in forecast_data:
        print(f"  WARNING: {forecast_data['error']}")
        forecast_data = {"error": forecast_data["error"]}
    else:
        print(f"  LSTM forecast: trend={forecast_data['trend']}, "
              f"5-day change={forecast_data['expected_change_pct']}%")

    # Tool call 2: Risk score + SHAP
    risk_data = get_risk_score(symbol)
    if "error" in risk_data:
        print(f"  WARNING: {risk_data['error']}")
        risk_data = {"error": risk_data["error"]}
    else:
        print(f"  Risk score: {risk_data['risk_score']}/100 "
              f"({risk_data['risk_level']}) — "
              f"top factor: {risk_data['top_risk_factor']}")

    state["forecast_data"]     = forecast_data
    state["risk_data"]         = risk_data
    state["analysis_complete"] = True

    print(f"[Analysis Agent] Done. ML analysis complete for {symbol}.")
    return state
