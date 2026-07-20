"""
agents/analysis_agent.py
--------------------------
PART 3 — Analysis Agent (Week 6 — unchanged from Week 5)

No memory changes needed here — the Analysis Agent just runs
ML models. Memory context is used by Research and Report agents.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.ml_tools import get_price_forecast, get_risk_score


def analysis_agent_node(state: dict) -> dict:
    symbol = state.get("symbol", "").upper().strip()

    if not state.get("research_complete"):
        state["error"] = "Analysis Agent requires Research Agent to complete first."
        return state

    print(f"\n[Analysis Agent] Running ML models for {symbol} ...")

    forecast_data = get_price_forecast(symbol)
    if "error" in forecast_data:
        print(f"  WARNING: {forecast_data['error']}")
    else:
        print(f"  LSTM: trend={forecast_data['trend']}, "
              f"5-day change={forecast_data['expected_change_pct']}%")

    risk_data = get_risk_score(symbol)
    if "error" in risk_data:
        print(f"  WARNING: {risk_data['error']}")
    else:
        print(f"  Risk: {risk_data['risk_score']}/100 ({risk_data['risk_level']})")

    state["forecast_data"]     = forecast_data
    state["risk_data"]         = risk_data
    state["analysis_complete"] = True

    print(f"[Analysis Agent] Done.")
    return state
