import sys,os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.ml_tools import get_price_forecast,get_risk_score
def analysis_agent_node(state):
    symbol=state.get("symbol","").upper().strip()
    if not state.get("research_complete"): state["error"]="Research must complete first."; return state
    state["forecast_data"]=get_price_forecast(symbol)
    state["risk_data"]=get_risk_score(symbol)
    state["analysis_complete"]=True
    return state
