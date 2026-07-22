import sys,os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.db_tools import get_stock_prices,get_sentiment_summary,get_recent_news,get_anomaly_alerts
from memory.vector_store import search_similar_reports
def research_agent_node(state):
    symbol=state.get("symbol","").upper().strip()
    if not symbol: state["error"]="No symbol provided."; return state
    past=search_similar_reports(f"{symbol} stock analysis",symbol=symbol,top_k=2)
    state["memory_context"]=past
    pd=get_stock_prices(symbol,days=90)
    if "error" in pd: state["error"]=pd["error"]; return state
    state["price_data"]=pd; state["sentiment_data"]=get_sentiment_summary(symbol)
    state["recent_news"]=get_recent_news(symbol,limit=5)
    state["anomaly_data"]=get_anomaly_alerts(symbol)
    state["research_complete"]=True
    return state
