import os,sys
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langgraph.graph import StateGraph, END
from agents.research_agent import research_agent_node
from agents.analysis_agent import analysis_agent_node
from agents.report_agent import report_agent_node
from memory.session_memory import get_session
client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
VALID_SYMBOLS=["RELIANCE.NS","TCS.NS","INFY.NS","WIPRO.NS","HDFCBANK.NS",
    "ICICIBANK.NS","LT.NS","SBIN.NS","BAJFINANCE.NS","HINDUNILVR.NS","AAPL","GOOGL","MSFT","AMZN"]
NAME_TO_SYMBOL={"reliance":"RELIANCE.NS","tcs":"TCS.NS","infosys":"INFY.NS","infy":"INFY.NS",
    "wipro":"WIPRO.NS","hdfc":"HDFCBANK.NS","hdfcbank":"HDFCBANK.NS","icici":"ICICIBANK.NS",
    "icicibank":"ICICIBANK.NS","lt":"LT.NS","larsen":"LT.NS","sbi":"SBIN.NS",
    "bajaj":"BAJFINANCE.NS","bajfinance":"BAJFINANCE.NS","hul":"HINDUNILVR.NS",
    "hindustan":"HINDUNILVR.NS","apple":"AAPL","aapl":"AAPL","google":"GOOGL",
    "alphabet":"GOOGL","microsoft":"MSFT","amazon":"AMZN"}
def extract_symbol(q):
    qu=q.upper(); ql=q.lower().replace(" ","")
    for s in VALID_SYMBOLS:
        if s in qu: return s
    for n,s in NAME_TO_SYMBOL.items():
        if n in ql: return s
    try:
        r=client.chat.completions.create(model="gpt-4o-mini",
            messages=[{"role":"user","content":f"Question: '{q}'\nWhich symbol from: {', '.join(VALID_SYMBOLS)}\nReply ONLY with symbol or NONE."}],
            max_tokens=20,temperature=0)
        e=r.choices[0].message.content.strip().upper()
        if e in VALID_SYMBOLS: return e
    except: pass
    return ""
def orchestrator_node(state):
    q=state.get("user_question",""); session=get_session()
    symbol=extract_symbol(q) or session.resolve_symbol("",q)
    if not symbol:
        state["error"]=f"Could not identify a stock. Try: {', '.join(VALID_SYMBOLS[:5])}..."
        return state
    ctx=session.get_context_for_orchestrator()
    if ctx: state["session_context"]=ctx
    state["symbol"]=symbol
    return state
def should_continue(state): return "end" if state.get("error") else "continue"
def build_graph():
    g=StateGraph(dict)
    g.add_node("orchestrator",orchestrator_node)
    g.add_node("research",research_agent_node)
    g.add_node("analysis",analysis_agent_node)
    g.add_node("report",report_agent_node)
    g.set_entry_point("orchestrator")
    g.add_conditional_edges("orchestrator",should_continue,{"continue":"research","end":END})
    g.add_conditional_edges("research",should_continue,{"continue":"analysis","end":END})
    g.add_conditional_edges("analysis",should_continue,{"continue":"report","end":END})
    g.add_edge("report",END)
    return g.compile()
def run_query(question):
    graph=build_graph()
    state=graph.invoke({"user_question":question})
    if not state.get("error"):
        get_session().add_turn(question,state.get("symbol",""),state.get("final_report","")[:200])
    return state
