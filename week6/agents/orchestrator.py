"""
agents/orchestrator.py
------------------------
PART 3 — Orchestrator Agent (Week 6 version)

Two memory upgrades over Week 5:
  1. Uses SessionMemory to understand follow-up questions
  2. Injects conversation history into context for better symbol resolution

LangGraph flow (same structure, richer context):
  [START] → [orchestrator] → [research] → [analysis] → [report] → [END]
"""

import os, sys
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph        import StateGraph, END
from agents.research_agent  import research_agent_node
from agents.analysis_agent  import analysis_agent_node
from agents.report_agent    import report_agent_node
from memory.session_memory  import get_session

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

VALID_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "LT.NS", "SBIN.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
    "AAPL", "GOOGL", "MSFT", "AMZN",
]

NAME_TO_SYMBOL = {
    "reliance": "RELIANCE.NS", "tcs": "TCS.NS", "infosys": "INFY.NS",
    "infy": "INFY.NS", "wipro": "WIPRO.NS", "hdfc": "HDFCBANK.NS",
    "hdfcbank": "HDFCBANK.NS", "icici": "ICICIBANK.NS", "icicibank": "ICICIBANK.NS",
    "lt": "LT.NS", "larsen": "LT.NS", "sbi": "SBIN.NS", "statebank": "SBIN.NS",
    "bajaj": "BAJFINANCE.NS", "bajfinance": "BAJFINANCE.NS",
    "hul": "HINDUNILVR.NS", "hindustan": "HINDUNILVR.NS",
    "apple": "AAPL", "aapl": "AAPL", "google": "GOOGL",
    "alphabet": "GOOGL", "microsoft": "MSFT", "amazon": "AMZN",
}


def extract_symbol(question: str) -> str:
    """Extracts stock symbol from question using direct match → name map → GPT fallback."""
    q_upper = question.upper()
    q_lower = question.lower().replace(" ", "")

    for symbol in VALID_SYMBOLS:
        if symbol in q_upper:
            return symbol

    for name, symbol in NAME_TO_SYMBOL.items():
        if name in q_lower:
            return symbol

    try:
        response = client.chat.completions.create(
            model    = "gpt-4o-mini",
            messages = [{"role": "user", "content":
                         f"Question: '{question}'\n"
                         f"Which symbol from this list? {', '.join(VALID_SYMBOLS)}\n"
                         f"Reply with ONLY the symbol or 'NONE'."}],
            max_tokens=20, temperature=0,
        )
        extracted = response.choices[0].message.content.strip().upper()
        if extracted in VALID_SYMBOLS:
            return extracted
    except Exception:
        pass

    return ""


def orchestrator_node(state: dict) -> dict:
    """
    Orchestrator node — now uses SessionMemory for follow-up resolution.
    """
    question = state.get("user_question", "")
    session  = get_session()

    print(f"\n[Orchestrator] Question: '{question}'")

    # Step 1: Try to extract symbol directly
    symbol = extract_symbol(question)

    # Step 2: If not found, try session memory (follow-up detection)
    if not symbol:
        symbol = session.resolve_symbol("", question)

    if not symbol:
        state["error"] = (
            f"Could not identify a stock from your question.\n"
            f"Please mention a stock name. Available: {', '.join(VALID_SYMBOLS)}\n"
            f"You can also type 'symbols' to see all options."
        )
        return state

    # Step 3: Inject conversation history into state
    session_context = session.get_context_for_orchestrator()
    if session_context:
        state["session_context"] = session_context
        print(f"  [Memory] Session context injected ({len(session.turns)} prior turns)")

    state["symbol"] = symbol
    state["plan"]   = (
        f"1. Research Agent: fetch prices, sentiment, news, anomalies for {symbol}\n"
        f"2. Analysis Agent: run LSTM forecast + risk scorer\n"
        f"3. Report Agent: write report (with memory context if available)"
    )

    print(f"[Orchestrator] Symbol: {symbol}")
    return state


def should_continue(state: dict) -> str:
    return "end" if state.get("error") else "continue"


def build_graph() -> StateGraph:
    """Builds and compiles the Week 6 LangGraph pipeline."""
    graph = StateGraph(dict)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("research",     research_agent_node)
    graph.add_node("analysis",     analysis_agent_node)
    graph.add_node("report",       report_agent_node)
    graph.set_entry_point("orchestrator")
    graph.add_conditional_edges("orchestrator", should_continue,
                                {"continue": "research", "end": END})
    graph.add_conditional_edges("research", should_continue,
                                {"continue": "analysis", "end": END})
    graph.add_conditional_edges("analysis", should_continue,
                                {"continue": "report", "end": END})
    graph.add_edge("report", END)
    return graph.compile()


def run_query(question: str) -> dict:
    """Runs the full agent pipeline for one question."""
    graph         = build_graph()
    initial_state = {"user_question": question}
    final_state   = graph.invoke(initial_state)

    # Save turn to session memory
    if not final_state.get("error"):
        session = get_session()
        report  = final_state.get("final_report", "")
        session.add_turn(
            user_question  = question,
            symbol         = final_state.get("symbol", ""),
            report_summary = report[:200],
        )

    return final_state
