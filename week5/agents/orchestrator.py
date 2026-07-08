"""
agents/orchestrator.py
------------------------
PART 3 — Orchestrator Agent + LangGraph Graph

The Orchestrator is the brain of the whole system.
It receives the user's question, extracts the stock symbol,
decides which agents to run and in what order, and returns
the final report to the user.

LangGraph models the agent pipeline as a directed graph:

  [START]
     │
     ▼
 [orchestrator_node]   ← parses question, sets symbol in state
     │
     ▼
 [research_node]       ← queries DB for prices, sentiment, news, anomalies
     │
     ▼
 [analysis_node]       ← runs LSTM forecast + risk scorer
     │
     ▼
 [report_node]         ← GPT-4o writes the investment report
     │
     ▼
  [END]

The "state" is a shared dict that flows through all nodes.
Each agent reads from it and adds its results to it.
"""

import re
import os
import sys
from openai import OpenAI
from dotenv  import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph      import StateGraph, END
from agents.research_agent import research_agent_node
from agents.analysis_agent import analysis_agent_node
from agents.report_agent   import report_agent_node
from tools.db_tools        import get_all_symbols

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# All valid symbols in the database
VALID_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "LT.NS", "SBIN.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
    "AAPL", "GOOGL", "MSFT", "AMZN",
]

# Friendly name → symbol mapping (so user can type "infosys" or "tcs")
NAME_TO_SYMBOL = {
    "reliance"   : "RELIANCE.NS",
    "tcs"        : "TCS.NS",
    "infosys"    : "INFY.NS",
    "infy"       : "INFY.NS",
    "wipro"      : "WIPRO.NS",
    "hdfc"       : "HDFCBANK.NS",
    "hdfcbank"   : "HDFCBANK.NS",
    "icici"      : "ICICIBANK.NS",
    "icicibank"  : "ICICIBANK.NS",
    "lt"         : "LT.NS",
    "larsen"     : "LT.NS",
    "sbi"        : "SBIN.NS",
    "statebank"  : "SBIN.NS",
    "bajaj"      : "BAJFINANCE.NS",
    "bajfinance" : "BAJFINANCE.NS",
    "hul"        : "HINDUNILVR.NS",
    "hindustan"  : "HINDUNILVR.NS",
    "apple"      : "AAPL",
    "aapl"       : "AAPL",
    "google"     : "GOOGL",
    "alphabet"   : "GOOGL",
    "microsoft"  : "MSFT",
    "amazon"     : "AMZN",
}


def extract_symbol(question: str) -> str:
    """
    Extracts a stock symbol from the user's natural language question.

    Strategy:
      1. Check if any valid symbol appears literally in the question
      2. Check if any friendly company name appears
      3. Ask GPT-4o to extract it (fallback)
    """
    question_upper = question.upper()
    question_lower = question.lower().replace(" ", "")

    # Direct symbol match
    for symbol in VALID_SYMBOLS:
        if symbol in question_upper:
            return symbol

    # Friendly name match
    for name, symbol in NAME_TO_SYMBOL.items():
        if name in question_lower:
            return symbol

    # GPT-4o fallback — ask it to identify the company
    try:
        symbols_list = ", ".join(VALID_SYMBOLS)
        response = client.chat.completions.create(
            model    = "gpt-4o-mini",
            messages = [{
                "role": "user",
                "content": (
                    f"From this question: '{question}'\n"
                    f"Which stock symbol from this list is being asked about?\n"
                    f"List: {symbols_list}\n"
                    f"Reply with ONLY the symbol (e.g. INFY.NS) or 'NONE' if not found."
                )
            }],
            max_tokens  = 20,
            temperature = 0,
        )
        extracted = response.choices[0].message.content.strip().upper()
        if extracted in VALID_SYMBOLS:
            return extracted
    except Exception:
        pass

    return ""


def orchestrator_node(state: dict) -> dict:
    """
    LangGraph node for the Orchestrator.

    Reads from state:
        user_question : the raw question from the user

    Writes to state:
        symbol        : extracted stock symbol
        plan          : what agents will do (for transparency)
    """
    question = state.get("user_question", "")
    print(f"\n[Orchestrator] Received question: '{question}'")

    symbol = extract_symbol(question)

    if not symbol:
        state["error"] = (
            f"Could not identify a stock from your question.\n"
            f"Please mention a specific stock. Available: {', '.join(VALID_SYMBOLS)}"
        )
        return state

    state["symbol"] = symbol
    state["plan"]   = (
        f"1. Research Agent will fetch prices, sentiment, news, and anomalies for {symbol}\n"
        f"2. Analysis Agent will run LSTM forecast and risk scorer\n"
        f"3. Report Agent will write the investment report"
    )

    print(f"[Orchestrator] Symbol identified: {symbol}")
    print(f"[Orchestrator] Plan:\n{state['plan']}")
    return state


def should_continue(state: dict) -> str:
    """
    LangGraph conditional edge — if any agent set an error,
    skip straight to END instead of running the next agent.
    """
    if state.get("error"):
        return "end"
    return "continue"


def build_graph() -> StateGraph:
    """
    Builds and compiles the LangGraph agent pipeline.

    Returns a compiled graph that can be invoked with:
        graph.invoke({"user_question": "..."})
    """
    graph = StateGraph(dict)

    # Add all agent nodes
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("research",     research_agent_node)
    graph.add_node("analysis",     analysis_agent_node)
    graph.add_node("report",       report_agent_node)

    # Entry point
    graph.set_entry_point("orchestrator")

    # Edges with error checking at each step
    graph.add_conditional_edges(
        "orchestrator",
        should_continue,
        {"continue": "research", "end": END}
    )
    graph.add_conditional_edges(
        "research",
        should_continue,
        {"continue": "analysis", "end": END}
    )
    graph.add_conditional_edges(
        "analysis",
        should_continue,
        {"continue": "report", "end": END}
    )
    graph.add_edge("report", END)

    return graph.compile()


def run_query(question: str) -> dict:
    """
    Main entry point — takes a natural language question and
    runs the full agent pipeline.

    Returns the complete state dict including the final report.
    """
    graph = build_graph()

    print("\n" + "="*55)
    print(f"  FinSight AI — Multi-Agent System")
    print("="*55)

    initial_state = {"user_question": question}
    final_state   = graph.invoke(initial_state)

    return final_state
