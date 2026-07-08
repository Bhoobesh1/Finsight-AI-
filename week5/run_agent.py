"""
run_agent.py
-------------
PART 4 — CLI Runner

Run this to talk to FinSight AI's multi-agent system.

Two ways to use it:

  1. Single question:
       python run_agent.py "Should I invest in TCS this week?"

  2. Interactive mode (keeps asking for questions):
       python run_agent.py

Example questions you can ask:
  - "Analyse Infosys stock"
  - "What is the risk level of Wipro?"
  - "Is Reliance a good investment right now?"
  - "Give me a report on MSFT"
  - "What happened with TCS recently?"
  - "Should I buy or avoid HDFC Bank?"
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.orchestrator import run_query


def print_report(final_state: dict):
    """Prints the final report or error message cleanly."""
    print("\n" + "="*55)

    if final_state.get("error"):
        print(f"  ERROR: {final_state['error']}")
        print("="*55)
        return

    symbol = final_state.get("symbol", "")
    report = final_state.get("final_report", "")

    if report:
        print(f"  FINSIGHT AI REPORT — {symbol}")
        print("="*55)
        print(report)
    else:
        print("  No report was generated.")

    print("\n" + "="*55)

    # Quick stats summary
    pd_ = final_state.get("price_data", {})
    sd  = final_state.get("sentiment_data", {})
    fd  = final_state.get("forecast_data", {})
    rd  = final_state.get("risk_data", {})
    ad  = final_state.get("anomaly_data", {})

    print("  QUICK STATS")
    print("="*55)
    if "error" not in pd_:
        print(f"  Latest close     : {pd_.get('latest_close')} ({pd_.get('latest_date')})")
        print(f"  30-day change    : {pd_.get('period_change_pct')}%")
    if "error" not in sd:
        print(f"  Sentiment        : {sd.get('outlook')} (score={sd.get('sentiment_score')})")
    if "error" not in fd:
        print(f"  LSTM trend       : {fd.get('trend')} ({fd.get('expected_change_pct')}%)")
    if "error" not in rd:
        print(f"  Risk score       : {rd.get('risk_score')}/100 ({rd.get('risk_level')})")
    if ad.get("count", 0) > 0:
        print(f"  Anomalies        : {ad.get('count')} unusual trading days")
    print("="*55 + "\n")


def single_query(question: str):
    """Run one question and exit."""
    final_state = run_query(question)
    print_report(final_state)


def interactive_mode():
    """Keep asking for questions until the user types 'quit'."""
    print("\n" + "#"*55)
    print("  FinSight AI — Interactive Mode")
    print("  Type a question about any tracked stock.")
    print("  Type 'quit' to exit.")
    print("  Type 'symbols' to see all tracked stocks.")
    print("#"*55 + "\n")

    from tools.db_tools import get_all_symbols
    symbols = get_all_symbols()

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if question.lower() == "symbols":
            print(f"\nTracked stocks: {', '.join(symbols)}\n")
            continue

        final_state = run_query(question)
        print_report(final_state)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Single question passed as command-line argument
        question = " ".join(sys.argv[1:])
        single_query(question)
    else:
        # No argument — launch interactive mode
        interactive_mode()
