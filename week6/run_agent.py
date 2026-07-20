"""
run_agent.py
-------------
PART 4 — CLI Runner (Week 6 version)

New commands added:
  memory   : show vector store stats (how many reports stored)
  session  : show current session state
  reset    : clear session memory
  history  : show this session's conversation turns

Everything else works exactly like Week 5.

Usage:
  python run_agent.py                           # interactive mode
  python run_agent.py "Analyse TCS this week"   # single query
"""

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.orchestrator  import run_query
from memory.session_memory import get_session
from memory.vector_store   import get_index_stats
from tools.db_tools        import get_all_symbols


def print_report(final_state: dict):
    """Prints report + quick stats cleanly."""
    print("\n" + "="*60)

    if final_state.get("error"):
        print(f"  ERROR: {final_state['error']}")
        print("="*60)
        return

    symbol = final_state.get("symbol", "")
    report = final_state.get("final_report", "")
    memory = final_state.get("memory_context", [])

    # Show memory indicator
    if memory:
        print(f"  [MEMORY] Used {len(memory)} past report(s) as context")

    print(f"\n  FINSIGHT AI REPORT — {symbol}")
    print("="*60)
    print(report)
    print("\n" + "="*60)

    # Quick stats
    pd_ = final_state.get("price_data", {})
    sd  = final_state.get("sentiment_data", {})
    fd  = final_state.get("forecast_data", {})
    rd  = final_state.get("risk_data", {})
    ad  = final_state.get("anomaly_data", {})

    print("  QUICK STATS")
    print("="*60)
    if "error" not in pd_:
        print(f"  Latest close  : {pd_.get('latest_close')} ({pd_.get('latest_date')})")
        print(f"  30-day change : {pd_.get('period_change_pct')}%")
    if "error" not in sd:
        print(f"  Sentiment     : {sd.get('outlook')} (score={sd.get('sentiment_score')})")
    if "error" not in fd:
        print(f"  LSTM trend    : {fd.get('trend')} ({fd.get('expected_change_pct')}%)")
    if "error" not in rd:
        print(f"  Risk score    : {rd.get('risk_score')}/100 ({rd.get('risk_level')})")
    if ad.get("count", 0) > 0:
        print(f"  Anomalies     : {ad.get('count')} flagged days")
    print("="*60 + "\n")


def handle_command(cmd: str) -> bool:
    """
    Handles special CLI commands. Returns True if handled, False if
    it should be treated as a regular agent query.
    """
    cmd_lower = cmd.lower().strip()

    if cmd_lower in ("quit", "exit", "q"):
        print("Goodbye!")
        sys.exit(0)

    if cmd_lower == "symbols":
        symbols = get_all_symbols()
        print(f"\nTracked stocks: {', '.join(symbols)}\n")
        return True

    if cmd_lower == "memory":
        stats = get_index_stats()
        print(f"\n[Vector Store]")
        print(f"  Reports stored  : {stats.get('total_reports', 0)}")
        print(f"  Symbols covered : {stats.get('symbols_covered', [])}")
        print(f"  Index path      : {stats.get('index_path', 'N/A')}\n")
        return True

    if cmd_lower == "session":
        summary = get_session().summary()
        print(f"\n[Session Memory]")
        print(f"  Total turns     : {summary['total_turns']}")
        print(f"  Current symbol  : {summary['current_symbol']}")
        print(f"  Stocks covered  : {summary['symbols_covered']}")
        print(f"  Session started : {summary['session_start']}\n")
        return True

    if cmd_lower == "history":
        session = get_session()
        if not session.turns:
            print("\nNo conversation history yet.\n")
        else:
            print("\n[Conversation History]")
            for t in session.turns:
                print(f"  Turn {t['turn_number']}: "
                      f"[{t['symbol']}] \"{t['user_question']}\"")
            print()
        return True

    if cmd_lower == "reset":
        get_session().reset()
        print("Session memory cleared.\n")
        return True

    return False   # not a command — treat as agent query


def interactive_mode():
    print("\n" + "#"*60)
    print("  FinSight AI — Week 6 (with Memory)")
    print("  Ask about any tracked stock.")
    print("  Commands: symbols | memory | session | history | reset | quit")
    print("#"*60 + "\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if handle_command(question):
            continue

        # Regular agent query
        final_state = run_query(question)
        print_report(final_state)


def single_query(question: str):
    final_state = run_query(question)
    print_report(final_state)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        single_query(" ".join(sys.argv[1:]))
    else:
        interactive_mode()
