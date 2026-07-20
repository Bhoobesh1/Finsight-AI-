"""
memory/session_memory.py
--------------------------
PART 2 — Session Memory (Short-Term Memory)

Stores conversation history within a single session so the
orchestrator can understand follow-up questions.

Example conversation this enables:
  User : "Analyse TCS"
  Agent: [full TCS report]
  User : "What about their anomalies?"   ← no symbol mentioned
  Agent: [knows it's still TCS, focuses on anomalies]

  User : "Compare with Infosys"
  Agent: [knows TCS was the previous stock, compares both]

The session resets when you restart run_agent.py — it's
in-memory only, no database needed.
"""

from datetime import datetime
from typing   import Optional


class SessionMemory:
    """
    Manages conversation history for a single interactive session.
    One SessionMemory instance lives for the lifetime of run_agent.py.
    """

    def __init__(self):
        self.turns          : list  = []    # full conversation history
        self.current_symbol : str   = ""    # most recently discussed stock
        self.symbol_history : list  = []    # all symbols discussed this session
        self.session_start  : str   = datetime.utcnow().isoformat()

    def add_turn(self, user_question: str, symbol: str, report_summary: str):
        """
        Records one conversation turn after an agent run completes.

        user_question  : what the user asked
        symbol         : which stock was analysed
        report_summary : first 200 chars of the report (for context)
        """
        turn = {
            "turn_number"   : len(self.turns) + 1,
            "timestamp"     : datetime.utcnow().isoformat(),
            "user_question" : user_question,
            "symbol"        : symbol,
            "report_summary": report_summary[:200],
        }
        self.turns.append(turn)

        # Update current symbol and history
        self.current_symbol = symbol
        if symbol not in self.symbol_history:
            self.symbol_history.append(symbol)

    def get_context_for_orchestrator(self) -> str:
        """
        Returns a text summary of recent conversation turns,
        injected into the orchestrator's context so it understands
        what has already been discussed.

        Only returns the last 3 turns to keep context concise.
        """
        if not self.turns:
            return ""

        recent = self.turns[-3:]   # last 3 turns only
        lines  = ["CONVERSATION HISTORY (recent turns):"]

        for t in recent:
            lines.append(
                f"  Turn {t['turn_number']}: "
                f"User asked about {t['symbol']} — \"{t['user_question']}\""
            )

        if self.current_symbol:
            lines.append(f"\nCurrent context stock: {self.current_symbol}")

        return "\n".join(lines)

    def resolve_symbol(self, extracted_symbol: str,
                        user_question: str) -> str:
        """
        If the orchestrator couldn't extract a symbol from the question,
        try to infer it from session context.

        Examples:
          "What about their risk?" → use current_symbol
          "Compare with Infosys"   → keep Infosys (already extracted)
          "Tell me more"           → use current_symbol
        """
        if extracted_symbol:
            return extracted_symbol   # orchestrator already found it

        if not self.current_symbol:
            return ""   # no context to fall back on

        # Follow-up phrases that strongly suggest continuing same stock
        followup_phrases = [
            "what about", "tell me more", "explain", "more details",
            "their", "its", "same stock", "that stock", "this stock",
            "any anomalies", "what is the risk", "forecast", "sentiment",
        ]

        q_lower = user_question.lower()
        for phrase in followup_phrases:
            if phrase in q_lower:
                print(f"[SessionMemory] Follow-up detected. "
                      f"Using current symbol: {self.current_symbol}")
                return self.current_symbol

        return ""

    def get_previous_report_for_symbol(self, symbol: str) -> Optional[str]:
        """
        Returns the most recent report summary for a symbol
        if it was already discussed this session.
        """
        for turn in reversed(self.turns):
            if turn["symbol"] == symbol:
                return turn["report_summary"]
        return None

    def summary(self) -> dict:
        """Returns a summary of the current session state."""
        return {
            "total_turns"    : len(self.turns),
            "current_symbol" : self.current_symbol,
            "symbols_covered": self.symbol_history,
            "session_start"  : self.session_start,
        }

    def reset(self):
        """Clears all session memory — called when user types 'reset'."""
        self.__init__()
        print("[SessionMemory] Session cleared.")


# Global singleton — one session per run_agent.py execution
_session = SessionMemory()

def get_session() -> SessionMemory:
    """Returns the global session memory instance."""
    return _session


if __name__ == "__main__":
    mem = SessionMemory()

    # Simulate a conversation
    mem.add_turn("Analyse TCS", "TCS.NS", "TCS shows positive sentiment with risk 62/100")
    mem.add_turn("What about Infosys?", "INFY.NS", "Infosys slightly negative, risk 55/100")

    print("Context for orchestrator:")
    print(mem.get_context_for_orchestrator())

    print("\nResolve 'What about their risk?' (no symbol):")
    print(mem.resolve_symbol("", "What about their risk?"))

    print("\nSession summary:")
    print(mem.summary())
