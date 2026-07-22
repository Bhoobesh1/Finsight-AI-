from datetime import datetime
from typing import Optional

class SessionMemory:
    def __init__(self):
        self.turns=[]; self.current_symbol=""; self.symbol_history=[]
        self.session_start=datetime.utcnow().isoformat()
    def add_turn(self, user_question, symbol, report_summary):
        self.turns.append({"turn_number":len(self.turns)+1,
            "timestamp":datetime.utcnow().isoformat(),
            "user_question":user_question,"symbol":symbol,
            "report_summary":report_summary[:200]})
        self.current_symbol=symbol
        if symbol not in self.symbol_history: self.symbol_history.append(symbol)
    def get_context_for_orchestrator(self):
        if not self.turns: return ""
        lines=["CONVERSATION HISTORY:"]
        for t in self.turns[-3:]:
            lines.append(f"  Turn {t['turn_number']}: {t['symbol']} — \"{t['user_question']}\"")
        if self.current_symbol: lines.append(f"Current stock: {self.current_symbol}")
        return "\n".join(lines)
    def resolve_symbol(self, extracted, question):
        if extracted: return extracted
        if not self.current_symbol: return ""
        phrases=["what about","tell me more","explain","more details","their","its",
                 "same stock","that stock","this stock","any anomalies","risk","forecast","sentiment"]
        q=question.lower()
        for p in phrases:
            if p in q:
                return self.current_symbol
        return ""
    def summary(self):
        return {"total_turns":len(self.turns),"current_symbol":self.current_symbol,
                "symbols_covered":self.symbol_history,"session_start":self.session_start}
    def reset(self): self.__init__()

_session=SessionMemory()
def get_session(): return _session
