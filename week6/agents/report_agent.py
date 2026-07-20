"""
agents/report_agent.py
------------------------
PART 3 — Report Agent (Week 6 version)

Same as Week 5 but now:
  1. Injects past reports from FAISS into the GPT-4o prompt
     so it can reference trends ("last week TCS was also bearish...")
  2. After writing the report, stores it in FAISS for future queries
"""

import os, sys
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memory.vector_store import store_report

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _build_context_prompt(state: dict) -> str:
    symbol = state.get("symbol", "UNKNOWN")
    lines  = [f"Stock: {symbol}", ""]

    pd = state.get("price_data", {})
    if "error" not in pd:
        lines += [f"PRICE DATA (last {pd.get('days_returned',0)} days):",
                  f"  Latest close : {pd.get('latest_close')} on {pd.get('latest_date')}",
                  f"  Period change: {pd.get('period_change_pct')}%", ""]

    sd = state.get("sentiment_data", {})
    if "error" not in sd:
        lines += [f"SENTIMENT ({sd.get('total_articles')} articles):",
                  f"  Positive:{sd.get('positive')}  Negative:{sd.get('negative')}  Neutral:{sd.get('neutral')}",
                  f"  Outlook: {sd.get('outlook')}  Score: {sd.get('sentiment_score')}", ""]

    nd = state.get("recent_news", {})
    if "error" not in nd and nd.get("articles"):
        lines.append("RECENT NEWS:")
        for a in nd["articles"][:5]:
            lines.append(f"  [{a['sentiment'].upper()}] {a['title'][:80]}")
        lines.append("")

    ad = state.get("anomaly_data", {})
    if ad.get("count", 0) > 0:
        me = ad.get("most_extreme", {})
        lines += [f"ANOMALIES: {ad['count']} unusual days detected",
                  f"  Most extreme: {me.get('date')}  "
                  f"return={me.get('daily_return'):+.2f}%  z={me.get('zscore'):+.2f}σ", ""]

    fd = state.get("forecast_data", {})
    if "error" not in fd:
        lines += [f"LSTM FORECAST (next 5 days):",
                  f"  Trend: {fd.get('trend')}  Expected change: {fd.get('expected_change_pct')}%",
                  f"  Day1:{fd.get('predicted_day1')}  Day2:{fd.get('predicted_day2')}  "
                  f"Day3:{fd.get('predicted_day3')}  Day4:{fd.get('predicted_day4')}  "
                  f"Day5:{fd.get('predicted_day5')}", ""]

    rd = state.get("risk_data", {})
    if "error" not in rd:
        lines += [f"RISK: {rd.get('risk_score')}/100 ({rd.get('risk_level')})",
                  f"  Top factor: {rd.get('top_risk_factor')}", ""]

    # ── NEW: inject past reports from FAISS memory ────────────────────────────
    past_reports = state.get("memory_context", [])
    if past_reports:
        lines.append("PAST ANALYSES (from memory — reference for trends):")
        for i, r in enumerate(past_reports, 1):
            lines.append(f"  Past report {i} ({r.get('stored_at','')[:10]}):")
            lines.append(f"  {r.get('report_full','')[:400]}")
            lines.append("")

    return "\n".join(lines)


def report_agent_node(state: dict) -> dict:
    symbol        = state.get("symbol", "UNKNOWN")
    user_question = state.get("user_question", f"Analyse {symbol}")

    if not state.get("analysis_complete"):
        state["error"] = "Report Agent requires Analysis Agent to complete first."
        return state

    print(f"\n[Report Agent] Writing report for {symbol} ...")

    past_reports = state.get("memory_context", [])
    has_memory   = len(past_reports) > 0

    context = _build_context_prompt(state)

    system_prompt = """You are FinSight AI, a professional financial analyst.
You receive structured stock data and past analyses, and write a clear investment report.

Always include:
1. Executive Summary (2-3 sentences)
2. Price Analysis (recent trend + LSTM forecast)
3. News Sentiment Analysis
4. Risk Assessment (score + key factors)
5. Key Events (anomalies)
6. Investment Outlook (balanced view)
""" + ("""
Since past analyses are provided, note any changes in trend,
sentiment, or risk compared to previous reports.
""" if has_memory else "") + """
Use actual numbers. Be balanced. Keep sections concise (3-5 lines).
End with: "This report is for informational purposes only and is not financial advice."
Format with ## headers in markdown.
"""

    user_prompt = f"User question: {user_question}\n\nData:\n{context}"

    try:
        response = client.chat.completions.create(
            model       = "gpt-4o-mini",
            messages    = [{"role": "system", "content": system_prompt},
                           {"role": "user",   "content": user_prompt}],
            temperature = 0.3,
            max_tokens  = 900,
        )
        report = response.choices[0].message.content
        print(f"  Report written via GPT-4o-mini ({len(report)} chars)")

    except Exception as e:
        print(f"  WARNING: OpenAI API failed ({e}) — using template fallback")
        report = _template_report(state)

    state["final_report"]    = report
    state["report_complete"] = True

    # ── NEW: Store report in FAISS for future queries ─────────────────────────
    stored = store_report(symbol, report)
    if stored:
        print(f"  [Memory] Report stored in FAISS vector index")

    return state


def _template_report(state: dict) -> str:
    """Fallback template when OpenAI API is unavailable."""
    symbol = state.get("symbol", "UNKNOWN")
    pd_    = state.get("price_data", {})
    sd     = state.get("sentiment_data", {})
    fd     = state.get("forecast_data", {})
    rd     = state.get("risk_data", {})
    ad     = state.get("anomaly_data", {})

    lines = [f"# FinSight AI — {symbol} Investment Analysis\n"]
    if "error" not in pd_:
        lines += [f"## Price Analysis",
                  f"Latest close: **{pd_.get('latest_close')}** ({pd_.get('latest_date')})",
                  f"30-day change: **{pd_.get('period_change_pct')}%**\n"]
    if "error" not in sd:
        lines += [f"## News Sentiment",
                  f"Outlook: **{sd.get('outlook')}** (score: {sd.get('sentiment_score')})\n"]
    if "error" not in fd:
        lines += [f"## LSTM Forecast",
                  f"Trend: **{fd.get('trend')}**  Expected 5-day change: {fd.get('expected_change_pct')}%\n"]
    if "error" not in rd:
        lines += [f"## Risk Assessment",
                  f"Score: **{rd.get('risk_score')}/100** ({rd.get('risk_level')})\n"]
    if ad.get("count", 0) > 0:
        me = ad.get("most_extreme", {})
        lines += [f"## Key Events",
                  f"{ad['count']} anomalous days. Most extreme: "
                  f"{me.get('date')} ({me.get('daily_return'):+.2f}%)\n"]
    lines += ["---",
              "*This report is for informational purposes only and is not financial advice.*"]
    return "\n".join(lines)
