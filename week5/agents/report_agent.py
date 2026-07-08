"""
agents/report_agent.py
------------------------
PART 2 — Report Agent

This agent's job: take everything collected by Research + Analysis agents
and write a clean, structured investment report using GPT-4o.

The Report Agent is the only agent that calls the OpenAI API.
All other agents just query the database or run local ML models.
"""

import os
import sys
from openai import OpenAI
from dotenv  import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _build_context_prompt(state: dict) -> str:
    """
    Converts the shared state dict into a structured text prompt
    that GPT-4o can read and turn into a report.
    """
    symbol = state.get("symbol", "UNKNOWN")
    lines  = [f"Stock: {symbol}", ""]

    # Price data
    pd = state.get("price_data", {})
    if "error" not in pd:
        lines.append(f"PRICE DATA (last {pd.get('days_returned',0)} days):")
        lines.append(f"  Latest close : {pd.get('latest_close')} on {pd.get('latest_date')}")
        lines.append(f"  Period change: {pd.get('period_change_pct')}%")
        lines.append("")

    # Sentiment
    sd = state.get("sentiment_data", {})
    if "error" not in sd:
        lines.append(f"SENTIMENT ({sd.get('total_articles')} articles scored by FinBERT):")
        lines.append(f"  Positive: {sd.get('positive')}  "
                     f"Negative: {sd.get('negative')}  "
                     f"Neutral: {sd.get('neutral')}")
        lines.append(f"  Overall outlook : {sd.get('outlook')}")
        lines.append(f"  Sentiment score : {sd.get('sentiment_score')} (-1 to +1)")
        lines.append("")

    # Recent news
    nd = state.get("recent_news", {})
    if "error" not in nd and nd.get("articles"):
        lines.append("RECENT NEWS HEADLINES:")
        for a in nd["articles"][:5]:
            lines.append(f"  [{a['sentiment'].upper()}] {a['title'][:80]}")
        lines.append("")

    # Anomalies
    ad = state.get("anomaly_data", {})
    if ad.get("count", 0) > 0:
        lines.append(f"ANOMALIES DETECTED: {ad['count']} unusual trading days")
        me = ad.get("most_extreme", {})
        if me:
            lines.append(f"  Most extreme: {me.get('date')}  "
                         f"return={me.get('daily_return'):+.2f}%  "
                         f"z-score={me.get('zscore'):+.2f}σ")
        lines.append("")

    # LSTM forecast
    fd = state.get("forecast_data", {})
    if "error" not in fd:
        lines.append(f"LSTM PRICE FORECAST (next 5 trading days):")
        lines.append(f"  Trend: {fd.get('trend')}  "
                     f"Expected 5-day change: {fd.get('expected_change_pct')}%")
        for i in range(1, 6):
            lines.append(f"  Day {i}: {fd.get(f'predicted_day{i}')}")
        lines.append("")

    # Risk score
    rd = state.get("risk_data", {})
    if "error" not in rd:
        lines.append(f"RISK ASSESSMENT (XGBoost + SHAP):")
        lines.append(f"  Risk score : {rd.get('risk_score')}/100  "
                     f"Level: {rd.get('risk_level')}")
        lines.append(f"  Top factor : {rd.get('top_risk_factor')}")
        lines.append("")

    return "\n".join(lines)


def report_agent_node(state: dict) -> dict:
    """
    LangGraph node function for the Report Agent.

    Reads from state:
        symbol             : the stock
        analysis_complete  : must be True
        user_question      : original question from the user
        + all data from Research and Analysis agents

    Writes to state:
        final_report : the full markdown investment report
        report_complete: True
    """
    symbol        = state.get("symbol", "UNKNOWN")
    user_question = state.get("user_question", f"Analyse {symbol}")

    if not state.get("analysis_complete"):
        state["error"] = "Report Agent requires Analysis Agent to complete first."
        return state

    print(f"\n[Report Agent] Writing investment report for {symbol} ...")

    # Build the data context from all previous agent outputs
    context = _build_context_prompt(state)

    system_prompt = """You are FinSight AI, a professional financial analyst assistant.
You receive structured data about a stock (prices, sentiment, news, ML forecasts, risk scores)
and write a clear, balanced investment analysis report.

Your report must always include these sections:
1. Executive Summary (2-3 sentences)
2. Price Analysis (recent trend + LSTM forecast)
3. News Sentiment Analysis (what the market is saying)
4. Risk Assessment (score explanation + key risk factors)
5. Key Events (anomalies detected)
6. Investment Outlook (balanced, not financial advice)

Rules:
- Be specific — use actual numbers from the data
- Be balanced — mention both positives and risks
- Keep each section concise (3-5 lines)
- End with: "This report is for informational purposes only and is not financial advice."
- Format as clean markdown with ## headers
"""

    user_prompt = f"""User question: {user_question}

Here is the data collected for {symbol}:

{context}

Write a professional investment analysis report based on this data."""

    try:
        response = client.chat.completions.create(
            model      = "gpt-4o-mini",   # cheaper for dev; switch to gpt-4o for demos
            messages   = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature= 0.3,   # lower = more factual, less creative
            max_tokens = 800,
        )
        report = response.choices[0].message.content

    except Exception as e:
        # Fallback: generate a basic report without the LLM if API fails
        print(f"  WARNING: OpenAI API call failed: {e}")
        print(f"  Falling back to template report ...")
        report = _template_report(state)

    state["final_report"]    = report
    state["report_complete"] = True

    print(f"[Report Agent] Report written ({len(report)} chars).")
    return state


def _template_report(state: dict) -> str:
    """
    Fallback report template used when the OpenAI API is unavailable.
    Produces a structured report from state data without an LLM.
    """
    symbol = state.get("symbol", "UNKNOWN")
    pd_    = state.get("price_data", {})
    sd     = state.get("sentiment_data", {})
    fd     = state.get("forecast_data", {})
    rd     = state.get("risk_data", {})
    ad     = state.get("anomaly_data", {})

    sections = [f"# FinSight AI — {symbol} Investment Analysis\n"]

    # Price
    if "error" not in pd_:
        sections.append(f"## Price Analysis")
        sections.append(f"Latest close: **{pd_.get('latest_close')}** on {pd_.get('latest_date')}")
        sections.append(f"30-day change: **{pd_.get('period_change_pct')}%**\n")

    # Sentiment
    if "error" not in sd:
        sections.append(f"## News Sentiment")
        sections.append(f"Overall outlook: **{sd.get('outlook')}** "
                        f"(score: {sd.get('sentiment_score')}/1.0)")
        sections.append(f"{sd.get('positive')} positive, {sd.get('negative')} negative, "
                        f"{sd.get('neutral')} neutral articles\n")

    # Forecast
    if "error" not in fd:
        sections.append(f"## LSTM Price Forecast")
        sections.append(f"Trend: **{fd.get('trend')}** — "
                        f"Expected 5-day change: {fd.get('expected_change_pct')}%\n")

    # Risk
    if "error" not in rd:
        sections.append(f"## Risk Assessment")
        sections.append(f"Risk score: **{rd.get('risk_score')}/100** ({rd.get('risk_level')})")
        sections.append(f"Primary risk factor: {rd.get('top_risk_factor')}\n")

    # Anomalies
    if ad.get("count", 0) > 0:
        sections.append(f"## Key Events")
        sections.append(f"{ad['count']} unusual trading days detected.")
        me = ad.get("most_extreme", {})
        if me:
            sections.append(f"Most extreme: {me.get('date')} "
                            f"({me.get('daily_return'):+.2f}%)\n")

    sections.append("---")
    sections.append("*This report is for informational purposes only "
                    "and is not financial advice.*")

    return "\n".join(sections)
