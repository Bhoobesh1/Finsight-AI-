import os,sys
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memory.vector_store import store_report
client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def _build_context(state):
    s=state.get("symbol",""); lines=[f"Stock: {s}",""]
    pd=state.get("price_data",{})
    if "error" not in pd:
        lines+=[f"PRICE: latest={pd.get('latest_close')} on {pd.get('latest_date')}, 30d change={pd.get('period_change_pct')}%",""]
    sd=state.get("sentiment_data",{})
    if "error" not in sd:
        lines+=[f"SENTIMENT: {sd.get('outlook')} (score={sd.get('sentiment_score')}), pos={sd.get('positive')},neg={sd.get('negative')},neu={sd.get('neutral')}",""]
    nd=state.get("recent_news",{})
    if "error" not in nd and nd.get("articles"):
        lines.append("NEWS:")
        for a in nd["articles"][:5]: lines.append(f"  [{a['sentiment'].upper()}] {a['title'][:80]}")
        lines.append("")
    ad=state.get("anomaly_data",{})
    if ad.get("count",0)>0:
        me=ad.get("most_extreme",{})
        lines+=[f"ANOMALIES: {ad['count']} unusual days, most extreme={me.get('date')} {me.get('daily_return'):+.2f}%",""]
    fd=state.get("forecast_data",{})
    if "error" not in fd:
        lines+=[f"LSTM FORECAST: trend={fd.get('trend')}, 5d change={fd.get('expected_change_pct')}%",
                f"  D1={fd.get('predicted_day1')} D2={fd.get('predicted_day2')} D3={fd.get('predicted_day3')} D4={fd.get('predicted_day4')} D5={fd.get('predicted_day5')}",""]
    rd=state.get("risk_data",{})
    if "error" not in rd:
        lines+=[f"RISK: {rd.get('risk_score')}/100 ({rd.get('risk_level')}), top factor={rd.get('top_risk_factor')}",""]
    for i,r in enumerate(state.get("memory_context",[]),1):
        lines+=[f"PAST REPORT {i} ({r.get('stored_at','')[:10]}):",r.get("report_full","")[:400],""]
    return "\n".join(lines)

def report_agent_node(state):
    symbol=state.get("symbol","UNKNOWN"); q=state.get("user_question",f"Analyse {symbol}")
    if not state.get("analysis_complete"): state["error"]="Analysis must complete first."; return state
    context=_build_context(state)
    sys_prompt="""You are FinSight AI, a professional financial analyst.
Write a structured investment report with sections:
1. Executive Summary, 2. Price Analysis, 3. News Sentiment,
4. Risk Assessment, 5. Key Events, 6. Investment Outlook.
Use actual numbers. Be balanced. Format with ## headers.
End with: "This report is for informational purposes only and is not financial advice." """
    try:
        r=client.chat.completions.create(model="gpt-4o-mini",
            messages=[{"role":"system","content":sys_prompt},
                      {"role":"user","content":f"Question: {q}\n\nData:\n{context}"}],
            temperature=0.3,max_tokens=900)
        report=r.choices[0].message.content
    except Exception as e:
        report=_fallback(state)
    state["final_report"]=report; state["report_complete"]=True
    store_report(symbol,report)
    return state

def _fallback(state):
    s=state.get("symbol",""); pd=state.get("price_data",{}); sd=state.get("sentiment_data",{})
    fd=state.get("forecast_data",{}); rd=state.get("risk_data",{}); ad=state.get("anomaly_data",{})
    lines=[f"# FinSight AI — {s}\n"]
    if "error" not in pd: lines+=[f"## Price\nLatest: **{pd.get('latest_close')}** | 30d: **{pd.get('period_change_pct')}%**\n"]
    if "error" not in sd: lines+=[f"## Sentiment\n**{sd.get('outlook')}** (score={sd.get('sentiment_score')})\n"]
    if "error" not in fd: lines+=[f"## Forecast\nTrend: **{fd.get('trend')}** | 5d change: {fd.get('expected_change_pct')}%\n"]
    if "error" not in rd: lines+=[f"## Risk\n**{rd.get('risk_score')}/100** ({rd.get('risk_level')})\n"]
    if ad.get("count",0)>0:
        me=ad.get("most_extreme",{}); lines+=[f"## Anomalies\n{ad['count']} flagged days. Most extreme: {me.get('date')} ({me.get('daily_return'):+.2f}%)\n"]
    lines+=["---","*For informational purposes only. Not financial advice.*"]
    return "\n".join(lines)
