"""
dashboard/app.py
-----------------
PART 2 + PART 3 — Main Streamlit Dashboard

Run from the week7 folder:
    streamlit run dashboard/app.py

Layout:
  Sidebar      : stock selector, session stats, memory stats, quick facts
  Main area    : chat interface (agent Q&A)
  Tabs below   : Price Chart | Sentiment | Anomalies | Risk & SHAP | Full Report
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from agents.orchestrator     import run_query
from tools.db_tools          import (get_all_symbols, get_stock_prices,
                                     get_sentiment_summary, get_anomaly_alerts,
                                     get_sentiment_by_date)
from tools.ml_tools          import get_price_forecast, get_risk_score
from memory.session_memory   import get_session
from memory.vector_store     import get_index_stats
from dashboard.charts        import (price_chart, sentiment_chart,
                                     anomaly_chart, risk_gauge, shap_chart)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "FinSight AI",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #0e1117; }
  .stChatMessage { border-radius: 12px; margin-bottom: 8px; }
  .metric-card {
    background: #1e2130; border-radius: 10px;
    padding: 12px 16px; margin-bottom: 8px;
    border: 1px solid #2d3250;
  }
  .positive { color: #26a69a; font-weight: 600; }
  .negative { color: #ef5350; font-weight: 600; }
  .neutral  { color: #90caf9; font-weight: 600; }
  .risk-high   { color: #ef5350; font-weight: 700; }
  .risk-medium { color: #ffa726; font-weight: 700; }
  .risk-low    { color: #26a69a; font-weight: 700; }
  h1 { color: #90caf9 !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────────────────────
if "messages"        not in st.session_state: st.session_state.messages = []
if "last_state"      not in st.session_state: st.session_state.last_state = None
if "selected_symbol" not in st.session_state: st.session_state.selected_symbol = "TCS.NS"
if "last_symbol"     not in st.session_state: st.session_state.last_symbol = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 FinSight AI")
    st.markdown("*Autonomous Financial Intelligence*")
    st.divider()

    # Stock selector
    all_symbols = get_all_symbols()
    selected    = st.selectbox("Quick-select a stock", all_symbols,
                               index=all_symbols.index("TCS.NS") if "TCS.NS" in all_symbols else 0)
    st.session_state.selected_symbol = selected

    if st.button("🔍 Analyse this stock", use_container_width=True):
        st.session_state.messages.append({
            "role": "user", "content": f"Analyse {selected}"
        })
        st.rerun()

    st.divider()

    # Quick facts for selected stock
    st.markdown(f"**Quick facts — {selected}**")
    try:
        pd_  = get_stock_prices(selected, days=30)
        sd   = get_sentiment_summary(selected)
        ad   = get_anomaly_alerts(selected)

        if "error" not in pd_:
            change = pd_.get("period_change_pct", 0)
            arrow  = "▲" if change >= 0 else "▼"
            color  = "positive" if change >= 0 else "negative"
            st.markdown(f"Price: **{pd_.get('latest_close')}** "
                        f"<span class='{color}'>{arrow} {change}%</span>",
                        unsafe_allow_html=True)

        if "error" not in sd:
            outlook = sd.get("outlook","")
            cls     = "positive" if outlook=="POSITIVE" else ("negative" if outlook=="NEGATIVE" else "neutral")
            st.markdown(f"Sentiment: <span class='{cls}'>{outlook}</span> "
                        f"({sd.get('sentiment_score',0):+.3f})",
                        unsafe_allow_html=True)

        st.markdown(f"Anomalies: **{ad.get('count',0)}** flagged days")
    except Exception as e:
        st.caption(f"Could not load quick facts: {e}")

    st.divider()

    # Memory stats
    st.markdown("**Memory stats**")
    stats = get_index_stats()
    st.metric("Reports in FAISS", stats.get("total_reports", 0))
    session_summary = get_session().summary()
    st.metric("Session turns", session_summary["total_turns"])

    if st.button("🗑 Clear session memory", use_container_width=True):
        get_session().reset()
        st.session_state.messages = []
        st.session_state.last_state = None
        st.rerun()

    st.divider()
    st.caption("FinSight AI · Week 7")
    st.caption("All analysis is for informational purposes only.")


# ── Main header ───────────────────────────────────────────────────────────────
st.title("📈 FinSight AI — Autonomous Financial Intelligence")
st.caption("Powered by LangGraph agents · LSTM · FinBERT · XGBoost · FAISS memory")

# ── Chat interface ────────────────────────────────────────────────────────────
st.markdown("### 💬 Ask the Agent")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
prompt = st.chat_input("Ask about any stock — e.g. 'Should I invest in TCS this week?'")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🤖 Agents working — Research → Analysis → Report..."):
            final_state = run_query(prompt)
            st.session_state.last_state = final_state

        if final_state.get("error"):
            st.error(final_state["error"])
            reply = final_state["error"]
        else:
            symbol = final_state.get("symbol", "")
            report = final_state.get("final_report", "")
            memory = final_state.get("memory_context", [])

            if memory:
                st.info(f"🧠 Memory: used {len(memory)} past report(s) as context")

            # Agent reasoning trace (collapsible)
            pd_  = final_state.get("price_data", {})
            sd   = final_state.get("sentiment_data", {})
            fd   = final_state.get("forecast_data", {})
            rd   = final_state.get("risk_data", {})
            ad   = final_state.get("anomaly_data", {})

            with st.expander("🔍 Agent reasoning trace", expanded=False):
                st.markdown(f"**Symbol identified:** `{symbol}`")
                if "error" not in pd_:
                    st.markdown(f"**Research Agent:** fetched {pd_.get('days_returned')} days "
                                f"of prices, {sd.get('total_articles',0)} sentiment scores, "
                                f"{ad.get('count',0)} anomalies")
                if "error" not in fd:
                    st.markdown(f"**Analysis Agent:** LSTM trend = `{fd.get('trend')}` "
                                f"({fd.get('expected_change_pct')}%), "
                                f"Risk = `{rd.get('risk_score')}/100`")
                st.markdown(f"**Report Agent:** report written, stored in FAISS")

            st.markdown(report)
            reply = report

        st.session_state.messages.append({"role": "assistant", "content": reply})

# ── Visualisation tabs ────────────────────────────────────────────────────────
st.divider()
st.markdown("### 📊 Visual Analysis")

# Use last agent run state, or load fresh data for selected stock
state      = st.session_state.last_state
symbol_viz = state.get("symbol", selected) if state and not state.get("error") else selected

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Price & Forecast",
    "📰 Sentiment",
    "⚠️ Anomalies",
    "🛡 Risk & SHAP",
    "📄 Full Report",
])

# Load data for visualisations
@st.cache_data(ttl=300)
def load_viz_data(sym):
    return {
        "price"    : get_stock_prices(sym, days=90),
        "sentiment": get_sentiment_summary(sym),
        "sentiment_by_date": get_sentiment_by_date(sym),
        "anomaly"  : get_anomaly_alerts(sym),
        "forecast" : get_price_forecast(sym),
        "risk"     : get_risk_score(sym),
    }

with st.spinner(f"Loading charts for {symbol_viz}..."):
    viz = load_viz_data(symbol_viz)

# TAB 1 — Price & Forecast
with tab1:
    st.markdown(f"#### {symbol_viz} — Candlestick Chart with LSTM Forecast")

    if "error" not in viz["price"]:
        pd_ = viz["price"]
        fc  = viz["forecast"]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Latest Close",  pd_.get("latest_close"),
                    f"{pd_.get('period_change_pct')}% (90d)")
        col2.metric("Latest Date",   pd_.get("latest_date"))

        if "error" not in fc:
            col3.metric("LSTM Trend",      fc.get("trend"))
            col4.metric("5-Day Forecast",  fc.get("predicted_day5"),
                        f"{fc.get('expected_change_pct')}%")

        st.plotly_chart(price_chart(viz["price"], viz["forecast"]),
                        use_container_width=True)

        if "error" not in fc:
            st.markdown("**5-Day Price Predictions**")
            cols = st.columns(5)
            last = pd_.get("latest_close", 0)
            for i, col in enumerate(cols, 1):
                pred = fc.get(f"predicted_day{i}", 0)
                diff = round(pred - last, 2)
                col.metric(f"Day {i}", pred, f"{diff:+.2f}")
    else:
        st.error(viz["price"]["error"])

# TAB 2 — Sentiment
with tab2:
    st.markdown(f"#### {symbol_viz} — FinBERT News Sentiment Analysis")

    sd = viz["sentiment"]
    if "error" not in sd:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Articles", sd.get("total_articles"))
        col2.metric("Positive",       sd.get("positive"))
        col3.metric("Negative",       sd.get("negative"))
        col4.metric("Neutral",        sd.get("neutral"))

        outlook = sd.get("outlook", "")
        score   = sd.get("sentiment_score", 0)
        cls     = "positive" if outlook=="POSITIVE" else ("negative" if outlook=="NEGATIVE" else "neutral")
        st.markdown(f"**Overall outlook:** <span class='{cls}'>{outlook}</span> "
                    f"(composite score: {score:+.3f})",
                    unsafe_allow_html=True)

        sbd = viz["sentiment_by_date"]
        if sbd:
            st.plotly_chart(sentiment_chart(sbd, symbol_viz),
                            use_container_width=True)

        # Recent headlines table
        st.markdown("**Recent Headlines**")
        from tools.db_tools import get_recent_news
        news = get_recent_news(symbol_viz, limit=8)
        if "error" not in news:
            for a in news.get("articles", []):
                icon = "🟢" if a["sentiment"]=="positive" else ("🔴" if a["sentiment"]=="negative" else "⚪")
                st.markdown(f"{icon} **[{a['sentiment'].upper()}]** {a['title']}")
                st.caption(f"{a.get('published_at','')[:10]} · {a.get('source','')}")
    else:
        st.error(sd["error"])

# TAB 3 — Anomalies
with tab3:
    st.markdown(f"#### {symbol_viz} — Isolation Forest Anomaly Detection")

    ad = viz["anomaly"]
    col1, col2 = st.columns(2)
    col1.metric("Total Anomalies", ad.get("count", 0))
    if ad.get("most_extreme"):
        me = ad["most_extreme"]
        col2.metric("Most Extreme Day",
                    me.get("date"),
                    f"{me.get('daily_return'):+.2f}%")

    if "error" not in viz["price"]:
        st.plotly_chart(anomaly_chart(viz["price"], viz["anomaly"]),
                        use_container_width=True)

    if ad.get("anomalies"):
        st.markdown("**Top Anomalous Days**")
        rows = []
        for a in ad["anomalies"]:
            rows.append({
                "Date"        : a["date"],
                "Close"       : a["close"],
                "Daily Return": f"{a['daily_return']:+.2f}%",
                "Z-Score"     : f"{a['zscore']:+.2f}σ",
                "Direction"   : "▲ UP" if a["direction"]=="UP" else "▼ DOWN",
            })
        import pandas as pd
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# TAB 4 — Risk & SHAP
with tab4:
    st.markdown(f"#### {symbol_viz} — XGBoost Risk Score + SHAP Explainability")

    rd = viz["risk"]
    if "error" not in rd:
        col1, col2, col3 = st.columns([1, 1, 2])

        with col1:
            st.plotly_chart(risk_gauge(rd), use_container_width=True)

        with col2:
            level = rd.get("risk_level","")
            cls   = "risk-high" if level=="HIGH" else ("risk-medium" if level=="MEDIUM" else "risk-low")
            st.markdown(f"**Risk Level:** <span class='{cls}'>{level}</span>",
                        unsafe_allow_html=True)
            st.markdown(f"**Score:** {rd.get('risk_score')}/100")
            st.markdown(f"**Top Factor:** `{rd.get('top_risk_factor','').replace('_',' ').title()}`")

            st.markdown("**All factors:**")
            for feat, val in rd.get("shap_contributions", {}).items():
                icon = "🔴" if val > 0 else "🟢"
                st.caption(f"{icon} {feat.replace('_',' ').title()}: {val:+.3f}")

        with col3:
            st.plotly_chart(shap_chart(rd), use_container_width=True)
    else:
        st.error(rd["error"])

# TAB 5 — Full Report
with tab5:
    st.markdown(f"#### Full Agent Report — {symbol_viz}")

    if state and not state.get("error") and state.get("final_report"):
        st.markdown(state["final_report"])
        st.divider()
        st.download_button(
            label    = "⬇️ Download Report (.md)",
            data     = state["final_report"],
            file_name= f"finsight_{state.get('symbol','report')}.md",
            mime     = "text/markdown",
        )
    else:
        st.info("Ask a question in the chat above to generate a report. "
                "It will appear here automatically.")
        st.markdown("**Example questions:**")
        examples = [
            "Should I invest in TCS this week?",
            "Analyse Infosys stock",
            "What is the risk level of Wipro?",
            "Give me a report on MSFT",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex}"):
                st.session_state.messages.append({"role": "user", "content": ex})
                st.rerun()
