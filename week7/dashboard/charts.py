"""
dashboard/charts.py
--------------------
PART 1 — All Plotly chart functions for the Streamlit dashboard.

Charts built:
  price_chart        : candlestick + LSTM forecast with confidence band
  sentiment_chart    : stacked bar chart of daily pos/neg/neutral counts
  anomaly_chart      : scatter plot showing flagged days on price timeline
  risk_gauge         : gauge chart showing risk score 0-100
  shap_chart         : horizontal bar chart of SHAP feature contributions
"""

import plotly.graph_objects as go
import plotly.express       as px
import pandas               as pd
import numpy                as np
from plotly.subplots import make_subplots


def price_chart(price_data: dict, forecast_data: dict = None) -> go.Figure:
    """
    Candlestick chart of actual prices with optional LSTM 5-day forecast overlay.
    The forecast shows as a dashed line with a shaded confidence band.
    """
    prices = price_data.get("prices", [])
    if not prices:
        return go.Figure()

    df = pd.DataFrame(prices)

    fig = go.Figure()

    # Candlestick bars
    fig.add_trace(go.Candlestick(
        x     = df["date"],
        open  = df["open"],
        high  = df["high"],
        low   = df["low"],
        close = df["close"],
        name  = "Price",
        increasing_line_color = "#26a69a",
        decreasing_line_color = "#ef5350",
    ))

    # LSTM forecast overlay
    if forecast_data and "error" not in forecast_data:
        last_date  = df["date"].iloc[-1]
        last_price = df["close"].iloc[-1]

        # Create future dates (weekdays only, skip weekends)
        future_dates = pd.bdate_range(start=last_date, periods=6)[1:6]
        future_dates = [str(d.date()) for d in future_dates]

        pred_prices = [
            forecast_data.get(f"predicted_day{i}") for i in range(1, 6)
        ]

        # Confidence band: ±2% around prediction
        upper = [p * 1.02 for p in pred_prices]
        lower = [p * 0.98 for p in pred_prices]

        # Shaded confidence band
        fig.add_trace(go.Scatter(
            x    = future_dates + future_dates[::-1],
            y    = upper + lower[::-1],
            fill = "toself",
            fillcolor = "rgba(255, 165, 0, 0.15)",
            line = dict(color="rgba(255,255,255,0)"),
            name = "Forecast Band (±2%)",
            showlegend = True,
        ))

        # Connecting line from last actual to first forecast
        fig.add_trace(go.Scatter(
            x    = [last_date, future_dates[0]],
            y    = [last_price, pred_prices[0]],
            mode = "lines",
            line = dict(color="orange", dash="dot", width=1),
            showlegend = False,
        ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x    = future_dates,
            y    = pred_prices,
            mode = "lines+markers",
            name = f"LSTM Forecast ({forecast_data.get('trend','')}, {forecast_data.get('expected_change_pct','')}%)",
            line = dict(color="orange", dash="dash", width=2),
            marker = dict(size=6, color="orange"),
        ))

    symbol = price_data.get("symbol", "")
    fig.update_layout(
        title          = f"{symbol} — Price Chart with LSTM Forecast",
        xaxis_title    = "Date",
        yaxis_title    = "Price",
        xaxis_rangeslider_visible = False,
        template       = "plotly_dark",
        height         = 420,
        legend         = dict(orientation="h", yanchor="bottom", y=1.02),
        margin         = dict(l=40, r=20, t=60, b=40),
    )
    return fig


def sentiment_chart(sentiment_by_date: list, symbol: str) -> go.Figure:
    """
    Stacked bar chart showing daily positive/negative/neutral article counts.
    Gives a visual sense of how market sentiment shifted over time.
    """
    if not sentiment_by_date:
        return go.Figure()

    df = pd.DataFrame(sentiment_by_date)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["date"], y=df["positive"],
                         name="Positive", marker_color="#26a69a"))
    fig.add_trace(go.Bar(x=df["date"], y=df["negative"],
                         name="Negative", marker_color="#ef5350"))
    fig.add_trace(go.Bar(x=df["date"], y=df["neutral"],
                         name="Neutral",  marker_color="#78909c"))

    fig.update_layout(
        barmode      = "stack",
        title        = f"{symbol} — Daily News Sentiment Trend",
        xaxis_title  = "Date",
        yaxis_title  = "Article Count",
        template     = "plotly_dark",
        height       = 300,
        legend       = dict(orientation="h", yanchor="bottom", y=1.02),
        margin       = dict(l=40, r=20, t=60, b=40),
    )
    return fig


def anomaly_chart(price_data: dict, anomaly_data: dict) -> go.Figure:
    """
    Line chart of closing prices with anomalous days highlighted as red/green dots.
    """
    prices = price_data.get("prices", [])
    if not prices:
        return go.Figure()

    df        = pd.DataFrame(prices)
    anomalies = anomaly_data.get("anomalies", [])
    symbol    = price_data.get("symbol", "")

    fig = go.Figure()

    # Base price line
    fig.add_trace(go.Scatter(
        x    = df["date"],
        y    = df["close"],
        mode = "lines",
        name = "Close Price",
        line = dict(color="#90caf9", width=1.5),
    ))

    # Anomaly dots
    if anomalies:
        anom_df     = pd.DataFrame(anomalies)
        # Only show anomalies that fall within our price date range
        date_range  = set(df["date"].tolist())
        anom_df     = anom_df[anom_df["date"].isin(date_range)]

        if not anom_df.empty:
            colors = ["#ef5350" if r < 0 else "#26a69a"
                      for r in anom_df["daily_return"]]

            fig.add_trace(go.Scatter(
                x    = anom_df["date"],
                y    = anom_df["close"],
                mode = "markers",
                name = "Anomaly",
                marker = dict(size=10, color=colors,
                              symbol="circle", line=dict(width=1, color="white")),
                text = [f"{r:+.2f}% ({z:+.1f}σ)"
                        for r, z in zip(anom_df["daily_return"], anom_df["zscore"])],
                hovertemplate = "%{x}<br>Close: %{y}<br>Return: %{text}<extra></extra>",
            ))

    fig.update_layout(
        title       = f"{symbol} — Price with Anomaly Detection",
        xaxis_title = "Date",
        yaxis_title = "Price",
        template    = "plotly_dark",
        height      = 300,
        margin      = dict(l=40, r=20, t=60, b=40),
    )
    return fig


def risk_gauge(risk_data: dict) -> go.Figure:
    """
    Gauge chart showing the XGBoost risk score (0-100).
    Color zones: green (0-30), yellow (30-60), red (60-100).
    """
    if "error" in risk_data:
        return go.Figure()

    score = risk_data.get("risk_score", 0)
    level = risk_data.get("risk_level", "")

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = score,
        title = {"text": f"Risk Score — {level}", "font": {"size": 14}},
        gauge = {
            "axis"  : {"range": [0, 100], "tickwidth": 1},
            "bar"   : {"color": "#ef5350" if score >= 60 else
                                "#ffa726" if score >= 30 else "#26a69a"},
            "steps" : [
                {"range": [0,  30], "color": "rgba(38,166,154,0.15)"},
                {"range": [30, 60], "color": "rgba(255,167,38,0.15)"},
                {"range": [60,100], "color": "rgba(239,83,80,0.15)"},
            ],
            "threshold": {
                "line" : {"color": "white", "width": 2},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        template = "plotly_dark",
        height   = 250,
        margin   = dict(l=20, r=20, t=40, b=20),
    )
    return fig


def shap_chart(risk_data: dict) -> go.Figure:
    """
    Horizontal bar chart of SHAP values showing which features
    pushed the risk score up (red) or down (green).
    """
    if "error" in risk_data or "shap_contributions" not in risk_data:
        return go.Figure()

    contribs = risk_data["shap_contributions"]
    sorted_items = sorted(contribs.items(), key=lambda x: x[1])
    features = [item[0].replace("_", " ").title() for item in sorted_items]
    values   = [item[1] for item in sorted_items]
    colors   = ["#ef5350" if v > 0 else "#26a69a" for v in values]

    fig = go.Figure(go.Bar(
        x           = values,
        y           = features,
        orientation = "h",
        marker_color= colors,
        text        = [f"{v:+.3f}" for v in values],
        textposition= "outside",
    ))

    fig.update_layout(
        title    = "SHAP Feature Contributions to Risk Score",
        xaxis_title = "Impact on Risk Score",
        template = "plotly_dark",
        height   = 280,
        margin   = dict(l=160, r=60, t=50, b=40),
    )
    return fig
