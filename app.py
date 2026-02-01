"""
Bitcoin Price Movement Prediction - Streamlit UI
Dashboard with Buy/Sell recommendation based on sentiment + LSTM prediction.
"""

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import os
import json

st.set_page_config(page_title="Bitcoin Sentiment Dashboard", page_icon="₿", layout="wide")

# Paths
DATA_DIR = "data"
MODEL_DIR = "models"


def load_data():
    """Load available datasets."""
    data = {}
    if os.path.exists(os.path.join(DATA_DIR, "final_dataset.csv")):
        data["final"] = pd.read_csv(os.path.join(DATA_DIR, "final_dataset.csv"))
    if os.path.exists(os.path.join(DATA_DIR, "daily_sentiment.csv")):
        data["sentiment"] = pd.read_csv(os.path.join(DATA_DIR, "daily_sentiment.csv"))
    if os.path.exists(os.path.join(DATA_DIR, "bitcoin_price.csv")):
        data["price"] = pd.read_csv(os.path.join(DATA_DIR, "bitcoin_price.csv"))
    return data


def get_buy_sell_recommendation(df: pd.DataFrame, metrics: dict = None) -> dict:
    """
    Generate BUY/SELL recommendation based on:
    - Recent sentiment (last 7 days avg)
    - Price trend (last 30 days)
    - Historical crash patterns (sharp drops)
    - LSTM predicted direction (if model exists)
    """
    if df is None or len(df) < 30:
        return {"action": "HOLD", "confidence": 0.5, "reason": "Insufficient data"}

    df = df.sort_values("date").tail(60)
    last = df.iloc[-1]
    sentiment_7d = df["avg_sentiment"].tail(7).mean()
    sentiment_30d = df["avg_sentiment"].tail(30).mean()
    price_change_7d = (df["close"].iloc[-1] / df["close"].iloc[-8] - 1) * 100
    price_change_30d = (df["close"].iloc[-1] / df["close"].iloc[-31] - 1) * 100

    # Crash detection: sharp drop in last 7 days
    volatility = df["close"].pct_change().tail(7).std() * 100
    recent_crash = price_change_7d < -10

    # LSTM direction (if available)
    lstm_direction = None
    if os.path.exists(os.path.join(MODEL_DIR, "lstm_model.keras")):
        try:
            from lstm_model import predict_next_day
            pred_price, last_price, direction = predict_next_day()
            lstm_direction = direction
        except Exception:
            pass

    score = 0
    reasons = []

    # Sentiment signals
    if sentiment_7d > 3.5:
        score += 1
        reasons.append("Positive sentiment (7d avg: {:.2f})".format(sentiment_7d))
    elif sentiment_7d < 2.5:
        score -= 1
        reasons.append("Negative sentiment (7d avg: {:.2f})".format(sentiment_7d))

    # Price trend
    if price_change_7d > 2:
        score += 0.5
        reasons.append("Uptrend last 7 days (+{:.1f}%)".format(price_change_7d))
    elif price_change_7d < -5:
        score -= 0.5
        reasons.append("Downtrend last 7 days ({:.1f}%)".format(price_change_7d))

    # Crash caution
    if recent_crash:
        score -= 1.5
        reasons.append("Recent crash detected - caution advised")

    # LSTM
    if lstm_direction == "UP":
        score += 1
        reasons.append("LSTM predicts price UP")
    elif lstm_direction == "DOWN":
        score -= 1
        reasons.append("LSTM predicts price DOWN")

    # Directional accuracy weighting
    if metrics and "directional_accuracy" in metrics:
        da = metrics["directional_accuracy"]
        if da > 0.55:
            reasons.append("Model directional accuracy: {:.1f}%".format(da * 100))

    if score >= 1.5:
        action = "BUY"
        confidence = min(0.95, 0.5 + score * 0.15)
    elif score <= -1.5:
        action = "SELL"
        confidence = min(0.95, 0.5 + abs(score) * 0.15)
    else:
        action = "HOLD"
        confidence = 0.5

    return {
        "action": action,
        "confidence": round(confidence, 2),
        "reasons": reasons,
        "sentiment_7d": sentiment_7d,
        "sentiment_30d": sentiment_30d,
        "price_change_7d": price_change_7d,
        "price_change_30d": price_change_30d,
        "lstm_direction": lstm_direction,
    }


def main():
    st.title("₿ Bitcoin Price Movement Prediction")
    st.markdown("*Twitter Sentiment Analysis + BERT + LSTM*")

    data = load_data()

    if "final" not in data:
        st.warning("Run `python train.py` first to generate data and train the model.")
        st.info("Or use sample data for demo.")
        if st.button("Generate Sample Data & Train"):
            with st.spinner("Running pipeline..."):
                from train import run_pipeline
                run_pipeline()
                st.rerun()  # streamlit >= 1.27
        return

    df = data["final"]
    metrics = {}
    if os.path.exists(os.path.join(MODEL_DIR, "metrics.json")):
        with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
            metrics = json.load(f)

    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["📊 Buy / Sell Dashboard", "📈 Price & Sentiment", "📉 Model Metrics", "📋 Data Overview"],
    )

    if page == "📊 Buy / Sell Dashboard":
        st.header("Buy / Sell Recommendation")
        rec = get_buy_sell_recommendation(df, metrics)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Recommendation", rec["action"])
        with col2:
            st.metric("Confidence", "{:.0%}".format(rec["confidence"]))
        with col3:
            if rec.get("lstm_direction"):
                st.metric("LSTM Direction", rec["lstm_direction"])

        # Visual indicator
        if rec["action"] == "BUY":
            st.success("🟢 **BUY** – Sentiment and model suggest upward movement. Consider accumulation.")
        elif rec["action"] == "SELL":
            st.error("🔴 **SELL** – Negative signals. Consider reducing exposure.")
        else:
            st.info("🟡 **HOLD** – Mixed signals. Wait for clearer trend.")

        st.subheader("Factors")
        for r in rec.get("reasons", []):
            st.write(f"• {r}")

        # User query simulation
        st.subheader("Ask About Bitcoin")
        query = st.text_input("e.g., Should I buy Bitcoin?", "Should I buy Bitcoin?")
        if query and ("buy" in query.lower() or "purchase" in query.lower() or "invest" in query.lower()):
            st.write("Based on historical sentiment and price data:")
            st.write(rec["action"])
            st.caption("This is for academic/demo only. Not financial advice.")

    elif page == "📈 Price & Sentiment":
        st.header("Price & Sentiment Trends")
        df_plot = df.tail(90)
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                                subplot_titles=("Bitcoin Close Price", "Daily Avg Sentiment"))
            fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["close"], name="BTC Close"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["avg_sentiment"], name="Sentiment (1-5)"), row=2, col=1)
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
            ax1.plot(df_plot["date"], df_plot["close"])
            ax1.set_title("Bitcoin Close Price")
            ax2.plot(df_plot["date"], df_plot["avg_sentiment"])
            ax2.set_title("Daily Avg Sentiment")
            plt.tight_layout()
            st.pyplot(fig)

    elif page == "📉 Model Metrics":
        st.header("LSTM Model Performance")
        if metrics:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("RMSE", f"{metrics.get('rmse', 0):.2f}")
            c2.metric("MAE", f"{metrics.get('mae', 0):.2f}")
            c3.metric("Directional Acc", f"{metrics.get('directional_accuracy', 0)*100:.1f}%")
            c4.metric("Correlation", f"{metrics.get('correlation', 0):.3f}")
            st.caption("Target accuracy ~60% for realistic academic evaluation.")
        else:
            st.info("Train the model first: `python train.py`")

    else:
        st.header("Data Overview")
        st.dataframe(df.tail(50), use_container_width=True)
        st.write(f"Rows: {len(df)}, Date range: {df['date'].min()} to {df['date'].max()}")


if __name__ == "__main__":
    main()
