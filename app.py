import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Trading Signal Generator",
    page_icon="📡",
    layout="wide"
)

# ── Load Models ──────────────────────────────────────
@st.cache_resource
def load_models():
    knn = joblib.load('sig_model_knn.pkl')
    dt  = joblib.load('sig_model_dt.pkl')
    svm = joblib.load('sig_model_svm.pkl')
    sc  = joblib.load('sig_scaler.pkl')
    with open('sig_feature_cols.json') as f:
        cols = json.load(f)
    return knn, dt, svm, sc, cols

model_knn, model_dt, model_svm, scaler, feature_cols = load_models()

# ── Feature Functions ─────────────────────────────────
def compute_rsi(series, period=14):
    delta    = series.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def prepare_features(df):
    df['SMA_10'] = df['Close'].rolling(10).mean()
    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Price_above_SMA10'] = (df['Close'] > df['SMA_10']).astype(int)
    df['Price_above_SMA20'] = (df['Close'] > df['SMA_20']).astype(int)
    df['Daily_Return']  = df['Close'].pct_change()
    df['Volatility_5']  = df['Daily_Return'].rolling(5).std()
    df['Volatility_10'] = df['Daily_Return'].rolling(10).std()
    df['RSI_14']        = compute_rsi(df['Close'])
    df['Momentum_5']    = df['Close'] - df['Close'].shift(5)
    df['Momentum_10']   = df['Close'] - df['Close'].shift(10)
    df['Volume_MA10']   = df['Volume'].rolling(10).mean()
    df['Volume_Spike']  = (df['Volume'] > df['Volume_MA10']).astype(int)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD']        = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist']   = df['MACD'] - df['MACD_Signal']
    df['Price_Position'] = (
        (df['Close'] - df['Low'].rolling(20).min()) /
        (df['High'].rolling(20).max() - df['Low'].rolling(20).min())
    )
    df.dropna(inplace=True)
    return df

# ── Signal Display Helpers ────────────────────────────
SIGNAL_MAP   = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
SIGNAL_EMOJI = {0: '🔴',   1: '🟡',   2: '🟢'}
SIGNAL_COLOR = {0: '#ff4b4b', 1: '#ffd700', 2: '#00c853'}

# ── Sidebar ───────────────────────────────────────────
st.title("📡 Trading Signal Generator")
st.markdown("##### AI-powered BUY / SELL / HOLD signals using 3 ML models")
st.divider()

st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.text_input(
    "Stock Ticker", value="TSLA",
    help="e.g. TSLA, AAPL, INFY.NS, BTC-USD"
)
period = st.sidebar.selectbox("Data Period", ["1y", "2y", "3y"], index=1)
btn    = st.sidebar.button("📡 Generate Signal", use_container_width=True)

# ── Main Logic ────────────────────────────────────────
if btn:
    with st.spinner("Analysing market data..."):

        df = yf.download(ticker, period=period,
                         interval="1d", auto_adjust=True,
                         multi_level_index=False)

        if df.empty:
            st.error("❌ Invalid ticker. Try TSLA, AAPL, MSFT")
            st.stop()

        df      = prepare_features(df)
        latest  = df[feature_cols].iloc[[-1]]
        scaled  = scaler.transform(latest)

        pred_knn = model_knn.predict(scaled)[0]
        pred_dt  = model_dt.predict(scaled)[0]
        pred_svm = model_svm.predict(scaled)[0]

        prob_knn = model_knn.predict_proba(scaled)[0]
        prob_dt  = model_dt.predict_proba(scaled)[0]
        prob_svm = model_svm.predict_proba(scaled)[0]

        today = float(df['Close'].iloc[-1])

        # ── Results ──────────────────────────────────
        st.subheader(f"Signal Results for {ticker.upper()}")
        st.markdown(f"**Latest Close:** `${today:.2f}`")
        st.divider()

        col1, col2, col3 = st.columns(3)

        for col, name, pred, prob in [
            (col1, "KNN",           pred_knn, prob_knn),
            (col2, "Decision Tree", pred_dt,  prob_dt),
            (col3, "SVM",           pred_svm, prob_svm),
        ]:
            with col:
                signal  = SIGNAL_MAP[pred]
                emoji   = SIGNAL_EMOJI[pred]
                conf    = prob[pred] * 100
                st.markdown(
                    f"""
                    <div style='text-align:center; padding:20px;
                         border-radius:12px;
                         background:{SIGNAL_COLOR[pred]}22;
                         border: 2px solid {SIGNAL_COLOR[pred]}'>
                    <h4>{name}</h4>
                    <h1>{emoji} {signal}</h1>
                    <p>Confidence: <b>{conf:.1f}%</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.divider()

        # ── Majority Vote ─────────────────────────────
        from collections import Counter
        votes      = [pred_knn, pred_dt, pred_svm]
        majority   = Counter(votes).most_common(1)[0][0]
        maj_signal = SIGNAL_MAP[majority]
        maj_emoji  = SIGNAL_EMOJI[majority]

        st.markdown(
            f"""
            <div style='text-align:center; padding:25px;
                 border-radius:16px; margin: 10px 0;
                 background:{SIGNAL_COLOR[majority]}33;
                 border:3px solid {SIGNAL_COLOR[majority]}'>
            <h3>🏛️ Majority Vote Signal</h3>
            <h1>{maj_emoji} {maj_signal}</h1>
            <p style='color:gray'>Based on agreement of 3 ML models</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        # ── Price + MACD Chart ────────────────────────
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7),
                                        gridspec_kw={'height_ratios':[3,1]})
        ax1.plot(df['Close'].tail(60),   color='royalblue',  label='Close')
        ax1.plot(df['SMA_10'].tail(60),  color='orange',
                 linestyle='--', label='SMA 10')
        ax1.plot(df['SMA_20'].tail(60),  color='red',
                 linestyle='--', label='SMA 20')
        ax1.set_title(f'{ticker.upper()} — Last 60 Days')
        ax1.set_ylabel('Price ($)')
        ax1.legend(); ax1.grid(alpha=0.3)

        hist_vals = df['MACD_Hist'].tail(60)
        ax2.bar(range(len(hist_vals)),
                hist_vals.values,
                color=['green' if v > 0 else 'red' for v in hist_vals],
                alpha=0.7)
        ax2.axhline(0, color='black', linewidth=0.8)
        ax2.set_title('MACD Histogram')
        ax2.set_ylabel('MACD')
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)

        # ── Model Performance Table ───────────────────
        st.subheader("🏆 Model Performance (Test Set)")
        perf = pd.DataFrame({
            'Model'       : ['KNN (k=12)',
                             'Decision Tree (depth=19)',
                             'SVM (poly, C=100)'],
            'Accuracy'    : ['40.15%', '39.78%', '39.41%'],
            'Macro F1'    : ['0.3796', '0.3912', '0.3847'],
            'Best Signal' : ['SELL', 'HOLD', 'BUY']
        })
        st.dataframe(perf, use_container_width=True, hide_index=True)

st.divider()
st.caption("⚠️ Educational only. Not financial advice.")