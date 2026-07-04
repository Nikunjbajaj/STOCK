"""
AI-Powered Stock & Portfolio Analyzer
=======================================
Features:
 1. Fetches full available history for any stock from Yahoo Finance
 2. Computes classic Pivot Point Support/Resistance levels
 3. Computes RSI, MACD, ADX (+DI/-DI)
 4. Flags Overbought/Oversold using a mean-reversion (rolling z-score) technique
 5. Pulls fundamental data (PE, ROE, Debt/Equity, etc.)
 6. Rule-based "AI Smartness" Buy/Hold/Sell recommendation engine (NO external API/LLM key needed)
 7. Portfolio tab: upload a CSV of holdings, get live valuation, P&L
 8. Portfolio Value-at-Risk (VaR) - both downside and upside, historical + parametric methods
 9. Rule-based AI suggestions for rebalancing the portfolio

Run with:
    streamlit run app.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import io

st.set_page_config(page_title="AI Stock & Portfolio Analyzer", layout="wide")

# =====================================================================================
#                                INDICATOR / MATH HELPERS
# =====================================================================================

Z_TABLE = {0.90: 1.2816, 0.95: 1.645, 0.975: 1.96, 0.99: 2.326}


def z_for_confidence(confidence: float) -> float:
    """Return the closest standard-normal z value for a given confidence level."""
    return Z_TABLE.get(confidence, 1.645)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_history(ticker: str, period: str = "max") -> pd.DataFrame:
    tk = yf.Ticker(ticker)
    hist = tk.history(period=period, auto_adjust=False)
    return hist


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_info(ticker: str) -> dict:
    tk = yf.Ticker(ticker)
    try:
        return tk.info
    except Exception:
        return {}


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def calculate_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calculate_adx(df: pd.DataFrame, period: int = 14):
    high, low, close = df["High"], df["Low"], df["Close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    return adx.fillna(0), plus_di.fillna(0), minus_di.fillna(0)


def calculate_pivot_points(df: pd.DataFrame) -> dict:
    """Classic floor-trader pivot points using the most recent completed bar."""
    last = df.iloc[-1]
    high, low, close = last["High"], last["Low"], last["Close"]
    pivot = (high + low + close) / 3
    r1 = (2 * pivot) - low
    s1 = (2 * pivot) - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)
    return {"Pivot": pivot, "R1": r1, "R2": r2, "R3": r3, "S1": s1, "S2": s2, "S3": s3}


def pivot_table_multi_timeframe(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot points computed on daily, weekly and monthly resampled bars."""
    rows = {}
    rows["Daily"] = calculate_pivot_points(df.tail(1))
    weekly = df.resample("W").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    monthly = df.resample("ME").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(weekly) >= 1:
        rows["Weekly"] = calculate_pivot_points(weekly.tail(1))
    if len(monthly) >= 1:
        rows["Monthly"] = calculate_pivot_points(monthly.tail(1))
    return pd.DataFrame(rows).T.round(2)


def mean_reversion_signal(df: pd.DataFrame, window: int = 20):
    rolling_mean = df["Close"].rolling(window).mean()
    rolling_std = df["Close"].rolling(window).std()
    z_score = (df["Close"] - rolling_mean) / rolling_std.replace(0, np.nan)
    latest_z = z_score.iloc[-1]
    if pd.isna(latest_z):
        return 0.0, "Insufficient data", z_score
    if latest_z > 1.5:
        condition = "Overbought (price stretched above its mean)"
    elif latest_z < -1.5:
        condition = "Oversold (price stretched below its mean)"
    else:
        condition = "Neutral / within normal range"
    return latest_z, condition, z_score


def get_fundamentals(info: dict) -> dict:
    keys = [
        "trailingPE", "forwardPE", "priceToBook", "returnOnEquity", "debtToEquity",
        "dividendYield", "marketCap", "beta", "earningsGrowth", "revenueGrowth",
        "profitMargins", "sector", "industry", "currentPrice", "targetMeanPrice",
        "recommendationKey", "totalCash", "totalDebt", "freeCashflow",
    ]
    return {k: info.get(k, "N/A") for k in keys}


# =====================================================================================
#                          RULE-BASED "AI SMARTNESS" ENGINE  (NO API KEY)
# =====================================================================================

def ai_recommendation(rsi_val, macd_val, signal_val, adx_val, plus_di, minus_di, z_score, fundamentals):
    """A transparent, weighted rule-based scoring engine mimicking analyst logic."""
    score = 0
    reasons = []

    # ---- RSI ----
    if rsi_val < 30:
        score += 2
        reasons.append(f"RSI at {rsi_val:.1f} → oversold, bullish reversal odds improve")
    elif rsi_val > 70:
        score -= 2
        reasons.append(f"RSI at {rsi_val:.1f} → overbought, pullback risk rises")
    else:
        reasons.append(f"RSI at {rsi_val:.1f} → neutral zone")

    # ---- MACD ----
    if macd_val > signal_val:
        score += 1
        reasons.append("MACD line above signal line → bullish momentum")
    else:
        score -= 1
        reasons.append("MACD line below signal line → bearish momentum")

    # ---- ADX trend strength + direction ----
    if adx_val > 25:
        if plus_di > minus_di:
            score += 1
            reasons.append(f"ADX at {adx_val:.1f} → strong uptrend in force")
        else:
            score -= 1
            reasons.append(f"ADX at {adx_val:.1f} → strong downtrend in force")
    else:
        reasons.append(f"ADX at {adx_val:.1f} → weak / range-bound trend")

    # ---- Mean reversion (z-score) ----
    if z_score < -1.5:
        score += 1
        reasons.append("Price statistically stretched below its mean → reversion-up bias")
    elif z_score > 1.5:
        score -= 1
        reasons.append("Price statistically stretched above its mean → reversion-down bias")

    # ---- Fundamentals ----
    pe = fundamentals.get("trailingPE")
    if isinstance(pe, (int, float)):
        if pe < 15:
            score += 1
            reasons.append(f"Trailing P/E {pe:.1f} suggests relative undervaluation")
        elif pe > 35:
            score -= 1
            reasons.append(f"Trailing P/E {pe:.1f} suggests relative overvaluation")

    roe = fundamentals.get("returnOnEquity")
    if isinstance(roe, (int, float)):
        if roe > 0.15:
            score += 1
            reasons.append(f"ROE {roe*100:.1f}% shows strong profitability")
        elif roe < 0.05:
            score -= 1
            reasons.append(f"ROE {roe*100:.1f}% shows weak profitability")

    de = fundamentals.get("debtToEquity")
    if isinstance(de, (int, float)) and de > 150:
        score -= 1
        reasons.append(f"Debt/Equity of {de:.1f} flags elevated leverage risk")

    # ---- Verdict ----
    if score >= 3:
        verdict = "STRONG BUY"
    elif score >= 1:
        verdict = "BUY"
    elif score <= -3:
        verdict = "STRONG SELL"
    elif score <= -1:
        verdict = "SELL"
    else:
        verdict = "HOLD"

    return verdict, score, reasons


def analyze_ticker(ticker: str):
    """Full pipeline for a single ticker: returns everything needed for both tabs."""
    hist = fetch_history(ticker, "max")
    if hist.empty or len(hist) < 30:
        return None
    info = fetch_info(ticker)

    rsi = calculate_rsi(hist["Close"])
    macd_line, signal_line, hist_bar = calculate_macd(hist["Close"])
    adx, plus_di, minus_di = calculate_adx(hist)
    z_latest, mr_condition, z_series = mean_reversion_signal(hist)
    fundamentals = get_fundamentals(info)

    verdict, score, reasons = ai_recommendation(
        rsi.iloc[-1], macd_line.iloc[-1], signal_line.iloc[-1],
        adx.iloc[-1], plus_di.iloc[-1], minus_di.iloc[-1],
        z_latest, fundamentals,
    )

    return {
        "hist": hist, "info": info, "rsi": rsi, "macd_line": macd_line,
        "signal_line": signal_line, "macd_hist": hist_bar, "adx": adx,
        "plus_di": plus_di, "minus_di": minus_di, "z_latest": z_latest,
        "mr_condition": mr_condition, "z_series": z_series,
        "fundamentals": fundamentals, "verdict": verdict, "score": score,
        "reasons": reasons, "current_price": hist["Close"].iloc[-1],
    }


# =====================================================================================
#                                    VaR CALCULATIONS
# =====================================================================================

def calculate_var(returns: pd.Series, portfolio_value: float, confidence: float = 0.95):
    returns = returns.dropna()
    hist_downside_pct = np.percentile(returns, (1 - confidence) * 100)
    hist_upside_pct = np.percentile(returns, confidence * 100)

    mean = returns.mean()
    std = returns.std()
    z = z_for_confidence(confidence)
    param_downside_pct = mean - z * std
    param_upside_pct = mean + z * std

    return {
        "hist_downside_pct": hist_downside_pct, "hist_upside_pct": hist_upside_pct,
        "param_downside_pct": param_downside_pct, "param_upside_pct": param_upside_pct,
        "hist_downside_value": hist_downside_pct * portfolio_value,
        "hist_upside_value": hist_upside_pct * portfolio_value,
        "param_downside_value": param_downside_pct * portfolio_value,
        "param_upside_value": param_upside_pct * portfolio_value,
    }


def portfolio_ai_suggestion(portfolio_df: pd.DataFrame):
    suggestions = []
    for _, row in portfolio_df.iterrows():
        if row["Recommendation"] in ["STRONG SELL", "SELL"]:
            suggestions.append(
                f"🔻 Trim **{row['Ticker']}** (currently {row['Weight']*100:.1f}% of portfolio) "
                f"— AI signal: {row['Recommendation']}"
            )
        elif row["Recommendation"] in ["STRONG BUY", "BUY"] and row["Weight"] < 0.05:
            suggestions.append(
                f"🔼 Consider increasing **{row['Ticker']}** (only {row['Weight']*100:.1f}% weight) "
                f"— AI signal: {row['Recommendation']}"
            )
        if row["Weight"] > 0.25:
            suggestions.append(
                f"⚠️ **{row['Ticker']}** is {row['Weight']*100:.1f}% of the portfolio — "
                f"concentration risk, consider diversifying"
            )
    if not suggestions:
        suggestions.append("✅ Portfolio looks reasonably balanced based on current technical & fundamental signals.")
    return suggestions


# =====================================================================================
#                                        UI
# =====================================================================================

st.title("📈 AI-Powered Stock & Portfolio Analyzer")
st.caption("Technical + Fundamental + Rule-based AI (no external API key needed) · Data via Yahoo Finance")

tab1, tab2 = st.tabs(["📊 Stock Analysis", "💼 Portfolio Analysis"])

# --------------------------------------------------------------------------------
# TAB 1: SINGLE STOCK ANALYSIS
# --------------------------------------------------------------------------------
with tab1:
    col_a, col_b = st.columns([3, 1])
    with col_a:
        ticker_input = st.text_input(
            "Enter stock ticker (e.g. RELIANCE.NS, TCS.NS, AAPL, MSFT)",
            value="RELIANCE.NS",
        )
    with col_b:
        run_btn = st.button("🔍 Analyze", use_container_width=True)

    if run_btn or ticker_input:
        with st.spinner(f"Fetching data & running analysis for {ticker_input}..."):
            result = analyze_ticker(ticker_input.strip())

        if result is None:
            st.error("Could not fetch sufficient data for this ticker. Check the symbol and try again.")
        else:
            hist = result["hist"]
            fundamentals = result["fundamentals"]

            # ---- Header metrics ----
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Current Price", f"{result['current_price']:.2f}")
            m2.metric("RSI (14)", f"{result['rsi'].iloc[-1]:.1f}")
            m3.metric("ADX (14)", f"{result['adx'].iloc[-1]:.1f}")
            m4.metric("AI Verdict", result["verdict"])

            # ---- Price chart with pivot levels ----
            st.subheader("Price Chart")
            fig = make_subplots(
                rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                row_heights=[0.55, 0.2, 0.25],
                subplot_titles=("Price", "RSI", "MACD"),
            )
            fig.add_trace(go.Candlestick(
                x=hist.index, open=hist["Open"], high=hist["High"],
                low=hist["Low"], close=hist["Close"], name="Price"
            ), row=1, col=1)

            pivots = calculate_pivot_points(hist)
            for label, val in pivots.items():
                fig.add_hline(y=val, line_dash="dot",
                               line_color="green" if "S" in label else ("red" if "R" in label else "gray"),
                               annotation_text=label, row=1, col=1)

            fig.add_trace(go.Scatter(x=hist.index, y=result["rsi"], name="RSI", line=dict(color="purple")), row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

            fig.add_trace(go.Scatter(x=hist.index, y=result["macd_line"], name="MACD", line=dict(color="blue")), row=3, col=1)
            fig.add_trace(go.Scatter(x=hist.index, y=result["signal_line"], name="Signal", line=dict(color="orange")), row=3, col=1)
            fig.add_trace(go.Bar(x=hist.index, y=result["macd_hist"], name="Histogram"), row=3, col=1)

            fig.update_layout(height=850, xaxis_rangeslider_visible=False, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

            # ---- Pivot table ----
            st.subheader("Pivot Table — Support & Resistance")
            st.dataframe(pivot_table_multi_timeframe(hist), use_container_width=True)

            # ---- Indicators & mean reversion ----
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Technical Snapshot")
                st.write(f"**RSI (14):** {result['rsi'].iloc[-1]:.2f}")
                st.write(f"**MACD Line:** {result['macd_line'].iloc[-1]:.2f} | **Signal:** {result['signal_line'].iloc[-1]:.2f}")
                st.write(f"**ADX (14):** {result['adx'].iloc[-1]:.2f}  (+DI: {result['plus_di'].iloc[-1]:.1f}, -DI: {result['minus_di'].iloc[-1]:.1f})")
                st.write(f"**Mean-Reversion Z-Score (20d):** {result['z_latest']:.2f}")
                st.info(f"**Condition:** {result['mr_condition']}")

            with col2:
                st.subheader("Fundamental Snapshot")
                fdf = pd.DataFrame(list(fundamentals.items()), columns=["Metric", "Value"])
                st.dataframe(fdf, use_container_width=True, hide_index=True)

            # ---- AI recommendation ----
            st.subheader("🤖 AI Smartness Recommendation (Rule-Based, No API)")
            color = {"STRONG BUY": "green", "BUY": "green", "HOLD": "orange",
                     "SELL": "red", "STRONG SELL": "red"}[result["verdict"]]
            st.markdown(f"### Verdict: :{color}[{result['verdict']}]  (Score: {result['score']})")
            for r in result["reasons"]:
                st.write(f"- {r}")

# --------------------------------------------------------------------------------
# TAB 2: PORTFOLIO ANALYSIS
# --------------------------------------------------------------------------------
with tab2:
    st.subheader("Upload Your Portfolio")
    st.caption("CSV must contain columns: **Ticker, Quantity, BuyPrice**")

    sample = pd.DataFrame({
        "Ticker": ["RELIANCE.NS", "TCS.NS", "INFY.NS"],
        "Quantity": [10, 5, 8],
        "BuyPrice": [2500, 3600, 1500],
    })
    csv_buffer = io.StringIO()
    sample.to_csv(csv_buffer, index=False)
    st.download_button("⬇️ Download sample CSV template", csv_buffer.getvalue(),
                        file_name="portfolio_template.csv", mime="text/csv")

    uploaded_file = st.file_uploader("Upload portfolio CSV", type=["csv"])

    confidence_choice = st.selectbox("VaR Confidence Level", [0.90, 0.95, 0.99], index=1)
    var_window = st.selectbox("Historical Return Window", ["6mo", "1y", "2y", "5y", "max"], index=1)

    if uploaded_file is not None:
        try:
            pf = pd.read_csv(uploaded_file)
            pf.columns = [c.strip() for c in pf.columns]
            required_cols = {"Ticker", "Quantity", "BuyPrice"}
            if not required_cols.issubset(set(pf.columns)):
                st.error(f"CSV must contain columns: {required_cols}")
            else:
                with st.spinner("Running live analysis on your portfolio..."):
                    rows = []
                    price_history = {}
                    for _, r in pf.iterrows():
                        ticker = str(r["Ticker"]).strip()
                        qty = float(r["Quantity"])
                        buy_price = float(r["BuyPrice"])

                        result = analyze_ticker(ticker)
                        if result is None:
                            st.warning(f"Skipping {ticker} — could not fetch data.")
                            continue

                        current_price = result["current_price"]
                        market_value = qty * current_price
                        invested_value = qty * buy_price
                        pnl = market_value - invested_value
                        pnl_pct = (pnl / invested_value * 100) if invested_value else 0

                        rows.append({
                            "Ticker": ticker, "Quantity": qty, "BuyPrice": buy_price,
                            "CurrentPrice": round(current_price, 2),
                            "InvestedValue": round(invested_value, 2),
                            "MarketValue": round(market_value, 2),
                            "PnL": round(pnl, 2), "PnL%": round(pnl_pct, 2),
                            "Recommendation": result["verdict"], "AI_Score": result["score"],
                        })

                        hist_window = fetch_history(ticker, var_window)
                        if not hist_window.empty:
                            price_history[ticker] = hist_window["Close"].pct_change().dropna()

                    if not rows:
                        st.error("No valid tickers found in the uploaded file.")
                    else:
                        pf_result = pd.DataFrame(rows)
                        total_market_value = pf_result["MarketValue"].sum()
                        pf_result["Weight"] = pf_result["MarketValue"] / total_market_value

                        # ---- Portfolio summary ----
                        total_invested = pf_result["InvestedValue"].sum()
                        total_pnl = pf_result["PnL"].sum()
                        total_pnl_pct = (total_pnl / total_invested * 100) if total_invested else 0

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Invested Value", f"{total_invested:,.2f}")
                        c2.metric("Current Value", f"{total_market_value:,.2f}")
                        c3.metric("Total P&L", f"{total_pnl:,.2f}")
                        c4.metric("P&L %", f"{total_pnl_pct:.2f}%")

                        st.subheader("Live Portfolio Holdings")
                        st.dataframe(pf_result, use_container_width=True, hide_index=True)

                        # ---- Build weighted portfolio return series ----
                        returns_df = pd.DataFrame(price_history)
                        returns_df = returns_df.dropna(how="all")
                        weights_map = dict(zip(pf_result["Ticker"], pf_result["Weight"]))

                        aligned_weights = pd.Series({t: weights_map.get(t, 0) for t in returns_df.columns})
                        if aligned_weights.sum() > 0:
                            aligned_weights = aligned_weights / aligned_weights.sum()
                        portfolio_returns = (returns_df.fillna(0) * aligned_weights).sum(axis=1)

                        # ---- VaR ----
                        st.subheader(f"📉 Value at Risk (VaR) — {int(confidence_choice*100)}% Confidence")
                        var_results = calculate_var(portfolio_returns, total_market_value, confidence_choice)

                        v1, v2 = st.columns(2)
                        with v1:
                            st.markdown("**Historical Simulation Method**")
                            st.write(f"Downside VaR (1-day): **{var_results['hist_downside_value']:,.2f}** "
                                     f"({var_results['hist_downside_pct']*100:.2f}%)")
                            st.write(f"Upside potential (1-day): **{var_results['hist_upside_value']:,.2f}** "
                                     f"({var_results['hist_upside_pct']*100:.2f}%)")
                        with v2:
                            st.markdown("**Parametric (Variance-Covariance) Method**")
                            st.write(f"Downside VaR (1-day): **{var_results['param_downside_value']:,.2f}** "
                                     f"({var_results['param_downside_pct']*100:.2f}%)")
                            st.write(f"Upside potential (1-day): **{var_results['param_upside_value']:,.2f}** "
                                     f"({var_results['param_upside_pct']*100:.2f}%)")

                        st.caption(
                            "VaR is a 1-day estimate. Downside VaR = maximum expected loss at the given "
                            "confidence level; Upside VaR = corresponding potential gain (mirror estimate)."
                        )

                        # Portfolio return distribution chart
                        fig2 = go.Figure()
                        fig2.add_trace(go.Histogram(x=portfolio_returns * 100, nbinsx=50, name="Daily Returns %"))
                        fig2.add_vline(x=var_results["hist_downside_pct"] * 100, line_color="red",
                                       annotation_text="Downside VaR")
                        fig2.add_vline(x=var_results["hist_upside_pct"] * 100, line_color="green",
                                       annotation_text="Upside VaR")
                        fig2.update_layout(title="Portfolio Daily Return Distribution",
                                            xaxis_title="Daily Return (%)", yaxis_title="Frequency", height=400)
                        st.plotly_chart(fig2, use_container_width=True)

                        # ---- AI portfolio suggestions ----
                        st.subheader("🤖 AI Smartness — Suggested Portfolio Changes (No API)")
                        for s in portfolio_ai_suggestion(pf_result):
                            st.write(s)

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("Upload a CSV file to see live portfolio analysis, VaR, and AI rebalancing suggestions.")

st.markdown("---")
st.caption(
    "⚠️ Disclaimer: This tool is for educational purposes only and does not constitute financial advice. "
    "All recommendations are generated via transparent rule-based logic, not a licensed advisor or LLM API."
)
