"""
Stock Analysis – Streamlit app.
Run from terminal:  streamlit run app.py
"""
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from utils import (
    get_fx_rate,
    get_price_local,
    get_prices_batch,
    get_prices_via_chart_api,
    _yahoo_session,
    compute_moving_averages,
    plot_moving_averages,
    get_history,
    latest_vs_ma_label,
    compute_volatility,
    compute_volatility_from_price_history,
    plot_volatility,
    plot_pe_ratio,
    beta_values,
    plot_beta,
    compute_sharpe_ratio,
    compute_rsi,
    compute_macd,
)

st.set_page_config(page_title="Stock Analysis", page_icon=":chart_with_upwards_trend:")
st.title("📊 Financial Performance Analysis")
st.markdown("🧾 Upload a CSV of your holdings to view gains and prices, plus recommendations 🤖")
st.markdown("## 📁 Upload your CSV file")
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])


if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "flag" not in st.session_state:
    st.session_state.flag = False
if "vol_flag" not in st.session_state:
    st.session_state.vol_flag = False
if "pe_flag" not in st.session_state:
    st.session_state.pe_flag = False
if "sharpe_flag" not in st.session_state:
    st.session_state.sharpe_flag = False
if "rsi_flag" not in st.session_state:
    st.session_state.rsi_flag = False
if "macd_flag" not in st.session_state:
    st.session_state.macd_flag = False

if uploaded_file is not None and not st.session_state.data_loaded:
    import pandas as pd
    raw = pd.read_csv(uploaded_file)
    raw.columns = raw.columns.str.strip()
    st.session_state.df = raw
    st.session_state.data_loaded = True

# Required CSV columns (names after stripping whitespace)
REQUIRED_COLUMNS = ["Asset", "Ticker", "Currency Yahoo", "Units", "Purchase Price", "Value Last Update"]

# Start the analysis (all heavy imports here so first paint is instant)
if st.session_state.data_loaded:
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from utils import get_fx_rate, get_price_local, get_prices_batch, get_prices_via_chart_api, _yahoo_session
    import yfinance as yf
    
    df = st.session_state.df.copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"⚠️ CSV is missing required columns: **{', '.join(missing)}**. Expected: {', '.join(REQUIRED_COLUMNS)}")
        st.code("Asset, Ticker, Currency Yahoo, Units, Purchase Price, Value Last Update", language="text")
    else:
        # Create the tabs
        tab1, tab2, tab3, tab4 = st.tabs(["💹 Gains", "🔄 Stock updates", "📥 Export data", "📉 Stock analysis"])
        with tab1:
            for col in ["Units", "Purchase Price", "Value Last Update"]:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

            # Only fetch prices when user clicks — keeps page load instant, no white screen
            if "load_prices" not in st.session_state:
                st.session_state.load_prices = False
            if st.button("Load current prices 🔎", key="btn_load_prices"):
                st.session_state.load_prices = True

            if st.session_state.load_prices:
                with st.spinner("⏳ Loading prices…"):
                    try:
                        session = _yahoo_session()
                        fx_cache = {}
                        for fx in df["Currency Yahoo"].dropna().unique():
                            fx_cache[fx] = 1.0 if fx == "EUR" else get_fx_rate(fx, session=session)
                        tickers_uniq = df["Ticker"].astype(str).str.strip().unique().tolist()
                        prices_native = get_prices_batch(tickers_uniq, session=session)
                        if not prices_native:
                            prices_native = get_prices_via_chart_api(tickers_uniq, session=session)

                        def _price_eur(row):
                            t = str(row["Ticker"]).strip()
                            native = prices_native.get(t, np.nan)
                            if pd.isna(native) or native <= 0:
                                return get_price_local(row, fx_cache, session=session)
                            rate = fx_cache.get(row["Currency Yahoo"], np.nan)
                            return np.nan if (pd.isna(rate) or rate <= 0) else native * rate

                        df["Price Today (EUR)"] = df.apply(_price_eur, axis=1)
                    except Exception as e:
                        df["Price Today (EUR)"] = np.nan
                        st.warning(f"⚠️ Could not load prices: {e}")
            else:
                df["Price Today (EUR)"] = np.nan
                st.info("👉 Click **Load current prices 🔎** to refresh prices.")

            # Value and gains (all in EUR for consistency)
            # Value Today = current price × units held
            df["Value Today (EUR)"] = df["Price Today (EUR)"] * df["Units"]
            # Gain since Last Update = value now minus value at last update
            df["Gain since Last Update (EUR)"] = df["Value Today (EUR)"] - df["Value Last Update"]
            # Cost basis = units × average purchase price; gain = value now minus cost basis
            cost_basis = df["Units"] * df["Purchase Price"]
            df["Gain since Purchase (EUR)"] = df["Value Today (EUR)"] - cost_basis
            # Percent gains (avoid division by zero)
            value_last = df["Value Last Update"].replace(0, np.nan)
            cost_basis_safe = cost_basis.replace(0, np.nan)
            df["Gain since Last Update (%)"] = (df["Gain since Last Update (EUR)"] / value_last * 100).replace([np.inf, -np.inf], np.nan)
            df["Gain since Purchase (%)"] = (df["Gain since Purchase (EUR)"] / cost_basis_safe * 100).replace([np.inf, -np.inf], np.nan)

            if df["Price Today (EUR)"].isna().all():
                tickers_in_file = ", ".join(df["Ticker"].astype(str).str.strip().unique().tolist())
                st.warning(
                    "⚠️ Could not fetch current prices for any ticker. Your CSV uses: **" + tickers_in_file + "**. "
                    "Each **Ticker** must be a Yahoo Finance symbol (e.g. AAPL, MSFT, GOOGL, BTC-EUR, ETH-USD). "
                    "Look up symbols at [finance.yahoo.com](https://finance.yahoo.com/lookup)."
                )
            elif df["Price Today (EUR)"].isna().any():
                failed = df.loc[df["Price Today (EUR)"].isna(), "Ticker"].unique().tolist()
                st.info("ℹ️ No price found for: **" + ", ".join(str(t) for t in failed) + "**. Other tickers loaded.")

            # Totals row: sum EUR gains; total % = portfolio return (total gain / total cost), not sum of %
            total_cost = cost_basis.sum()
            total_gain_last = df["Gain since Last Update (EUR)"].sum()
            total_gain_purchase = df["Gain since Purchase (EUR)"].sum()
            total_gain_pct = (total_gain_purchase / total_cost * 100) if total_cost and abs(total_cost) > 1e-9 else 0.0
            totals = {
                "Asset": "Total",
                "Ticker": "",
                "Gain since Last Update (EUR)": float(total_gain_last),
                "Gain since Purchase (EUR)": float(total_gain_purchase),
                "Gain since Purchase (%)": float(total_gain_pct),
            }

            gain_cols = ["Gain since Last Update (EUR)", "Gain since Purchase (EUR)", "Gain since Purchase (%)"]
            columns = ["Asset", "Ticker"] + gain_cols
            report = pd.concat([df[columns], pd.DataFrame([totals])], ignore_index=True)


            

            def _color_gains(val):
                if pd.isna(val):
                    return ""
                try:
                    v = float(val)
                    if v > 0:
                        return "color: #0d7a0d; font-weight: bold;"  # green
                    if v < 0:
                        return "color: #c00; font-weight: bold;"      # red
                except (TypeError, ValueError):
                    pass
                return ""

            styled = (
                report.style.format("{:,.2f}", subset=gain_cols, na_rep="—")
                .apply(lambda s: [_color_gains(v) for v in s], subset=gain_cols)
            )
            today = datetime.now().strftime("%Y-%m-%d")
            st.markdown(f"### 📈 Snapshot of financial performance — {today}")
            st.dataframe(styled, use_container_width=True)
            st.caption("💡 Gain since Last Update = value today vs value at last update. Gain since Purchase = value today vs cost (Units × Purchase Price).")

            # Keep session copy in sync with computed columns (Price Today, gains, etc.) for Export tab
            st.session_state.df = df.copy()

            ### Tab2 
        with tab2:
            # Ask if there is any update
            update = st.radio("📝 Any updates to your portfolio?", ["Yes", "No"], horizontal=True)
            if update == "Yes":
                st.markdown("## 📝 Stock Asset Details")
                selected_asset = st.selectbox("🎯 Select an asset", st.session_state.df["Asset"].unique().tolist())
                
                # Ask for the units and price
                changed_units = st.number_input(
                    "🔢 Units bought (+) or sold (−), e.g. 2 or −2:",
                    value=0.0,
                    step=0.01,
                    format="%.2f",
                    help="➕ Positive = bought · ➖ Negative = sold",
                )
                new_purchase_price = st.number_input(
                    "💶 Purchase price per unit (EUR):",
                    min_value=0.0,
                    value=0.0,
                    step=0.01,
                    format="%.2f",
                )    
                
                if st.button("💾 Update asset"):
                    if selected_asset and changed_units != 0 and new_purchase_price > 0:
                        # Update units and average purchase price
                        idx = st.session_state.df[st.session_state.df["Asset"] == selected_asset].index[0]
                        old_units = st.session_state.df.at[idx, "Units"]
                        st.session_state.df.at[idx, "Units"] = old_units + changed_units

                        # Update the average purchase price
                        old_purchase_price = st.session_state.df.at[idx, "Purchase Price"]
                        st.session_state.df.at[idx, "Purchase Price"] = (old_purchase_price * old_units + changed_units * new_purchase_price) / (old_units + changed_units)

                        st.success(
                            f"✅ Updated **{selected_asset}** — {old_units + changed_units} units @ "
                            f"{st.session_state.df.at[idx, 'Purchase Price']}"
                        )

                    else:
                        st.error("📝 Please fill in all fields and select an asset to update.")
            # Add new assets to the portfolio
            new_asset = st.radio("➕ Add a brand-new holding?", ["Yes", "No"], horizontal=True)
            if new_asset == "Yes":
                st.markdown("## 📝 New Asset Details")
                asset_name = st.text_input("🏷️ Asset name")
                ticker = st.text_input("🔤 Yahoo ticker (e.g. AAPL)")
                currency = st.selectbox("💱 Currency (Yahoo)", ["EUR", "USD", "GBP", "JPY", "AUD", "CAD", "CHF", "CNY", "SEK", "NZD"], index=0)
                units = st.number_input("🔢 Units", min_value=0.000001, step=0.000001)
                purchase_price = st.number_input("💶 Purchase price (per unit)", min_value=0.0, step=0.000001)

                if st.button("➕ Add asset"):
                    if asset_name and ticker and currency and units > 0 and purchase_price > 0:
                        stock = yf.Ticker(ticker)
                        info = stock.info
                        if "shortName" in info:
                            new_row = {
                                "Asset": asset_name,
                                "Ticker": ticker,
                                "Currency Yahoo": currency,
                                "Units": units,
                                "Purchase Price": purchase_price,
                                "Currency Purchase": "EUR",
                                "Price Last Update": np.nan,
                                "Date Last Update": np.nan,
                                "Value Last Update": np.nan,
                                "Profit Last Update": np.nan
                            }
                            st.session_state.df = pd.concat([st.session_state.df, pd.DataFrame([new_row])], ignore_index=True)
                            st.success(f"➕ Added '{asset_name}' to portfolio.")
                        else:
                            st.error("🔍 Ticker not found — check the symbol on Yahoo Finance.")
                    else:
                        st.error("📝 Please fill in every field with valid numbers before adding.")

        with tab3:
            st.markdown("### 📥 Export Data")
            # Show selected data
            selected_data = st.session_state.df.iloc[:, :10]
            st.dataframe(selected_data, use_container_width=True)
            # Download the selected data
            today_export = datetime.now().strftime("%Y-%m-%d")
            export_df = st.session_state.df.copy()
            if "Price Today (EUR)" in export_df.columns:
                export_df["Price Last Update"] = export_df["Price Today (EUR)"]
            export_df["Date Last Update"] = today_export
            n_cols = min(10, export_df.shape[1])
            csv_bytes = export_df.iloc[:, :n_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download CSV",
                data=csv_bytes,
                file_name=f"assets_{today_export}.csv",
                mime="text/csv",
            )
            st.caption("💡 Export uses the first 10 columns of your portfolio table (including latest prices if loaded).")

        with tab4:
            st.markdown("### 📉 Stock analysis")
            subtab1, subtab2, subtab3, subtab4, subtab5, subtab6, subtab7 = st.tabs(
                ["Moving Average", "Volatility", "P/E Ratio", "Beta", "Sharpe Ratio", "RSI", "MACD"]
            )
            with subtab1:
                if st.button("📊 Analyze holdings", key="btn_stock_analyze"):
                    st.session_state.flag = True
                st.markdown(
                    """
#### 📈 Moving averages — how to read the chart

- **What this tab does:** For each holding it loads **daily closing prices** (~1 year), computes **MA50, MA100, and MA200**, plots them against price, and shows whether the latest close is **above or below** each average.
- **MA50 (short-term):** Tracks the last ~50 trading days. It reacts quickly; use it for near-term trend and support/resistance.
- **MA100 (medium-term):** Smoother than the 50; helps filter noise and see the intermediate trend.
- **MA200 (long-term):** A common benchmark for the broader trend. Price staying above it is often read as strength; sustained time below as weakness.

**📍 When averages cross each other**

- **Shorter MA crosses above a longer MA** (e.g. 50 above 100 or 200): Often interpreted as a **bullish** shift—recent prices are outperforming the longer average (sometimes called a “golden cross” ✨ when 50 crosses above 200).
- **Shorter MA crosses below a longer MA**: Often interpreted as a **bearish** shift—momentum is weakening vs. the longer trend (sometimes called a “death cross” ⚡ for 50 below 200).
- **Lines bunch together:** Usually means a **range or consolidation** ↔️—trend signals are weaker until price breaks with the MAs fanning out again.

*⏪ Moving averages are backward-looking; crosses can lag real turns and work better as context than as standalone buy/sell rules.*
"""
                )
                if not st.session_state.flag:
                    st.info("📌 Click **📊 Analyze holdings** above to load charts for each ticker.")
                else:
                    for ticker in st.session_state.df["Ticker"].astype(str).str.strip().unique():
                        price_history, latest = compute_moving_averages(ticker)
                        if price_history is None:
                            st.warning(f"📡 Could not load historical data for **{ticker}**.")
                            continue
                        st.markdown(f"##### {ticker} 📊")
                        fig = plot_moving_averages(price_history, ticker)
                        if fig is not None:
                            st.pyplot(fig, use_container_width=True)
                        if latest is not None:
                            lp = latest["latest_price"]
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Spot 💹", f"{lp:.2f}" if pd.notna(lp) else "—")
                            c2.metric("MA50", f"{latest['ma50']:.2f}" if pd.notna(latest["ma50"]) else "—")
                            c3.metric("MA100", f"{latest['ma100']:.2f}" if pd.notna(latest["ma100"]) else "—")
                            c4.metric("MA200", f"{latest['ma200']:.2f}" if pd.notna(latest["ma200"]) else "—")
                            tag_icon = {"Above": "📈", "Below": "📉", "Equal": "⚖️", "n/a": "❔"}
                            rows = []
                            for label, key in (("MA50", "ma50"), ("MA100", "ma100"), ("MA200", "ma200")):
                                ma = latest[key]
                                tag = latest_vs_ma_label(lp, ma)
                                val = f"{ma:.2f}" if pd.notna(ma) else "—"
                                icon = tag_icon.get(tag, "")
                                rows.append(f"- **{label}:** {val} — spot vs MA: **{tag}** {icon}")
                            st.markdown("\n".join(rows))
            with subtab2:
                st.markdown("##### Key points")
                st.markdown(
                    """
- **Volatility** measures how much a stock’s price fluctuates. 📈
- **Higher volatility** = higher risk and potential reward. ⚡
- **Lower volatility** = more stable, less dramatic moves. 🛡️
- **Compare volatility** across stocks to assess risk. 🔍
- Use **rolling volatility** to spot changes in market behavior. 🔄
- **What this tab does:** After you click the button, it uses each ticker’s **daily returns** to compute **annualized rolling volatility (%)** (latest value per name), shows a **portfolio bar chart**, and optional **per-ticker time series** in the expander.
"""
                )
                if st.button("📊 Show portfolio volatility", key="btn_vol_analyze"):
                    st.session_state.vol_flag = True
                if not st.session_state.vol_flag:
                    st.caption("Click **Show portfolio volatility** to load latest vol per ticker and the comparison chart.")
                else:
                    vol_summary = {}
                    for ticker in st.session_state.df["Ticker"].astype(str).str.strip().unique():
                        price_history, _ = get_history(ticker)
                        if price_history is None or price_history.empty:
                            continue
                        v = compute_volatility_from_price_history(price_history)
                        if v is not None:
                            vol_summary[ticker] = v
                    if vol_summary:
                        st.markdown("##### Latest volatility by ticker")
                        for t, v in vol_summary.items():
                            st.markdown(
                                f"- **Ticker:** {t} — **Latest volatility:** **{v:.1f}%** 📉"
                            )
                        st.markdown("---")
                        fig_vol, ax_v = plt.subplots(figsize=(10, 5))
                        tickers_ord = list(vol_summary.keys())
                        vals = [vol_summary[t] for t in tickers_ord]
                        x = np.arange(len(tickers_ord))
                        ax_v.bar(x, vals, color="#7EC8E3", edgecolor="white", linewidth=0.5)
                        ax_v.set_xticks(x)
                        ax_v.set_xticklabels(tickers_ord, rotation=45, ha="right")
                        ax_v.set_title("Portfolio Tickers Volatility")
                        ax_v.set_xlabel("Ticker")
                        ax_v.set_ylabel("Volatility (%)")
                        ymax = max(vals) * 1.12 if vals else 40.0
                        ax_v.set_ylim(0, max(ymax, 5.0))
                        ax_v.grid(axis="y", color="#d0d0d0", linestyle="-", linewidth=0.8, alpha=0.9)
                        ax_v.set_axisbelow(True)
                        fig_vol.tight_layout()
                        st.pyplot(fig_vol, use_container_width=True)
                        with st.expander("📈 Per-ticker rolling volatility (time series)"):
                            for ticker in tickers_ord:
                                ph, _ = get_history(ticker)
                                if ph is None or ph.empty:
                                    continue
                                st.markdown(f"**{ticker}**")
                                fig_t = plot_volatility(ph, ticker)
                                if fig_t is not None:
                                    st.pyplot(fig_t, use_container_width=True)
                    else:
                        st.warning("📡 Could not compute volatility for any ticker. Check tickers and try again.")
            with subtab3:
                st.markdown("##### P/E Ratio")
                st.markdown("**Key points about the P/E ratio**")
                st.markdown(
                    """
- **P/E** links **price to earnings** — a higher multiple can mean stronger growth expectations or a richer valuation.
- **No P/E** here means **non-positive trailing EPS**, unknown earnings data, or holdings like **ETFs / crypto** where a classic multiple does not apply. **Forward P/E is not used**, so a stock cannot appear on the chart based on expected profits alone while still losing money on a trailing basis.
- **What this tab does:** Fetches **Yahoo fundamentals** per ticker, keeps only names with a **valid trailing-style P/E** and **positive trailing EPS** (per your rules), **warns** on excluded tickers, then plots a **portfolio P/E bar chart**.
"""
                )
                if st.button("📊 Show portfolio P/E ratios", key="btn_pe_analyze"):
                    st.session_state.pe_flag = True
                if not st.session_state.pe_flag:
                    st.caption(
                        "Click **Show portfolio P/E ratios** to load **trailing** P/E from Yahoo per ticker. "
                        "Only tickers with **positive TTM earnings** (positive trailing EPS) appear in the chart; "
                        "others are listed as warnings."
                    )
                else:
                    with st.spinner("⏳ Loading P/E ratios…"):
                        fig_pe, pe_summary, pe_missing = plot_pe_ratio(st.session_state.df)
                    for t in pe_missing:
                        st.warning(
                            f"Warning: the ticker **{t}** has no P/E Ratio (negative earnings, ETF or Crypto)."
                        )
                    if pe_summary:
                        st.markdown("##### Latest P/E by ticker")
                        for t, pe in pe_summary.items():
                            st.markdown(f"- **Ticker:** {t} — **P/E:** **{pe:.1f}**")
                        st.markdown("---")
                    if fig_pe is not None:
                        st.pyplot(fig_pe, use_container_width=True)
                    elif pe_missing:
                        st.warning(
                            "Could not draw a P/E chart — no tickers had a positive **trailing** P/E with **positive TTM EPS**."
                        )
                    else:
                        st.warning("No tickers found in the portfolio to analyze.")
            with subtab4:
                st.markdown("##### Beta")
                st.markdown("##### Key points")
                st.markdown(
                    """
- **Beta** summarizes how sensitive a stock has been **vs. the overall market** (often anchored near **1** for large US names vs. a broad US index).
- **Beta above ~1** often means **larger swings** than the market on average; **below ~1** often means **smaller swings** (still not guaranteed in every period).
- **Not a full risk picture:** It ignores company-specific news, liquidity, and non-market risks. **ETFs, funds, and international listings** can have betas that are harder to interpret.
- **What this tab does:** Reads **beta** from Yahoo’s `info` for each portfolio ticker and shows a **side-by-side bar chart** so you can compare market sensitivity across holdings.
"""
                )
                betas = {}
                for ticker in st.session_state.df["Ticker"].astype(str).str.strip().unique():
                    beta = beta_values(ticker)
                    if pd.notna(beta):
                        betas[ticker] = beta

                if betas:
                    st.markdown("##### Latest beta by ticker")
                    for ticker, beta in betas.items():
                        st.markdown(f"- **Ticker:** {ticker} — **Beta:** **{beta:.2f}**")
                    st.markdown("---")
                    fig_beta = plot_beta(betas)
                    if fig_beta is not None:
                        st.pyplot(fig_beta, use_container_width=True)
                else:
                    st.warning("No beta values were available for the current portfolio tickers.")
            with subtab5:
                st.markdown("##### Sharpe Ratio")
                st.markdown("##### Key points")
                st.markdown(
                    """
- **Sharpe ratio** compares **excess return** (return above a **risk-free rate**) to **volatility**. Higher values often mean **more return per unit of risk**, over the window you measure.
- **This app:** Uses **daily returns** from ~1 year of history, assumes **risk-free rate ≈ 0** unless you change the code, and **annualizes** with √250 trading days.
- **Caveats:** Very sensitive to the **time window**; a bad month can dominate. Compare Sharpe **across similar periods** and asset types, not as a single “score” forever.
- **What this tab does:** Computes an **annualized Sharpe** per ticker, lists the values, and plots a **portfolio bar chart** (green if ≥ 0, red if negative).
"""
                )
                if st.button("📊 Show portfolio Sharpe ratios", key="btn_sharpe_analyze"):
                    st.session_state.sharpe_flag = True
                if not st.session_state.sharpe_flag:
                    st.caption("Click to compute annualized Sharpe ratio per ticker.")
                else:
                    sharpe_summary = {}
                    for ticker in st.session_state.df["Ticker"].astype(str).str.strip().unique():
                        s = compute_sharpe_ratio(ticker)
                        if s is not None:
                            sharpe_summary[ticker] = s
                    if sharpe_summary:
                        st.markdown("##### Latest Sharpe ratio by ticker")
                        for t, s in sharpe_summary.items():
                            st.markdown(f"- **Ticker:** {t} — **Sharpe:** **{s:.2f}**")
                        st.markdown("---")
                        fig_sh, ax_s = plt.subplots(figsize=(10, 5))
                        tks = list(sharpe_summary.keys())
                        vals = [sharpe_summary[t] for t in tks]
                        x = np.arange(len(tks))
                        colors = ["#2ECC71" if v >= 0 else "#E74C3C" for v in vals]
                        ax_s.bar(x, vals, color=colors, edgecolor="white", linewidth=0.5)
                        ax_s.axhline(0, color="#666666", linewidth=1)
                        ax_s.set_xticks(x)
                        ax_s.set_xticklabels(tks, rotation=45, ha="right")
                        ax_s.set_title("Portfolio Tickers Sharpe Ratio")
                        ax_s.set_xlabel("Ticker")
                        ax_s.set_ylabel("Sharpe Ratio")
                        ax_s.grid(axis="y", color="#d0d0d0", linestyle="-", linewidth=0.8, alpha=0.9)
                        ax_s.set_axisbelow(True)
                        fig_sh.tight_layout()
                        st.pyplot(fig_sh, use_container_width=True)
                    else:
                        st.warning("Could not compute Sharpe ratio for any ticker.")
            with subtab6:
                st.markdown("##### RSI")
                st.markdown("##### Key points")
                st.markdown(
                    """
- **RSI (Relative Strength Index)** is a **momentum oscillator** from 0–100 based on recent gains vs. losses in price (here: **14-day** smoothing).
- **High RSI (often near 70+)** can mean **strong recent buying**; some traders treat that zone as **“overbought”** (not automatic sell—trends can stay stretched).
- **Low RSI (often near 30−)** can mean **weak recent price action**; some treat it as **“oversold”** (not automatic buy—falling stocks can stay oversold).
- **What this tab does:** Computes **RSI over time** for each ticker, shows the **latest RSI** in a list, and plots **full RSI charts** with **30 / 70** reference lines in the expander.
"""
                )
                if st.button("📊 Show portfolio RSI", key="btn_rsi_analyze"):
                    st.session_state.rsi_flag = True
                if not st.session_state.rsi_flag:
                    st.caption("Click to compute and plot RSI per ticker.")
                else:
                    rsi_summary = {}
                    for ticker in st.session_state.df["Ticker"].astype(str).str.strip().unique():
                        rsi = compute_rsi(ticker)
                        if rsi is not None and not rsi.empty and pd.notna(rsi.iloc[-1]):
                            rsi_summary[ticker] = (float(rsi.iloc[-1]), rsi)
                    if rsi_summary:
                        st.markdown("##### Latest RSI by ticker")
                        for t, (rv, _) in rsi_summary.items():
                            st.markdown(f"- **Ticker:** {t} — **RSI:** **{rv:.1f}**")
                        st.markdown("---")
                        with st.expander("📈 RSI time series"):
                            for t, (_, series) in rsi_summary.items():
                                fig_r, ax_r = plt.subplots(figsize=(10, 4))
                                ax_r.plot(series.index, series.values, color="#F39C12", label="RSI (14)")
                                ax_r.axhline(70, color="#E74C3C", linestyle="--", linewidth=1, label="Overbought (70)")
                                ax_r.axhline(30, color="#3498DB", linestyle="--", linewidth=1, label="Oversold (30)")
                                ax_r.set_title(f"{t} — RSI (14)")
                                ax_r.set_xlabel("Date")
                                ax_r.set_ylabel("RSI")
                                ax_r.set_ylim(0, 100)
                                ax_r.grid(True, alpha=0.3)
                                ax_r.legend(loc="upper left")
                                fig_r.tight_layout()
                                st.pyplot(fig_r, use_container_width=True)
                    else:
                        st.warning("Could not compute RSI for any ticker.")
            with subtab7:
                st.markdown("##### MACD")
                st.markdown("##### Key points")
                st.markdown(
                    """
- **MACD** blends **trend and momentum**: it compares a **faster EMA (12)** of price to a **slower EMA (26)**, then smooths that difference with a **signal line (9)**.
- **MACD line above the signal** is often read as **bullish momentum**; **below** as **bearish**. **Histogram** (MACD − signal) shows whether that gap is **widening or shrinking**.
- **Crossovers** (MACD crossing signal) are widely watched but **lag** price; they work best as **context** with trend and risk checks.
- **What this tab does:** Builds **MACD (12,26,9)** from daily closes for each ticker and plots **MACD, signal, and histogram** over time in the expander.
"""
                )
                if st.button("📊 Show portfolio MACD", key="btn_macd_analyze"):
                    st.session_state.macd_flag = True
                if not st.session_state.macd_flag:
                    st.caption("Click to compute and plot MACD per ticker.")
                else:
                    macd_data = {}
                    for ticker in st.session_state.df["Ticker"].astype(str).str.strip().unique():
                        m = compute_macd(ticker)
                        if m is not None and not m.empty:
                            macd_data[ticker] = m
                    if macd_data:
                        with st.expander("📈 MACD time series"):
                            for t, m in macd_data.items():
                                fig_m, ax_m = plt.subplots(figsize=(10, 4))
                                ax_m.plot(m.index, m["MACD"], label="MACD", color="#1F77B4")
                                ax_m.plot(m.index, m["Signal"], label="Signal", color="#FF7F0E")
                                ax_m.bar(m.index, m["Histogram"], label="Histogram", color="#95A5A6", alpha=0.4)
                                ax_m.axhline(0, color="#666666", linewidth=1)
                                ax_m.set_title(f"{t} — MACD (12, 26, 9)")
                                ax_m.set_xlabel("Date")
                                ax_m.set_ylabel("Value")
                                ax_m.grid(True, alpha=0.3)
                                ax_m.legend(loc="upper left")
                                fig_m.tight_layout()
                                st.pyplot(fig_m, use_container_width=True)
                    else:
                        st.warning("Could not compute MACD for any ticker.")
