"""
Stock Analysis – Streamlit app.
Run from terminal with:  streamlit run app.py
Or with venv:  .\venv\Scripts\activate; streamlit run app.py
"""
import os
import sys

def _find_available_port(start=8501, end=8599):
    """Find first port in range that is not in use."""
    import socket
    for port in range(start, end + 1):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    return start  # fallback

# If someone ran "python app.py", launch Streamlit instead (avoid loop when Streamlit runs us)
if __name__ == "__main__" and os.environ.get("STREAMLIT_APP_LAUNCHER") != "1":
    import subprocess
    # Use a higher range to avoid conflicts with other Streamlit instances
    port = _find_available_port(start=9600, end=9699)
    env = {**os.environ, "STREAMLIT_APP_LAUNCHER": "1"}
    result = subprocess.call(
        [sys.executable, "-m", "streamlit", "run", __file__, f"--server.port={port}", *sys.argv[1:]],
        env=env,
    )
    sys.exit(result)

import pandas as pd
import yfinance as yf
from datetime import datetime
import numpy as np
import streamlit as st
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from utils import get_fx_rate, get_price_local, get_prices_batch, get_prices_via_chart_api, _yahoo_session

# Max time to wait for price fetch so the app never stays stuck
_PRICE_LOAD_TIMEOUT_SEC = 35

# Cached fetchers to avoid refetching on every rerun (speeds up load significantly)
@st.cache_data(ttl=3600)  # 1 hour
def _cached_fx_rate(currency: str) -> float:
    if currency == "EUR":
        return 1.0
    session = _yahoo_session()
    return get_fx_rate(currency, session=session)

@st.cache_data(ttl=300)  # 5 minutes
def _cached_prices(tickers_tuple: tuple) -> dict:
    tickers = list(tickers_tuple)
    if not tickers:
        return {}
    session = _yahoo_session()
    return get_prices_batch(tickers, session=session)

@st.cache_data(ttl=300)  # 5 minutes (fallback when batch missed a ticker)
def _cached_price_eur(ticker: str, currency: str):
    """Single ticker price in EUR; used when batch result is missing this ticker."""
    session = _yahoo_session()
    rate = _cached_fx_rate(currency)
    if rate <= 0 or pd.isna(rate):
        return np.nan
    row = {"Ticker": ticker, "Currency Yahoo": currency}
    return get_price_local(row, {currency: rate}, session=session)

# Set the Page Title and Icon (must be first Streamlit command)
st.set_page_config(page_title="Stock Analysis", page_icon=":chart_with_upwards_trend:")

# Set a Page Header
st.title("📊 Financial Performance Analysis")

# Explain what the app does
st.markdown("This app allows you to upload a CSV with your financial assets and view gains, stock prices and get IA-based recommendations")

# Upload a CSV file
st.markdown("## 📁 Upload your CSV file")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

# Check if the file is uploaded
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False

# Save uploaded file as df and continue with the analysis
if uploaded_file is not None and st.session_state.data_loaded == False:
    raw = pd.read_csv(uploaded_file)
    raw.columns = raw.columns.str.strip()
    st.session_state.df = raw
    st.session_state.data_loaded = True

# Required CSV columns (names after stripping whitespace)
REQUIRED_COLUMNS = ["Asset", "Ticker", "Currency Yahoo", "Units", "Purchase Price", "Value Last Update"]

# Start the analysis
if st.session_state.data_loaded:
    df = st.session_state.df.copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"CSV is missing required columns: **{', '.join(missing)}**. Expected: {', '.join(REQUIRED_COLUMNS)}")
        st.code("Asset, Ticker, Currency Yahoo, Units, Purchase Price, Value Last Update", language="text")
    else:
        # Create the tabs
        tab1, tab2, tab3 = st.tabs(["Gains", "Stock Updates", "Export Data"])
        with tab1:
            # Ensure numeric columns (in case CSV has strings)
            for col in ["Units", "Purchase Price", "Value Last Update"]:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

            tickers_uniq = df["Ticker"].astype(str).str.strip().unique().tolist()

            def _load_prices_and_apply():
                fx_cache = {fx: _cached_fx_rate(fx) for fx in df["Currency Yahoo"].dropna().unique()}
                prices_native = _cached_prices(tuple(tickers_uniq))

                def _price_eur(row):
                    t = str(row["Ticker"]).strip()
                    native = prices_native.get(t, np.nan)
                    if pd.isna(native) or native <= 0:
                        return _cached_price_eur(t, row["Currency Yahoo"])
                    rate = fx_cache.get(row["Currency Yahoo"], np.nan)
                    if pd.isna(rate) or rate <= 0:
                        return np.nan
                    return native * rate

                return df.apply(_price_eur, axis=1)

            with st.spinner("Loading prices and calculating gains…"):
                try:
                    with ThreadPoolExecutor(max_workers=1) as ex:
                        price_today = ex.submit(_load_prices_and_apply).result(timeout=_PRICE_LOAD_TIMEOUT_SEC)
                    df["Price Today (EUR)"] = price_today
                except FuturesTimeoutError:
                    st.error(
                        "Loading prices timed out. The app is not stuck — try **Refresh** or run again in a moment. "
                        "Yahoo can be slow; results are cached for 5 minutes once loaded."
                    )
                    df["Price Today (EUR)"] = np.nan
            df["Value Today (EUR)"] = df["Price Today (EUR)"] * df["Units"]
            # Gains in EUR since last update and purchase
            df["Gain since Last Update (EUR)"] = df["Value Today (EUR)"] - df["Value Last Update"]
            df["Gain since Purchase (EUR)"] = df["Value Today (EUR)"] - (df["Units"] * df["Purchase Price"])
            # Relative gains (%) — avoid division by zero
            value_last = df["Value Last Update"].replace(0, np.nan)
            cost_basis = (df["Units"] * df["Purchase Price"]).replace(0, np.nan)
            df["Gain since Last Update (%)"] = (df["Gain since Last Update (EUR)"] / value_last * 100).replace([np.inf, -np.inf], np.nan)
            df["Gain since Purchase (%)"] = (df["Gain since Purchase (EUR)"] / cost_basis * 100).replace([np.inf, -np.inf], np.nan)

            if df["Price Today (EUR)"].isna().all():
                tickers_in_file = ", ".join(df["Ticker"].astype(str).str.strip().unique().tolist())
                st.warning(
                    "Could not fetch current prices for any ticker. Your CSV uses: **" + tickers_in_file + "**. "
                    "Each **Ticker** must be a Yahoo Finance symbol (e.g. AAPL, MSFT, GOOGL, BTC-EUR, ETH-USD). "
                    "Look up symbols at [finance.yahoo.com](https://finance.yahoo.com/lookup)."
                )
            elif df["Price Today (EUR)"].isna().any():
                failed = df.loc[df["Price Today (EUR)"].isna(), "Ticker"].unique().tolist()
                st.info("No price found for: **" + ", ".join(str(t) for t in failed) + "**. Other tickers loaded.")

            # Totals row (aggregate %, not sum of %)
            total_value_last = df["Value Last Update"].sum()
            total_cost = (df["Units"] * df["Purchase Price"]).sum()
            total_gain_purchase = df["Gain since Purchase (EUR)"].sum()
            gain_pct = (total_gain_purchase / total_cost * 100) if total_cost and total_cost != 0 else 0.0
            totals = {
                "Asset": "Total",
                "Ticker": "",
                "Gain since Last Update (EUR)": float(df["Gain since Last Update (EUR)"].sum()),
                "Gain since Purchase (EUR)": float(total_gain_purchase),
                "Gain since Purchase (%)": float(gain_pct),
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
            st.markdown(f"### Snapshot of financial performance — {today}")
            st.dataframe(styled, use_container_width=True)
            st.caption("Gain since Last Update = value today vs value at last update. Gain since Purchase = value today vs cost (Units × Purchase Price).")

            ### Tab2 
        with tab2:
            # Ask if there is any update
            update = st.radio("Do you have any updates for the portfolio?", ["Yes", "No"], horizontal=True)
            if update == "Yes":
                st.markdown("## 📝 Stock Asset Details")
                selected_asset = st.selectbox("Select an asset", st.session_state.df["Asset"].unique().tolist())
                
                # Ask for the units and price
                changed_units = st.number_input(
                    "How many units were bought (2) / sold (-2):",
                    value=0.0,
                    step=0.01,
                    format="%.2f",
                    help="Positive = bought, negative = sold.",
                )
                new_purchase_price = st.number_input(
                    "What was the purchase price per unit (EUR):",
                    min_value=0.0,
                    value=0.0,
                    step=0.01,
                    format="%.2f",
                )    
                
                if st.button("Update Asset"):
                    if selected_asset and changed_units != 0 and new_purchase_price > 0:
                        # Update units and average purchase price
                        idx = st.session_state.df[st.session_state.df["Asset"] == selected_asset].index[0]
                        old_units = st.session_state.df.at[idx, "Units"]
                        st.session_state.df.at[idx, "Units"] = old_units + changed_units

                        # Update the average purchase price
                        old_purchase_price = st.session_state.df.at[idx, "Purchase Price"]
                        st.session_state.df.at[idx, "Purchase Price"] = (old_purchase_price * old_units + changed_units * new_purchase_price) / (old_units + changed_units)

                        st.success(f"Updated {selected_asset}:{old_units + changed_units} units @ {st.session_state.df.at[idx, 'Purchase Price']}")

                    else:
                        st.error("Please fill in all fields and select an asset to update.")

            # Add new assets to the portfolio
            new_asset = st.radio("Did you add any new assets to the portfolio? (y/n) ", ["Yes", "No"], horizontal=True)
            if new_asset == "Yes":
                st.markdown("## 📝 New Asset Details")
                asset_name = st.text_input("Asset name:")
                ticker = st.text_input("Ticker:")
                currency = st.selectbox("Currency Yahoo:", ["EUR", "USD", "GBP", "JPY", "AUD", "CAD", "CHF", "CNY", "SEK", "NZD"], index=0)
                units = st.number_input("Units: ", min_value=0.000001, step=0.000001)
                purchase_price = st.number_input("Purchase Price: ", min_value=0.0, step=0.000001)

                if st.button("Add Asset"):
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
                            st.success(f"Added '{asset_name}' to portfolio.")
                        else:
                            st.error("Ticker not found.")
                    else:
                        st.error("Please fill in all fields and select an asset to update.")
