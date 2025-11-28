# streamlit_app.py
import streamlit as st
import yfinance as yf
from datetime import datetime, timedelta
from scipy.interpolate import interp1d
import numpy as np

# ------------------------------
# Helper functions (cleaned)
# ------------------------------
def filter_dates(dates):
    today = datetime.today().date()
    cutoff_date = today + timedelta(days=45)
    parsed = []
    for s in dates:
        try:
            parsed.append(datetime.strptime(s, "%Y-%m-%d").date())
        except Exception:
            continue
    parsed = sorted(parsed)
    for i, d in enumerate(parsed):
        if d >= cutoff_date:
            arr = [dt.strftime("%Y-%m-%d") for dt in parsed[: i + 1]]
            if arr and arr[0] == today.strftime("%Y-%m-%d"):
                return arr[1:]
            return arr
    return []

def yang_zhang(price_data, window=30, trading_periods=252):
    # require Open/High/Low/Close columns
    if price_data is None or price_data.empty or len(price_data) < window:
        return None
    log_ho = np.log(price_data['High'] / price_data['Open'])
    log_lo = np.log(price_data['Low'] / price_data['Open'])
    log_co = np.log(price_data['Close'] / price_data['Open'])
    log_oc = np.log(price_data['Open'] / price_data['Close'].shift(1))
    log_cc = np.log(price_data['Close'] / price_data['Close'].shift(1))

    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    close_vol = log_cc.pow(2).rolling(window).sum() / (window - 1)
    open_vol = log_oc.pow(2).rolling(window).sum() / (window - 1)
    window_rs = rs.rolling(window).sum() / (window - 1)

    k = 0.34 / (1.34 + ((window + 1) / (window - 1)))
    yz = (open_vol + k * close_vol + (1 - k) * window_rs).pow(0.5)
    v = yz.dropna()
    if v.empty:
        return None
    return float(v.iloc[-1] * np.sqrt(trading_periods))

def build_term_structure(days, ivs):
    days = np.array(days, dtype=float)
    ivs = np.array(ivs, dtype=float)
    # remove duplicates by averaging
    unique_days, inv_idx = np.unique(days, return_inverse=True)
    if len(unique_days) != len(days):
        agg = [ivs[inv_idx == i].mean() for i in range(len(unique_days))]
        days = unique_days
        ivs = np.array(agg)
    sort_idx = days.argsort()
    days_s = days[sort_idx]
    ivs_s = ivs[sort_idx]
    spline = interp1d(days_s, ivs_s, kind='linear', fill_value='extrapolate')

    def ts(dte):
        if dte <= days_s[0]:
            return float(ivs_s[0])
        if dte >= days_s[-1]:
            return float(ivs_s[-1])
        return float(spline(dte))
    return ts

def get_current_price(stock):
    df = stock.history(period='1d')
    if df is None or df.empty:
        return None
    return float(df['Close'].iloc[-1])

def compute_recommendation(ticker):
    try:
        ticker_sym = (ticker or "").strip().upper()
        if not ticker_sym:
            return {"error": "No stock symbol provided."}
        try:
            stock = yf.Ticker(ticker_sym)
        except Exception as e:
            return {"error": f"Failed to load ticker: {e}"}
        if not getattr(stock, "options", None):
            return {"error": f"No options found for {ticker_sym}."}
        exp_dates = filter_dates(list(stock.options))
        if not exp_dates:
            return {"error": "Not enough option expiries (need at least one >=45 days)."}
        # fetch option chains
        atm_iv = {}
        straddle_price = None
        # iterate expiries (earliest first)
        for i, d in enumerate(exp_dates):
            try:
                chain = stock.option_chain(d)
            except Exception:
                continue
            calls = chain.calls
            puts = chain.puts
            if calls.empty or puts.empty:
                continue
            price = get_current_price(stock)
            if price is None:
                return {"error": "Unable to retrieve underlying price."}
            call_idx = (calls['strike'] - price).abs().idxmin()
            put_idx = (puts['strike'] - price).abs().idxmin()
            # defensive gets
            call_iv = calls.loc[call_idx].get('impliedVolatility') if 'impliedVolatility' in calls.columns else calls.loc[call_idx].get('impliedVol')
            put_iv  = puts.loc[put_idx].get('impliedVolatility') if 'impliedVolatility' in puts.columns else puts.loc[put_idx].get('impliedVol')
            if call_iv is None or put_iv is None:
                continue
            atm_iv[d] = (float(call_iv) + float(put_iv)) / 2.0
            if i == 0:
                # ATM mids
                call_bid = calls.loc[call_idx].get('bid', np.nan)
                call_ask = calls.loc[call_idx].get('ask', np.nan)
                put_bid  = puts.loc[put_idx].get('bid', np.nan)
                put_ask  = puts.loc[put_idx].get('ask', np.nan)
                if not np.isnan(call_bid) and not np.isnan(call_ask) and not np.isnan(put_bid) and not np.isnan(put_ask):
                    straddle_price = (call_bid + call_ask) / 2.0 + (put_bid + put_ask) / 2.0
        if not atm_iv:
            return {"error": "Could not compute ATM IVs."}
        today = datetime.today().date()
        dtes = []
        ivs = []
        for exp, iv in atm_iv.items():
            ed = datetime.strptime(exp, "%Y-%m-%d").date()
            dtes.append((ed - today).days)
            ivs.append(iv)
        ts = build_term_structure(dtes, ivs)
        base_dte = dtes[0]
        ts_slope_0_45 = (ts(45) - ts(base_dte)) / (45 - base_dte) if 45 != base_dte else 0.0
        hist = stock.history(period='3mo')
        yz = yang_zhang(hist)
        if yz is None or yz == 0:
            return {"error": "Insufficient history for Yang-Zhang volatility."}
        iv30_rv30 = ts(30) / yz
        avg_volume_series = hist['Volume'].rolling(30).mean().dropna()
        avg_volume_val = float(avg_volume_series.iloc[-1]) if not avg_volume_series.empty else 0.0
        expected_move = f"{round(straddle_price / price * 100, 2)}%" if straddle_price else None
        return {
            "avg_volume": avg_volume_val >= 1_500_000,
            "iv30_rv30": iv30_rv30 >= 1.25,
            "ts_slope_0_45": ts_slope_0_45 <= -0.00406,
            "expected_move": expected_move
        }
    except Exception as e:
        return {"error": f"Unexpected error: {e}"}


# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Earnings Position Checker", layout="centered")
st.title("Earnings Position / Options Setup Checker")

ticker_input = st.text_input("Enter stock ticker (e.g. AAPL):").strip().upper()
col1, col2 = st.columns([1, 1])
with col1:
    run = st.button("Check")
with col2:
    st.write("")  # placeholder

if run and ticker_input:
    with st.spinner("Fetching data and computing..."):
        result = compute_recommendation(ticker_input)

    if "error" in result:
        st.error(result["error"])
    else:
        avg_ok = result["avg_volume"]
        iv_ok = result["iv30_rv30"]
        slope_ok = result["ts_slope_0_45"]
        move = result["expected_move"]

        if avg_ok and iv_ok and slope_ok:
            st.success("Recommended ✅")
        elif slope_ok and (avg_ok or iv_ok):
            st.warning("Consider ⚠️")
        else:
            st.error("Avoid ❌")

        st.write("---")
        st.write(f"Average Volume (30d) Passed: {'PASS' if avg_ok else 'FAIL'}")
        st.write(f"IV30 / RV30 Passed: {'PASS' if iv_ok else 'FAIL'}")
        st.write(f"TS Slope 0→45 Passed: {'PASS' if slope_ok else 'FAIL'}")
        st.write(f"Expected Move (straddle): {move}")
        st.write("---")
        st.caption("Note: uses yfinance; results depend on available option chains and market data.")
