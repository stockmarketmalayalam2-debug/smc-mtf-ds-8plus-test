import json
import os
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# CONFIGURATION (8+ TEST BOT)
# ==============================================================================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

ALERT_TAG = "[TEST 8+]"
DS_MIN_SCORE = 8                 # Lowered from 9 to 8
USE_PREMIUM_DISCOUNT = False     # False = warning note only, does NOT block alert
ALERT_MODE = "TWO_STAGE"         # TWO_STAGE (Approach + Mitigated) or MITIGATED_ONLY
STATE_FILE = "active_zones.json"

MAX_TRACKED_AGE_BARS = 80
APPROACH_ATR_MULT = 0.35

# Global symbols (ES=F used instead of ^GSPC for full 24h wicks)
GLOBAL_SYMBOLS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X",
    "NZDUSD=X", "USDCAD=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X",
    "EURGBP=X", "GBPAUD=X", "EURAUD=X", "GC=F", "SI=F",
    "ES=F", "NQ=F", "YM=F", "BTC-USD", "ETH-USD",
]

# NSE F&O stocks (scanned only 09:30 - 11:00 IST)
NSE_SYMBOLS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "INFY.NS", "TCS.NS", "SBIN.NS", "AXISBANK.NS",
]

SCAN_TIMEFRAMES = [
    ("5m", "5d"),
    ("15m", "15d"),
    ("1h", "60d"),
]


# ==============================================================================
# HELPERS
# ==============================================================================
def is_nse_window():
    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    if now_ist.weekday() >= 5:
        return False
    mins = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 30) <= mins <= (11 * 60)


def send_telegram(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DRY RUN]\n{text}\n")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=15,
        )
        if r.status_code != 200:
            print(f"Telegram error {r.status_code}: {r.text}")
            return False
        return True
    except Exception as e:
        print(f"Telegram send failed: {e}")
        return False


def fetch_df(symbol, interval, period, retries=2):
    for attempt in range(retries):
        try:
            df = yf.download(
                symbol,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
                multi_level_index=False,
            )
            if df is not None and not df.empty and len(df) >= 30:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
                return df
        except Exception as e:
            print(f"Fetch error {symbol} {interval} (try {attempt+1}): {e}")
        time.sleep(1.5)
    return None


def calc_atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def get_htf_bias_and_pd(symbol):
    """Returns (bias, in_discount) from 1H range."""
    df_1h = fetch_df(symbol, "1h", "30d")
    if df_1h is None or len(df_1h) < 30:
        return "NEUTRAL", None
    close = df_1h["Close"].iloc[-1]
    ema20 = df_1h["Close"].ewm(span=20).mean().iloc[-1]
    ema50 = df_1h["Close"].ewm(span=50).mean().iloc[-1]
    bias = "BULL" if ema20 > ema50 else "BEAR" if ema20 < ema50 else "NEUTRAL"

    recent_high = df_1h["High"].iloc[-40:].max()
    recent_low = df_1h["Low"].iloc[-40:].min()
    eq = (recent_high + recent_low) / 2.0
    in_discount = close < eq
    return bias, in_discount


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


# ==============================================================================
# D/S & ORDER BLOCK DETECTION
# ==============================================================================
def detect_zones(df, symbol, tf, htf_bias, in_discount):
    atr = calc_atr(df, 14)
    zones = []
    n = len(df)
    if n < 30:
        return zones

    # Check last 30 closed bars for fresh unmitigated zones
    start_idx = max(12, n - 30)
    for i in range(start_idx, n - 3):
        c0 = df.iloc[i]       # base / OB candle
        c1 = df.iloc[i + 1]   # displacement candle
        c2 = df.iloc[i + 2]   # FVG check candle
        cur_atr = atr.iloc[i]
        if pd.isna(cur_atr) or cur_atr == 0:
            continue

        body1 = abs(c1["Close"] - c1["Open"])
        disp_ok = body1 >= 1.2 * cur_atr
        if not disp_ok:
            continue

        prev_high = df["High"].iloc[i - 10:i].max()
        prev_low = df["Low"].iloc[i - 10:i].min()

        # ---------------- BULLISH DEMAND ----------------
        if c1["Close"] > c1["Open"] and c0["Close"] <= c0["Open"]:
            z_low = float(min(c0["Low"], c1["Low"]))
            z_high = float(c0["High"])
            has_fvg = float(c2["Low"]) > float(c0["High"])
            swept_liq = float(c0["Low"]) <= float(prev_low)
            bos = float(c1["Close"]) > float(df["High"].iloc[i - 5:i].max())

            score = 4
            if has_fvg:
                score += 2
            if swept_liq:
                score += 2
            if bos:
                score += 1
            if htf_bias == "BULL":
                score += 1

            # Check if invalidated by close-through before now
            future = df.iloc[i + 2:]
            if (future["Close"] < z_low).any():
                continue

            if score >= DS_MIN_SCORE:
                if USE_PREMIUM_DISCOUNT and in_discount is False:
                    continue
                pd_note = "✅ In Discount" if in_discount else "⚠️ Long in Premium"
                zones.append({
                    "id": f"{symbol}_{tf}_D_{df.index[i].strftime('%Y%m%d%H%M')}",
                    "symbol": symbol,
                    "tf": tf,
                    "direction": "LONG",
                    "type": "D",
                    "low": round(z_low, 5),
                    "high": round(z_high, 5),
                    "score": min(score, 10),
                    "fvg": has_fvg,
                    "sweep": swept_liq,
                    "bos": bos,
                    "bias": htf_bias,
                    "pd_note": pd_note,
                    "created_ts": df.index[i].isoformat(),
                })

        # ---------------- BEARISH SUPPLY ----------------
        elif c1["Close"] < c1["Open"] and c0["Close"] >= c0["Open"]:
            z_high = float(max(c0["High"], c1["High"]))
            z_low = float(c0["Low"])
            has_fvg = float(c2["High"]) < float(c0["Low"])
            swept_liq = float(c0["High"]) >= float(prev_high)
            bos = float(c1["Close"]) < float(df["Low"].iloc[i - 5:i].min())

            score = 4
            if has_fvg:
                score += 2
            if swept_liq:
                score += 2
            if bos:
                score += 1
            if htf_bias == "BEAR":
                score += 1

            future = df.iloc[i + 2:]
            if (future["Close"] > z_high).any():
                continue

            if score >= DS_MIN_SCORE:
                if USE_PREMIUM_DISCOUNT and in_discount is True:
                    continue
                pd_note = "✅ In Premium" if (in_discount is False) else "⚠️ Short in Discount"
                zones.append({
                    "id": f"{symbol}_{tf}_S_{df.index[i].strftime('%Y%m%d%H%M')}",
                    "symbol": symbol,
                    "tf": tf,
                    "direction": "SHORT",
                    "type": "S",
                    "low": round(z_low, 5),
                    "high": round(z_high, 5),
                    "score": min(score, 10),
                    "fvg": has_fvg,
                    "sweep": swept_liq,
                    "bos": bos,
                    "bias": htf_bias,
                    "pd_note": pd_note,
                    "created_ts": df.index[i].isoformat(),
                })

    return zones


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    state = load_state()
    symbols = list(GLOBAL_SYMBOLS)
    if is_nse_window():
        symbols.extend(NSE_SYMBOLS)
        print("NSE window ACTIVE — scanning global + NSE.")
    else:
        print("NSE window CLOSED — scanning global symbols only.")

    alerts_sent = 0
    for symbol in symbols:
        htf_bias, in_discount = get_htf_bias_and_pd(symbol)
        for tf, period in SCAN_TIMEFRAMES:
            df = fetch_df(symbol, tf, period)
            if df is None:
                print(f"SKIP {symbol} {tf}: no data")
                continue

            cur_price = float(df["Close"].iloc[-1])
            cur_high = float(df["High"].iloc[-1])
            cur_low = float(df["Low"].iloc[-1])
            atr_val = float(calc_atr(df, 14).iloc[-1] or 0)

            zones = detect_zones(df, symbol, tf, htf_bias, in_discount)
            for z in zones:
                zid = z["id"]
                st = state.get(zid, {"approached": False, "mitigated": False, "age": 0})
                st["age"] = st.get("age", 0) + 1

                if st["age"] > MAX_TRACKED_AGE_BARS:
                    continue

                is_tapped = (cur_low <= z["high"]) and (cur_high >= z["low"])
                dist = (cur_low - z["high"]) if z["direction"] == "LONG" else (z["low"] - cur_high)
                is_approaching = (0 < dist <= APPROACH_ATR_MULT * atr_val)

                tags = []
                if z["sweep"]:
                    tags.append("Sweep")
                if z["fvg"]:
                    tags.append("FVG")
                if z["bos"]:
                    tags.append("BOS")
                tag_str = " + ".join(tags) if tags else "Momentum"

                if ALERT_MODE == "TWO_STAGE" and is_approaching and not st["approached"] and not st["mitigated"]:
                    msg = (
                        f"<b>{ALERT_TAG} 🟡 APPROACHING {z['direction']}</b>\n"
                        f"Symbol: <b>{z['symbol']}</b> ({z['tf']})\n"
                        f"Zone: <code>{z['low']} – {z['high']}</code>\n"
                        f"Price: <code>{round(cur_price, 5)}</code>\n"
                        f"Score: <b>{z['score']}/10</b> ({tag_str})\n"
                        f"HTF Bias: {z['bias']} | {z['pd_note']}"
                    )
                    if send_telegram(msg):
                        st["approached"] = True
                        alerts_sent += 1

                if is_tapped and not st["mitigated"]:
                    msg = (
                        f"<b>{ALERT_TAG} 🔥 ZONE MITIGATED ({z['direction']})</b>\n"
                        f"Symbol: <b>{z['symbol']}</b> ({z['tf']})\n"
                        f"Zone: <code>{z['low']} – {z['high']}</code>\n"
                        f"Tap Price: <code>{round(cur_price, 5)}</code>\n"
                        f"Score: <b>{z['score']}/10</b> ({tag_str})\n"
                        f"HTF Bias: {z['bias']} | {z['pd_note']}"
                    )
                    if send_telegram(msg):
                        st["mitigated"] = True
                        alerts_sent += 1

                state[zid] = st

    # Keep state file compact (latest 300 tracked zones)
    if len(state) > 300:
        keys = list(state.keys())[-300:]
        state = {k: state[k] for k in keys}

    save_state(state)
    print(f"Done. Tracked={len(state)}, Alerts sent={alerts_sent}")


if __name__ == "__main__":
    main()
