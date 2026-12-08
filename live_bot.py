"""
live_bot.py - Multi-market daily bot with Telegram alerts (paper trading)

Runs the SMA 50/150 trend rule on several markets, remembers your paper
positions, and sends one summary message to your phone via Telegram.

Each run:
  1. Downloads the latest daily prices for every market in MARKETS
  2. Ignores today's unfinished candle (only completed days count)
  3. Works out LONG / FLAT for each market
  4. Compares with your paper positions and decides: BUY, SELL, HOLD,
     STAY OUT or WAIT
  5. Prints a report and sends it to Telegram
  6. Saves positions to multi_state.json and every decision to multi_log.csv

Your paper account is split equally across the markets, and no position is
ever larger than its share (no leverage).

WAIT means: this market was already in an uptrend when the bot first saw it,
so it won't jump in mid-trend. It waits for a FRESH signal (the trend must
turn FLAT first, or the crossover must be at most FRESH_DAYS old). This keeps
the paper test honest. Set ENTER_MID_TREND = True below to change that.

Setup (once):
    pip install pandas numpy yfinance requests
    python live_bot.py --find-chat-id     (after creating telegram_config.json)
    python live_bot.py --test-telegram

Daily use:
    python live_bot.py              (full report every day)
    python live_bot.py --quiet      (Telegram only when something needs doing)
    python live_bot.py --no-save --no-telegram   (look only)

Paper trading and learning only. Not financial advice.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ------------------------------------------------------------- SETTINGS
MARKETS = [
    {"name": "Gold",    "ticker": "GC=F"},
    {"name": "Silver",  "ticker": "SI=F"},
    {"name": "S&P 500", "ticker": "^GSPC"},
    {"name": "EUR/USD", "ticker": "EURUSD=X"},
    {"name": "Bitcoin", "ticker": "BTC-USD"},
]
FAST, SLOW = 50, 150
ACCOUNT = 1000.0          # total paper account in USD, split across markets
RISK_PCT = 1.0            # risk at most 1% of a market's share per trade
STOP_MULT = 3.0           # safety stop = 3 x the average daily move
ENTER_MID_TREND = False   # False = wait for fresh signals only
FRESH_DAYS = 3            # a crossover this recent counts as fresh
MAX_STALE_DAYS = 5        # price data older than this is treated as a data problem
MIN_MARKETS_OK = 3        # heartbeat says "fail" if fewer markets than this worked

STATE_FILE = "multi_state.json"
LOG_FILE = "multi_log.csv"
TELEGRAM_FILE = "telegram_config.json"   # {"token": "...", "chat_id": "..."}


# ------------------------------------------------------------------ DATA
def download(ticker, attempts=4, wait_seconds=6):
    """Download 2 years of daily prices. Yahoo sometimes fails for a moment,
    so try a few times before giving up."""
    import time
    import yfinance as yf
    last_error = "no price data returned"
    for attempt in range(attempts):
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty and "Close" in df.columns:
                df = df[["Close"]].dropna().sort_index()
                if not df.empty:
                    return df
            last_error = "Yahoo returned no price data"
        except Exception as e:
            last_error = str(e)
        if attempt < attempts - 1:
            time.sleep(wait_seconds * (attempt + 1))   # 6s, 12s, 18s
    raise ValueError(last_error)


def drop_unfinished_candle(df):
    try:
        today = pd.Timestamp.now(tz="America/New_York").date()
    except Exception:
        today = pd.Timestamp.utcnow().date()
    if df.index[-1].date() >= today:
        df = df.iloc[:-1]
    return df


# ---------------------------------------------------------------- SIGNAL
def compute_signal(df):
    close = df["Close"]
    fast_ma = close.rolling(FAST).mean()
    slow_ma = close.rolling(SLOW).mean()
    signal = ((fast_ma > slow_ma) & slow_ma.notna()).astype(int)
    changed = signal.ne(signal.shift(1))
    trend_start = signal.index[changed][-1]
    return signal, fast_ma, slow_ma, trend_start


def position_size(price, allocation, close):
    """Size so a stop-out loses ~RISK_PCT of the allocation; never above it."""
    avg_move = close.diff().abs().rolling(20).mean().iloc[-1]
    stop_dist = STOP_MULT * avg_move
    stop_price = price - stop_dist
    units = (allocation * RISK_PCT / 100) / stop_dist
    capped = False
    if units * price > allocation:
        units = allocation / price
        capped = True
    return {"units": units, "stop": stop_price, "notional": units * price,
            "risk": units * stop_dist, "capped": capped}


# ----------------------------------------------------------- ONE MARKET
def analyse_market(market, df, entry, allocation):
    """Return (result dict, updated state entry for this market)."""
    df = drop_unfinished_candle(df)
    if len(df) < SLOW + 5:
        raise ValueError(f"only {len(df)} bars of data")

    # Don't act on old data: a frozen feed would look like "nothing happened"
    age_days = (pd.Timestamp.now().normalize() - df.index[-1].normalize()).days
    if age_days > MAX_STALE_DAYS:
        raise ValueError(f"price data is {age_days} days old")

    signal, fast_ma, slow_ma, trend_start = compute_signal(df)
    sig = int(signal.iloc[-1])
    last_date = df.index[-1]
    price = float(df["Close"].iloc[-1])
    f_val, s_val = float(fast_ma.iloc[-1]), float(slow_ma.iloc[-1])
    trend_days = (last_date - trend_start).days

    # First time we see this market: decide whether to wait for a fresh signal
    if entry is None:
        mid_trend = sig == 1 and trend_days > FRESH_DAYS
        entry = {"position": 0, "entry_price": None, "entry_date": None,
                 "wait_for_fresh": bool(mid_trend and not ENTER_MID_TREND)}

    pos = entry["position"]
    if sig == 0:
        entry["wait_for_fresh"] = False          # trend turned flat: reset

    extra = {}
    if sig == 1 and pos == 0 and entry["wait_for_fresh"]:
        action = "WAIT"
    elif sig == 1 and pos == 0:
        action = "BUY"
        extra = position_size(price, allocation, df["Close"])
        entry = {"position": 1, "entry_price": price,
                 "entry_date": str(last_date.date()), "wait_for_fresh": False}
    elif sig == 0 and pos == 1:
        action = "SELL"
        extra = {"pnl": (price / entry["entry_price"] - 1) * 100,
                 "entry_price": entry["entry_price"]}
        entry = {"position": 0, "entry_price": None, "entry_date": None,
                 "wait_for_fresh": False}
    elif sig == 1 and pos == 1:
        action = "HOLD"
        extra = {"pnl": (price / entry["entry_price"] - 1) * 100}
    else:
        action = "STAY OUT"

    result = {
        "name": market["name"], "ok": True, "bar_date": str(last_date.date()),
        "price": price, "fast": f_val, "slow": s_val,
        "gap": (f_val / s_val - 1) * 100, "signal": "LONG" if sig else "FLAT",
        "trend_start": str(trend_start.date()), "trend_days": trend_days,
        "action": action, **extra,
    }
    return result, entry


# --------------------------------------------------------------- MESSAGE
def build_message(results, emoji):
    tag = {"BUY": "🟢 BUY", "SELL": "🔴 SELL"} if emoji else {"BUY": ">> BUY", "SELL": ">> SELL"}
    warn = "⚠️" if emoji else "!!"
    needs = [r for r in results if r["ok"] and r["action"] in ("BUY", "SELL")]
    others = [r for r in results if r["ok"] and r["action"] not in ("BUY", "SELL")]
    errors = [r for r in results if not r["ok"]]

    lines = [f"Trading bot (paper) - {datetime.now():%Y-%m-%d %H:%M}", ""]
    if needs:
        lines.append("ACTIONS NEEDED (place at today's open):")
        for r in needs:
            if r["action"] == "BUY":
                lines.append(f"{tag['BUY']} {r['name']}: {r['units']:.4f} units "
                             f"(~${r['notional']:,.0f}), price {r['price']:,.2f}, "
                             f"safety stop {r['stop']:,.2f}")
            else:
                lines.append(f"{tag['SELL']} {r['name']}: close the trade "
                             f"({r['pnl']:+.1f}% since entry at {r['entry_price']:,.2f})")
        lines.append("")
    elif errors:
        lines.append(f"No action needed from the {len(others)} market(s) that "
                     f"could be checked. {len(errors)} could NOT be checked "
                     f"(see below).")
        lines.append("")
    else:
        lines.append("No action needed today.")
        lines.append("")

    if others:
        lines.append("Status:")
        for r in others:
            if r["action"] == "HOLD":
                s = f"LONG, holding ({r['pnl']:+.1f}% since entry)"
            elif r["action"] == "WAIT":
                s = (f"uptrend already running since {r['trend_start']}, "
                     f"waiting for a fresh signal")
            else:
                s = f"flat, staying out (SMA gap {r['gap']:+.1f}%)"
            lines.append(f"- {r['name']} {r['price']:,.2f}: {s}")
    for r in errors:
        lines.append(f"{warn} {r['name']}: data problem - {r['error']}")
    return "\n".join(lines)


# -------------------------------------------------------------- TELEGRAM
def load_telegram():
    # In the cloud (GitHub Actions) the credentials come from secrets, passed in
    # as environment variables. On your PC they come from telegram_config.json.
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if token and chat_id:
        return {"token": token, "chat_id": chat_id}
    if os.path.exists(TELEGRAM_FILE):
        with open(TELEGRAM_FILE) as f:
            return json.load(f)
    return None


def send_telegram(text):
    import requests
    cfg = load_telegram()
    if not cfg or not cfg.get("token") or not cfg.get("chat_id"):
        print("(Telegram is not set up yet - see telegram_config.json step.)")
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{cfg['token']}/sendMessage",
            data={"chat_id": cfg["chat_id"], "text": text}, timeout=20)
        if r.ok:
            print("Telegram message sent.")
            return True
        print(f"Telegram refused the message: {r.status_code} {r.text[:200]}")
    except Exception as e:
        print(f"Could not reach Telegram: {e}")
    return False


def ping_heartbeat(ok):
    """
    Tell healthchecks.io the bot ran. If no ping arrives on time, that service
    alerts you - which catches the case where the bot never ran at all.
    The URL comes from the HEALTHCHECK_URL secret (cloud) or healthcheck.txt (PC).
    """
    import requests
    url = os.environ.get("HEALTHCHECK_URL", "").strip()
    if not url and os.path.exists("healthcheck.txt"):
        with open("healthcheck.txt") as f:
            url = f.read().strip()
    if not url:
        return
    try:
        requests.get(url if ok else url.rstrip("/") + "/fail", timeout=15)
        print("Heartbeat sent." if ok else "Heartbeat sent (marked as failed).")
    except Exception as e:
        print(f"Could not send heartbeat: {e}")


def find_chat_id():
    import requests
    cfg = load_telegram()
    if not cfg or not cfg.get("token"):
        print(f"Create {TELEGRAM_FILE} with your bot token first.")
        return
    r = requests.get(f"https://api.telegram.org/bot{cfg['token']}/getUpdates", timeout=20)
    if not r.ok:
        print(f"Telegram error: {r.status_code} {r.text[:200]}")
        return
    seen = {}
    for u in r.json().get("result", []):
        chat = (u.get("message") or {}).get("chat")
        if chat:
            seen[chat["id"]] = chat.get("first_name") or chat.get("title") or ""
    if not seen:
        print("No messages found. Open your bot in Telegram, press Start, send")
        print("it any message (like 'hi'), then run this command again.")
        return
    for cid, who in seen.items():
        print(f"chat_id: {cid}   ({who})")
    print(f"\nPut that number in {TELEGRAM_FILE} as the chat_id.")


# ------------------------------------------------------------ STATE / LOG
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def write_log(results):
    done = set()
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["market"], row["bar_date"]))
    cols = ["run_time", "market", "bar_date", "close", "sma_fast", "sma_slow",
            "signal", "action", "units", "stop"]
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new_file:
            w.writeheader()
        for r in results:
            if not r["ok"] or (r["name"], r["bar_date"]) in done:
                continue
            w.writerow({
                "run_time": f"{datetime.now():%Y-%m-%d %H:%M}", "market": r["name"],
                "bar_date": r["bar_date"], "close": round(r["price"], 2),
                "sma_fast": round(r["fast"], 2), "sma_slow": round(r["slow"], 2),
                "signal": r["signal"], "action": r["action"],
                "units": round(r["units"], 4) if "units" in r else "",
                "stop": round(r["stop"], 2) if "stop" in r else "",
            })


# ------------------------------------------------------------------ MAIN
def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--no-ping", action="store_true",
                    help="don't send the heartbeat to healthchecks.io")
    ap.add_argument("--quiet", action="store_true",
                    help="send Telegram only on BUY/SELL or data problems")
    ap.add_argument("--account", type=float, default=ACCOUNT)
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--find-chat-id", action="store_true")
    ap.add_argument("--reset", action="store_true", help="forget all paper positions")
    args = ap.parse_args(argv)

    if args.find_chat_id:
        return find_chat_id()
    if args.test_telegram:
        send_telegram("Test message from your trading bot. If you can read "
                      "this, alerts are working.")
        return
    if args.reset:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)
        print("All saved paper positions cleared.")
        return

    state = load_state()
    allocation = args.account / len(MARKETS)
    results = []
    for i, m in enumerate(MARKETS):
        if i > 0:
            import time
            time.sleep(2)      # small pause so Yahoo doesn't block us
        try:
            df = download(m["ticker"])
            if df.empty:
                raise ValueError("no data returned")
            res, new_entry = analyse_market(m, df, state.get(m["name"]), allocation)
            state[m["name"]] = new_entry
            results.append(res)
        except Exception as e:
            results.append({"name": m["name"], "ok": False, "error": str(e)[:120]})

    print("\n" + "=" * 64)
    print(build_message(results, emoji=False))
    print("=" * 64 + "\n")

    if args.no_save:
        print("(--no-save used: positions and log were NOT updated.)")
    else:
        save_state(state)
        write_log(results)
        print(f"Saved to {STATE_FILE} and {LOG_FILE}.")

    if not args.no_telegram:
        important = any((r["ok"] and r["action"] in ("BUY", "SELL")) or not r["ok"]
                        for r in results)
        if args.quiet and not important:
            print("(Quiet mode: nothing to report, no Telegram message sent.)")
        else:
            send_telegram(build_message(results, emoji=True))

    # Heartbeat: "I ran, and enough markets worked" (or "I ran but it went badly")
    if not args.no_ping and not args.no_save:
        ok_markets = sum(1 for r in results if r["ok"])
        ping_heartbeat(ok_markets >= MIN_MARKETS_OK)


if __name__ == "__main__":
    main()
