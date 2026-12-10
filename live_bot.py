"""
live_bot.py - Multi-market DEMO-MONEY trading bot (version 2)

This bot now runs its own demo account. Every morning it:
  1. Downloads daily prices for each market in MARKETS (with retries)
  2. Ignores today's unfinished candle and refuses stale data
  3. Works out the SMA 50/150 trend signal: LONG or FLAT
  4. Trades the demo account by itself:
        BUY      open a position (sized by risk, never above the market's share)
        SELL     close it when the trend turns FLAT
        STOP-OUT close it if the price closes below the safety stop
  5. Sends you a DETAILED Telegram report for every trade it opens or closes,
     plus one daily account summary
  6. Saves everything: positions (multi_state.json), daily decisions
     (multi_log.csv), a journal of every closed trade (multi_trades.csv) and
     the account value each day (multi_equity.csv)
  7. Sends a heartbeat to healthchecks.io so you're warned if it ever stops

HOW FILLS ARE SIMULATED (be aware of this):
  - Trades are filled at the last completed daily close, which is what the
    backtests assumed. Real fills on Liquid will differ a little.
  - A fee of COST (0.05%) is charged on every buy and every sell.
  - Stops are checked against daily CLOSES only, so an intraday dip that
    recovers is not counted, and a gap down fills at that day's close.
  - Your demo account starts at START_BALANCE and is split equally across the
    markets ("sleeves"). Profits and losses stay in their own market's sleeve.
  - There is no leverage: a position never exceeds its sleeve.

WAIT means a market was already in an uptrend when the bot first saw it (or
just stopped out), so it waits for a fresh signal instead of entering late.

Setup and daily use:
    python live_bot.py --find-chat-id | --test-telegram
    python live_bot.py                     (normal run)
    python live_bot.py --status            (show the account, no internet needed)
    python live_bot.py --no-save --no-telegram --no-ping   (look only)

Demo money only. Not financial advice.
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
START_BALANCE = 1000.0    # demo account size in USD, split across the markets
RISK_PCT = 1.0            # risk about 1% of a market's sleeve per trade
STOP_MULT = 3.0           # safety stop = 3 x the average daily move
COST = 0.0005             # 0.05% fee/spread on every buy and every sell
ENTER_MID_TREND = False   # False = wait for fresh signals only
FRESH_DAYS = 3            # a crossover this recent counts as fresh
MAX_STALE_DAYS = 5        # price data older than this is a data problem
MIN_MARKETS_OK = 3        # heartbeat says "fail" if fewer markets than this worked

STATE_FILE = "multi_state.json"
LOG_FILE = "multi_log.csv"
TRADES_FILE = "multi_trades.csv"
EQUITY_FILE = "multi_equity.csv"
TELEGRAM_FILE = "telegram_config.json"   # {"token": "...", "chat_id": "..."}

TRADE_COLUMNS = ["market", "entry_date", "entry_price", "exit_date", "exit_price",
                 "units", "exit_reason", "days_held", "pnl_usd", "pnl_pct",
                 "r_multiple", "best_pct", "worst_pct", "fees_usd"]


def money(x):
    return f"{'-' if x < 0 else '+'}${abs(x):,.2f}"


def today_ts():
    return pd.Timestamp.now().normalize()


# ------------------------------------------------------------------ DATA
def download(ticker, attempts=4, wait_seconds=6):
    """Download 2 years of daily prices, retrying if Yahoo hiccups."""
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
            time.sleep(wait_seconds * (attempt + 1))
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


# ----------------------------------------------------------- TRADE LOGIC
def size_position(price, sleeve, close):
    """Risk-based size: a stop-out should lose about RISK_PCT of the sleeve.
    Never larger than the sleeve (no leverage), leaving room for the buy fee."""
    avg_move = close.diff().abs().rolling(20).mean().iloc[-1]
    stop_dist = STOP_MULT * avg_move
    if not np.isfinite(stop_dist) or stop_dist <= 0:
        stop_dist = price * 0.03
    units = (sleeve * RISK_PCT / 100) / stop_dist
    budget = sleeve / (1 + COST)
    capped = False
    if units * price > budget:
        units = budget / price
        capped = True
    return {"units": units, "stop": price - stop_dist, "risk_usd": units * stop_dist,
            "notional": units * price, "fee": units * price * COST, "capped": capped}


def check_stop(entry, df):
    """First daily close after entry at or below the stop, if any."""
    after = df[df.index > pd.Timestamp(entry["entry_date"])]
    hit = after[after["Close"] <= entry["stop"]]
    if hit.empty:
        return None
    return hit.index[0], float(hit["Close"].iloc[0])


def trade_path(entry, df, end_date):
    return df.loc[(df.index >= pd.Timestamp(entry["entry_date"])) &
                  (df.index <= pd.Timestamp(end_date)), "Close"]


def close_trade(name, entry, exit_price, exit_date, reason, df):
    """Build the full record of a finished trade."""
    units, ep = entry["units"], entry["entry_price"]
    fee_in = entry.get("entry_fee", 0.0)
    fee_out = units * exit_price * COST
    pnl = units * (exit_price - ep) - fee_in - fee_out
    basis = units * ep
    path = trade_path(entry, df, exit_date)
    risk = entry.get("risk_usd") or 0.0
    return {
        "market": name, "entry_date": entry["entry_date"], "entry_price": ep,
        "exit_date": str(pd.Timestamp(exit_date).date()), "exit_price": exit_price,
        "units": units, "exit_reason": reason,
        "days_held": (pd.Timestamp(exit_date) - pd.Timestamp(entry["entry_date"])).days,
        "pnl_usd": pnl, "pnl_pct": pnl / basis * 100 if basis else 0.0,
        "r_multiple": pnl / risk if risk else None,
        "best_pct": (path.max() / ep - 1) * 100, "worst_pct": (path.min() / ep - 1) * 100,
        "fees_usd": fee_in + fee_out, "risk_usd": risk, "stop": entry.get("stop"),
    }


def flat_entry(wait_for_fresh, last_price):
    return {"position": 0, "entry_price": None, "entry_date": None, "units": 0.0,
            "stop": None, "risk_usd": 0.0, "entry_fee": 0.0,
            "wait_for_fresh": bool(wait_for_fresh), "last_price": last_price}


def analyse_market(market, df, entry, sleeve):
    """Returns (result dict, updated state entry, finished trade or None)."""
    df = drop_unfinished_candle(df)
    if len(df) < SLOW + 5:
        raise ValueError(f"only {len(df)} bars of data")
    age_days = (today_ts() - df.index[-1].normalize()).days
    if age_days > MAX_STALE_DAYS:
        raise ValueError(f"price data is {age_days} days old")

    signal, fast_ma, slow_ma, trend_start = compute_signal(df)
    sig = int(signal.iloc[-1])
    last_date = df.index[-1]
    price = float(df["Close"].iloc[-1])
    f_val, s_val = float(fast_ma.iloc[-1]), float(slow_ma.iloc[-1])
    trend_days = (last_date - trend_start).days
    gap = (f_val / s_val - 1) * 100

    if entry is None:   # first time we see this market
        mid_trend = sig == 1 and trend_days > FRESH_DAYS
        entry = flat_entry(mid_trend and not ENTER_MID_TREND, price)
    pos = entry.get("position", 0)
    if sig == 0:
        entry["wait_for_fresh"] = False

    extra, trade = {}, None
    stop_hit = check_stop(entry, df) if pos == 1 else None

    if pos == 1 and stop_hit:
        d, px = stop_hit
        trade = close_trade(market["name"], entry, px, d, "STOP-LOSS", df)
        action = "STOP-OUT"
        entry = flat_entry(sig == 1, price)    # no instant re-entry into the same trend
    elif sig == 1 and pos == 0 and entry.get("wait_for_fresh"):
        action = "WAIT"
    elif sig == 1 and pos == 0:
        if sleeve <= 1:
            action = "NO FUNDS"
        else:
            action = "BUY"
            p = size_position(price, sleeve, df["Close"])
            extra = {**p, "sleeve": sleeve,
                     "why": (f"SMA{FAST} ({f_val:,.2f}) is above SMA{SLOW} ({s_val:,.2f}), "
                             f"gap {gap:+.1f}%; uptrend began {trend_start.date()}")}
            entry = {"position": 1, "entry_price": price, "entry_date": str(last_date.date()),
                     "units": p["units"], "stop": p["stop"], "risk_usd": p["risk_usd"],
                     "entry_fee": p["fee"], "wait_for_fresh": False, "last_price": price}
    elif sig == 0 and pos == 1:
        trade = close_trade(market["name"], entry, price, last_date, "TREND TURNED FLAT", df)
        action = "SELL"
        entry = flat_entry(False, price)
    elif sig == 1 and pos == 1:
        action = "HOLD"
        path = trade_path(entry, df, last_date)
        extra = {"pnl_pct": (price / entry["entry_price"] - 1) * 100,
                 "pnl_usd": entry["units"] * (price - entry["entry_price"]) - entry["entry_fee"],
                 "days": (last_date - pd.Timestamp(entry["entry_date"])).days,
                 "stop": entry["stop"], "entry_price": entry["entry_price"],
                 "best_pct": (path.max() / entry["entry_price"] - 1) * 100,
                 "worst_pct": (path.min() / entry["entry_price"] - 1) * 100}
    else:
        action = "STAY OUT"

    entry["last_price"] = price
    result = {"name": market["name"], "ok": True, "bar_date": str(last_date.date()),
              "price": price, "fast": f_val, "slow": s_val, "gap": gap,
              "signal": "LONG" if sig else "FLAT", "trend_start": str(trend_start.date()),
              "trend_days": trend_days, "action": action, **extra}
    if trade:
        result["trade"] = trade
    return result, entry, trade


# --------------------------------------------------------------- ACCOUNT
def new_account():
    return {"start_balance": START_BALANCE, "started": datetime.now().strftime("%Y-%m-%d"),
            "realized": {}, "trades": 0, "wins": 0, "gross_win": 0.0,
            "gross_loss": 0.0, "r_sum": 0.0, "r_count": 0}


def record_trade_in_account(acct, trade):
    acct["realized"][trade["market"]] = acct["realized"].get(trade["market"], 0.0) + trade["pnl_usd"]
    acct["trades"] += 1
    if trade["pnl_usd"] > 0:
        acct["wins"] += 1
        acct["gross_win"] += trade["pnl_usd"]
    else:
        acct["gross_loss"] += -trade["pnl_usd"]
    if trade["r_multiple"] is not None:
        acct["r_sum"] += trade["r_multiple"]
        acct["r_count"] += 1


def account_summary(state):
    acct = state["_account"]
    realized = sum(acct["realized"].values())
    unrealized, open_n = 0.0, 0
    for m in MARKETS:
        e = state.get(m["name"])
        if e and e.get("position") == 1:
            open_n += 1
            px = e.get("last_price") or e["entry_price"]
            unrealized += e["units"] * (px - e["entry_price"]) - e.get("entry_fee", 0.0)
    equity = acct["start_balance"] + realized + unrealized
    n = acct["trades"]
    return {
        "equity": equity, "start": acct["start_balance"],
        "ret_pct": (equity / acct["start_balance"] - 1) * 100,
        "realized": realized, "unrealized": unrealized, "open": open_n, "trades": n,
        "wins": acct["wins"], "win_rate": acct["wins"] / n * 100 if n else None,
        "profit_factor": acct["gross_win"] / acct["gross_loss"] if acct["gross_loss"] > 0 else None,
        "avg_r": acct["r_sum"] / acct["r_count"] if acct["r_count"] else None,
    }


def account_lines(s):
    lines = [f"Equity: ${s['equity']:,.2f} ({s['ret_pct']:+.2f}% since the ${s['start']:,.0f} start)",
             f"Realized: {money(s['realized'])} | Open positions: {s['open']} "
             f"({money(s['unrealized'])} unrealized)"]
    if s["trades"]:
        extra = f"Closed trades: {s['trades']} | Win rate: {s['win_rate']:.0f}%"
        if s["avg_r"] is not None:
            extra += f" | Average result: {s['avg_r']:+.2f}R"
        if s["profit_factor"] is not None:
            extra += f" | Profit factor: {s['profit_factor']:.2f}"
        lines.append(extra)
    else:
        lines.append("Closed trades: none yet")
    return lines


# --------------------------------------------------------------- MESSAGES
def trade_alert(r, summary, emoji):
    """The detailed message for one opened or closed trade."""
    n = r["name"]
    if r["action"] == "BUY":
        head = f"{'🟢 ' if emoji else ''}DEMO TRADE OPENED - {n} (LONG)"
        body = [
            f"Signal day: {r['bar_date']}",
            f"Fill price: {r['price']:,.2f} (simulated at the last daily close)",
            f"Size: {r['units']:.4f} units = ${r['notional']:,.2f} "
            f"(market share: ${r['sleeve']:,.2f})" + (" - capped, no leverage" if r["capped"] else ""),
            f"Safety stop: {r['stop']:,.2f} "
            f"({(r['stop'] / r['price'] - 1) * 100:.1f}% below the fill)",
            f"Money at risk if stopped: ${r['risk_usd']:,.2f} | Buy fee: ${r['fee']:,.2f}",
            f"Why: {r['why']}",
            "Exit plan: sell when SMA50 drops below SMA150, or if a daily close hits the stop.",
        ]
    else:
        t = r["trade"]
        won = t["pnl_usd"] > 0
        head = (f"{('✅ ' if won else '❌ ') if emoji else ''}DEMO TRADE CLOSED - {n} "
                f"({'WIN' if won else 'LOSS'})")
        body = [
            f"Entry: {t['entry_date']} at {t['entry_price']:,.2f}",
            f"Exit:  {t['exit_date']} at {t['exit_price']:,.2f}  ({t['exit_reason']})",
            f"Held: {t['days_held']} days | Size: {t['units']:.4f} units",
            f"Result: {money(t['pnl_usd'])} ({t['pnl_pct']:+.2f}%) after ${t['fees_usd']:,.2f} fees",
        ]
        if t["r_multiple"] is not None:
            body.append(f"In risk terms: {t['r_multiple']:+.2f}R "
                        f"(1R = the ${t['risk_usd']:,.2f} risked at entry)")
        body.append(f"Best point: {t['best_pct']:+.1f}% | Worst point: {t['worst_pct']:+.1f}%")
        giveback = t["best_pct"] - t["pnl_pct"]
        if won and giveback > 1:
            body.append(f"Gave back about {giveback:.1f} points from the peak before exiting.")
        if not won and t["exit_reason"] == "STOP-LOSS":
            body.append("The safety stop limited the loss. The bot waits for a fresh "
                        "signal before entering this market again.")
    body.append("")
    body.append("ACCOUNT NOW")
    body.extend(account_lines(summary))
    return head + "\n" + "\n".join(body)


def build_message(results, summary, emoji):
    warn = "⚠️" if emoji else "!!"
    traded = [r for r in results if r["ok"] and r["action"] in ("BUY", "SELL", "STOP-OUT")]
    others = [r for r in results if r["ok"] and r["action"] not in ("BUY", "SELL", "STOP-OUT")]
    errors = [r for r in results if not r["ok"]]

    lines = [f"Trading bot (demo money) - {datetime.now():%Y-%m-%d %H:%M}", ""]
    if traded:
        lines.append("TRADES TODAY (details sent separately):")
        for r in traded:
            if r["action"] == "BUY":
                lines.append(f"- BUY {r['name']}: {r['units']:.4f} units at {r['price']:,.2f}, "
                             f"stop {r['stop']:,.2f}")
            else:
                t = r["trade"]
                lines.append(f"- {r['action']} {r['name']}: {money(t['pnl_usd'])} "
                             f"({t['pnl_pct']:+.1f}%) in {t['days_held']} days")
        lines.append("")
    elif errors:
        lines.append(f"No trades from the {len(others)} market(s) that could be checked. "
                     f"{len(errors)} could NOT be checked (see below).")
        lines.append("")
    else:
        lines.append("No trades today.")
        lines.append("")

    lines.append("ACCOUNT")
    lines.extend(account_lines(summary))
    lines.append("")
    if others:
        lines.append("Markets:")
        for r in others:
            if r["action"] == "HOLD":
                s = (f"LONG, holding ({r['pnl_pct']:+.1f}%, day {r['days']}, "
                     f"stop {r['stop']:,.2f})")
            elif r["action"] == "WAIT":
                s = (f"uptrend running since {r['trend_start']}, waiting for a "
                     f"fresh signal")
            elif r["action"] == "NO FUNDS":
                s = "sleeve too small to trade"
            else:
                s = f"flat, staying out (SMA gap {r['gap']:+.1f}%)"
            lines.append(f"- {r['name']} {r['price']:,.2f}: {s}")
    for r in errors:
        lines.append(f"{warn} {r['name']}: data problem - {r['error']}")
    return "\n".join(lines)


# -------------------------------------------------------------- TELEGRAM
def load_telegram():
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
    """Tell healthchecks.io the bot ran; it alerts you if the ping stops coming."""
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


# ------------------------------------------------------------ STATE / LOGS
def load_state():
    state = {}
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            state = json.load(f)
    state.setdefault("_account", new_account())
    return state


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def ensure_files():
    """Create the journal files with headers so they always exist."""
    if not os.path.exists(TRADES_FILE):
        with open(TRADES_FILE, "w", newline="") as f:
            csv.writer(f).writerow(TRADE_COLUMNS)
    if not os.path.exists(EQUITY_FILE):
        with open(EQUITY_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["date", "equity", "realized", "unrealized", "open_positions"])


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
                "units": round(r["units"], 4) if "units" in r and r["action"] == "BUY" else "",
                "stop": round(r["stop"], 2) if r.get("stop") and r["action"] in ("BUY", "HOLD") else "",
            })


def write_trades(trades):
    ensure_files()
    seen = set()
    with open(TRADES_FILE, newline="") as f:
        for row in csv.DictReader(f):
            seen.add((row["market"], row["entry_date"], row["exit_date"]))
    with open(TRADES_FILE, "a", newline="") as f:
        w = csv.writer(f)
        for t in trades:
            if (t["market"], t["entry_date"], t["exit_date"]) in seen:
                continue
            w.writerow([t["market"], t["entry_date"], round(t["entry_price"], 4),
                        t["exit_date"], round(t["exit_price"], 4), round(t["units"], 6),
                        t["exit_reason"], t["days_held"], round(t["pnl_usd"], 2),
                        round(t["pnl_pct"], 2),
                        round(t["r_multiple"], 2) if t["r_multiple"] is not None else "",
                        round(t["best_pct"], 2), round(t["worst_pct"], 2),
                        round(t["fees_usd"], 2)])


def write_equity(summary):
    ensure_files()
    today = datetime.now().strftime("%Y-%m-%d")
    with open(EQUITY_FILE, newline="") as f:
        dates = {row["date"] for row in csv.DictReader(f)}
    if today in dates:
        return
    with open(EQUITY_FILE, "a", newline="") as f:
        csv.writer(f).writerow([today, round(summary["equity"], 2), round(summary["realized"], 2),
                                round(summary["unrealized"], 2), summary["open"]])


# ------------------------------------------------------------------ MAIN
def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--no-ping", action="store_true", help="skip the healthchecks.io heartbeat")
    ap.add_argument("--quiet", action="store_true",
                    help="daily summary only when something needs attention")
    ap.add_argument("--status", action="store_true", help="show the account and exit")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--find-chat-id", action="store_true")
    ap.add_argument("--reset", action="store_true",
                    help="forget positions and the account (journal files are kept)")
    args = ap.parse_args(argv)

    if args.find_chat_id:
        return find_chat_id()
    if args.test_telegram:
        send_telegram("Test message from your trading bot. If you can read this, alerts work.")
        return
    if args.reset:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)
        print("Positions and account cleared. multi_trades.csv and multi_equity.csv were kept.")
        return
    if args.status:
        state = load_state()
        print("\n".join(account_lines(account_summary(state))))
        for m in MARKETS:
            e = state.get(m["name"])
            if e and e.get("position") == 1:
                print(f"- {m['name']}: LONG {e['units']:.4f} units from {e['entry_price']:,.2f} "
                      f"on {e['entry_date']}, stop {e['stop']:,.2f}")
        return

    state = load_state()
    acct = state["_account"]
    share = acct["start_balance"] / len(MARKETS)
    results, trades = [], []
    for i, m in enumerate(MARKETS):
        if i > 0:
            import time
            time.sleep(2)      # small pause so Yahoo doesn't block us
        try:
            df = download(m["ticker"])
            if df.empty:
                raise ValueError("no data returned")
            sleeve = share + acct["realized"].get(m["name"], 0.0)
            res, new_entry, trade = analyse_market(m, df, state.get(m["name"]), sleeve)
            state[m["name"]] = new_entry
            if trade:
                trades.append(trade)
                record_trade_in_account(acct, trade)
            results.append(res)
        except Exception as e:
            results.append({"name": m["name"], "ok": False, "error": str(e)[:120]})

    summary = account_summary(state)

    print("\n" + "=" * 64)
    for r in results:
        if r["ok"] and r["action"] in ("BUY", "SELL", "STOP-OUT"):
            print(trade_alert(r, summary, emoji=False) + "\n" + "-" * 64)
    print(build_message(results, summary, emoji=False))
    print("=" * 64 + "\n")

    if args.no_save:
        print("(--no-save used: nothing was saved.)")
    else:
        save_state(state)
        write_log(results)
        write_trades(trades)
        write_equity(summary)
        print(f"Saved to {STATE_FILE}, {LOG_FILE}, {TRADES_FILE} and {EQUITY_FILE}.")

    if not args.no_telegram:
        for r in results:       # one detailed message per trade
            if r["ok"] and r["action"] in ("BUY", "SELL", "STOP-OUT"):
                send_telegram(trade_alert(r, summary, emoji=True))
        important = any((r["ok"] and r["action"] in ("BUY", "SELL", "STOP-OUT")) or not r["ok"]
                        for r in results)
        if args.quiet and not important:
            print("(Quiet mode: nothing to report, no daily message sent.)")
        else:
            send_telegram(build_message(results, summary, emoji=True))

    if not args.no_ping and not args.no_save:
        ping_heartbeat(sum(1 for r in results if r["ok"]) >= MIN_MARKETS_OK)


if __name__ == "__main__":
    main()
