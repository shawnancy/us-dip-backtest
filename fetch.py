"""拉日线(复权)和财报日到 data/。数据源 Yahoo Finance(yfinance)，免费，不用 key。"""
import os
import sys
import time
import csv
import traceback

import pandas as pd
import yfinance as yf

from pool import STOCKS, RENAME

OUT = "data"
os.makedirs(OUT, exist_ok=True)

BENCH = ["QQQ", "SPY", "DIA", "IWM", "RSP", "XLK", "SMH", "SOXX", "^VIX"]
ALL = STOCKS + BENCH


def file_stem(sym):
    return "VIX" if sym == "^VIX" else sym


def fetch_history(sym):
    """Return DataFrame or None. Retries 3 times, 5s apart on failure/empty."""
    last_err = None
    for attempt in range(1, 4):
        try:
            df = yf.Ticker(sym).history(period="max", interval="1d", auto_adjust=True)
            if df is not None and len(df) > 0:
                return df, None
            last_err = "empty DataFrame returned"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
        print(f"  [{sym}] attempt {attempt} failed: {last_err}", flush=True)
        if attempt < 3:
            time.sleep(5)
    return None, last_err


def to_csv_rows(df):
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.DataFrame(index=idx)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        out[col] = df[col].values
    out.index = pd.DatetimeIndex(idx).strftime("%Y-%m-%d")
    out.index.name = "Date"
    out = out.reset_index()
    return out


def fetch_earnings(sym):
    try:
        ed = yf.Ticker(sym).get_earnings_dates(limit=100)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    if ed is None or len(ed) == 0:
        return None, "empty"
    idx = pd.DatetimeIndex(ed.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    dates = sorted(set(idx.strftime("%Y-%m-%d")))
    return dates, None


def main():
    results = {}   # sym -> dict(rows, first, last, last_close, note)
    failures = []  # (sym, err)
    actual_symbol = {}

    for i, sym in enumerate(ALL):
        print(f"[{i+1}/{len(ALL)}] {sym}", flush=True)
        df, err = fetch_history(sym)
        used = sym
        if df is None and sym in RENAME:
            new = RENAME[sym]
            print(f"  trying renamed symbol {new} for {sym}", flush=True)
            df, err2 = fetch_history(new)
            if df is not None:
                used = new
            else:
                err = f"{err} | renamed {new}: {err2}"
        if df is None:
            failures.append((sym, err))
            print(f"  FAILED {sym}: {err}", flush=True)
        else:
            out = to_csv_rows(df)
            path = os.path.join(OUT, f"{file_stem(sym)}.csv")
            out.to_csv(path, index=False)
            results[sym] = dict(
                rows=len(out),
                first=out["Date"].iloc[0],
                last=out["Date"].iloc[-1],
                last_close=float(out["Close"].iloc[-1]),
            )
            if used != sym:
                actual_symbol[sym] = used
            print(f"  saved {path} rows={len(out)} {out['Date'].iloc[0]}..{out['Date'].iloc[-1]}", flush=True)
        time.sleep(0.5)

    # Earnings dates
    earn_ok = {}
    earn_fail = {}
    for sym in STOCKS:
        if sym not in results:
            continue
        dates, err = fetch_earnings(sym)
        if dates:
            path = os.path.join(OUT, f"earn_{sym}.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Date"])
                for d in dates:
                    w.writerow([d])
            earn_ok[sym] = len(dates)
            print(f"  earnings {sym}: {len(dates)} dates", flush=True)
        else:
            earn_fail[sym] = err
            print(f"  earnings {sym}: none ({err})", flush=True)
        time.sleep(0.5)

    # Manifest
    man_path = os.path.join(OUT, "_manifest.csv")
    with open(man_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sym", "rows", "first_date", "last_date", "last_close", "has_earnings"])
        for sym in ALL:
            if sym not in results:
                continue
            r = results[sym]
            has = 1 if sym in earn_ok else 0
            w.writerow([sym, r["rows"], r["first"], r["last"], f"{r['last_close']:.4f}", has])

    print("\n=== SUMMARY ===")
    print(f"ok: {len(results)}/{len(ALL)}")
    print("failures:")
    for sym, err in failures:
        print(f"  {sym}: {err}")
    print(f"renamed-used: {actual_symbol}")
    print(f"earnings ok: {len(earn_ok)}  fail: {len(earn_fail)}")
    print(f"manifest: {man_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
