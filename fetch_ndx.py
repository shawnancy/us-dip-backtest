"""拉纳指 100 历史成分股名单 + 每只成分股的日线到 data/。先跑 fetch.py(要它拉的 VIX 和 ETF)。

成分股名单来自 github.com/unliftedq/index-constitution (MIT 许可, 底子是维基百科),
2006 年起, 作者注明 2020 年以前每期会多算 3-12 只。
"""
import os
import time
import urllib.request

import pandas as pd
import yfinance as yf

URL = 'https://raw.githubusercontent.com/unliftedq/index-constitution/main/history/nasdaq100.csv'
OUT = 'data'
# 改过代码、Yahoo 用新代码能拉到完整历史的
RENAME = {'RIMM': 'BB'}


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'ndx_members.csv')
    urllib.request.urlretrieve(URL, path)
    h = pd.read_csv(path)
    syms = sorted(h.symbol.unique())
    print(f'成分股名单 {len(h)} 段, {len(syms)} 个代码')
    fail = []
    for i, s in enumerate(syms):
        p = os.path.join(OUT, f'{s}.csv')
        if os.path.exists(p):
            continue
        y = RENAME.get(s, s).replace('.', '-')
        try:
            df = yf.Ticker(y).history(period='max', interval='1d', auto_adjust=True)
        except Exception:  # noqa: BLE001
            df = None
        if df is None or len(df) == 0:
            fail.append(s)
            continue
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).strftime('%Y-%m-%d')
        df.index.name = 'Date'
        df[['Open', 'High', 'Low', 'Close', 'Volume']].to_csv(p)
        print(f'[{i + 1}/{len(syms)}] {s} {len(df)} 行', flush=True)
        time.sleep(0.3)
    print(f'\n拉不到的 {len(fail)} 个(多为被收购/退市): {fail}')


if __name__ == '__main__':
    main()
