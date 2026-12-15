#!/usr/bin/env python3
"""对照版: 在原帖股票池(68 只, 事后挑的赢家, 数字偏乐观)上回测。主结果见 backtest_ndx.py。

规则: 信号在当天收盘后判定，第二天开盘买入，看之后 20/60/250 个交易日的收益。
同一只票 20 个交易日内只算一次(防止连续几天的同一波信号被重复计数)。

三个条件(叠加):
  1 VIX>25
  2 近 3 天平均成交量 < 50 日均量的一半
  3 收盘价还在 200 日线上面

另外测了两条原帖的条件, 结果放在后面对照(都没加分):
  - 「深跌但价格还比 200 周线高 10% 以上」的不买
  - 基本面排雷(需要先跑 sec_fetch.py 和 fund.py; 没跑就跳过)
"""
import os
import numpy as np
import pandas as pd
from pool import G, DEEP

START = '1999-06-01'
COOL = 20


def load(sym):
    p = f'data/{sym}.csv'
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, parse_dates=['Date']).set_index('Date').sort_index()
    df = df[~df.index.duplicated()]
    return df if sym == 'VIX' else df[(df.Close > 0) & (df.Volume > 0)]


def holiday(ix):
    """圣诞/元旦、感恩节、独立日前后成交量天然很低，不算「缩量」。"""
    m, d = ix.month, ix.day
    return ((m == 12) & (d >= 22)) | ((m == 1) & (d <= 3)) | ((m == 11) & (d >= 22)) | ((m == 7) & (d >= 2) & (d <= 6))


def near_earnings(sym, index):
    """财报前 5 个交易日内 = True。没有财报日数据就全 False。"""
    p = f'data/earn_{sym}.csv'
    if not os.path.exists(p):
        return pd.Series(False, index=index)
    ed = pd.to_datetime(pd.read_csv(p).Date).sort_values().values
    pos = np.searchsorted(index.values, ed)
    nxt = np.searchsorted(ed, index.values, side='left')
    dist = np.where(nxt < len(ed), pos[np.minimum(nxt, len(ed) - 1)] - np.arange(len(index)), 999)
    return pd.Series(dist <= 5, index=index)


def features(sym, grp, vix):
    df = load(sym)
    if df is None or len(df) < 300:
        return None
    c, o, h, l, v = df.Close, df.Open, df.High, df.Low, df.Volume
    ma200 = c.rolling(200).mean()
    weekly = c.resample('W-FRI').last().dropna()
    ma200w = weekly.rolling(200).mean().shift(1).reindex(df.index, method='ffill')  # 只用已走完的周
    drawdown = c / h.rolling(252, min_periods=120).max() - 1
    vol50 = v.rolling(50).mean()
    entry = o.shift(-1)

    f = pd.DataFrame(index=df.index)
    for n in (20, 60, 250):
        f[f'f{n}'] = c.shift(-n) / entry - 1
    f['mae60'] = l.shift(-1).rolling(60).min().shift(-59) / entry - 1  # 买入后 60 天内最深浮亏
    f['valid'] = ma200.notna() & drawdown.notna()
    f['panic'] = vix.reindex(df.index, method='ffill') > 25
    f['dry'] = (v.rolling(3).mean() < 0.5 * vol50) & ~holiday(df.index)
    f['up200'] = c > ma200
    f['ban'] = (drawdown <= -DEEP[grp]) & (c / ma200w - 1 > 0.10)
    f['has_fund'] = False
    f['fund_ok'] = False
    fp = f'fund/{sym}.csv'
    if os.path.exists(fp):
        F = pd.read_csv(fp, parse_dates=['Date']).set_index('Date').reindex(df.index)
        f['has_fund'] = F.has_fund.fillna(False).astype(bool)
        f['fund_ok'] = f.has_fund & F.fund_ok.fillna(False).astype(bool) & ~near_earnings(sym, df.index)
    f['sym'] = sym
    f['pool'] = '对照' if grp == 'G4' else '原池'
    return f[f.index >= START].reset_index()


def episodes(A, mask):
    """每只票按 20 个交易日冷却去重，返回入选的行。"""
    keep = []
    for _, x in A.groupby('sym', sort=False):
        hit = np.flatnonzero((mask.loc[x.index] & x.valid).values)
        last = -10 ** 9
        for i in hit:
            if i - last >= COOL:
                keep.append(x.index[i]); last = i
    return A.loc[keep]


def line(name, E):
    x = E.dropna(subset=['f60'])
    if len(x) == 0:
        print(f'{name:<24} 0 次'); return
    y = x.f250.dropna()
    print(f'{name:<24} {len(x):>6} 次 | 60天 平均{x.f60.mean()*100:+6.1f}% 中位{x.f60.median()*100:+6.1f}% 胜率{(x.f60 > 0).mean()*100:3.0f}%'
          f' | 20天{x.f20.mean()*100:+5.1f}% | 1年中位{y.median()*100:+6.1f}% | 最深浮亏中位{x.mae60.median()*100:+6.1f}%')


ETFS = ['QQQ', 'SPY', 'DIA', 'IWM', 'RSP', 'XLK', 'SMH', 'SOXX']


def etf_line(sym, vix):
    df = load(sym)
    if df is None:
        print(f'{sym:<5} 没数据'); return
    df = df[df.index >= START]
    ent = df.Open.shift(-1)
    a = pd.DataFrame({'Date': df.index, 'sym': sym, 'valid': True,
                      'f60': (df.Close.shift(-60) / ent - 1).values})
    out = []
    for name, m in (('随便哪天', np.ones(len(a), bool)), ('VIX>25', (vix.reindex(df.index, method='ffill') > 25).values)):
        r = episodes(a, pd.Series(m, index=a.index)).f60.dropna()
        out.append(f'{name} {len(r):>3} 次 {r.mean()*100:+5.1f}% 胜率{(r > 0).mean()*100:3.0f}%')
    print(f'{sym:<5} 起 {df.index[0].date()} | ' + ' | '.join(out))


def main():
    vix = load('VIX')
    assert vix is not None, '先跑 python fetch.py'
    parts = [features(s, g, vix.Close) for g, syms in G.items() for s in syms]
    A = pd.concat([p for p in parts if p is not None], ignore_index=True)
    print(f'票数 {A.sym.nunique()}，区间 {A.Date.min().date()} ~ {A.Date.max().date()}\n')

    every = pd.Series(True, index=A.index)
    core = A.panic & A.dry & A.up200
    layers = {'随便哪天买': every, '1 VIX>25': A.panic, '1+2 再加缩量': A.panic & A.dry,
              '1+2+3 再要站上200日线': core}
    E = {k: episodes(A, m) for k, m in layers.items()}
    for title, pick in (('全部', None), ('原池', '原池'), ('对照', '对照')):
        print(f'== {title} ==')
        for k, e in E.items():
            line(k, e if pick is None else e[e.pool == pick])
        print()

    print('== 对照: 恐慌+缩量里跌破200日线的 ==')
    line('1+2 但跌破200日线', episodes(A, A.panic & A.dry & ~A.up200))
    print('\n== 第 3 步稳不稳 ==')
    e3 = E['1+2+3 再要站上200日线']
    line('2015 年以前', e3[e3.Date < '2015-01-01'])
    line('2015 年以后', e3[e3.Date >= '2015-01-01'])
    line('去掉 2020 年', e3[e3.Date.dt.year != 2020])

    print('\n== 原帖其他条件叠上去 ==')
    line('1+2+3 去掉禁买区', episodes(A, core & ~A.ban))
    if A.has_fund.any():
        H = A.has_fund & (A.Date >= '2010-01-01')
        line('1+2+3 (2010起有财报)', episodes(A, H & core))
        line('1+2+3 + 排雷过关', episodes(A, H & core & A.fund_ok))
        line('1+2+3 但排雷不过', episodes(A, H & core & ~A.fund_ok))
    else:
        print('没找到 fund/，跳过排雷(先跑 sec_fetch.py 和 fund.py)')

    x = e3.dropna(subset=['f60'])
    y = x.groupby(x.Date.dt.year).f60.agg(次数='count', 平均='mean', 中位='median', 胜率=lambda s: (s > 0).mean())
    y[['平均', '中位', '胜率']] = (y[['平均', '中位', '胜率']] * 100).round(1)
    print('\n== 1+2+3 按年 =='); print(y.to_string())
    print('没有信号的年份:', [yr for yr in range(1999, x.Date.dt.year.max() + 1) if yr not in y.index])

    print('\n== 懒人版: 恐慌时直接买指数 ETF (60 天, 同样 20 天去重) ==')
    for s in ETFS:
        etf_line(s, vix.Close)

    os.makedirs('out', exist_ok=True)
    e3[['sym', 'pool', 'Date', 'f20', 'f60', 'f250', 'mae60']].to_csv('out/episodes.csv', index=False)
    print('\n逐笔明细: out/episodes.csv')


if __name__ == '__main__':
    main()
