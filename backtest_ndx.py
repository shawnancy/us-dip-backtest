#!/usr/bin/env python3
"""在纳指 100 真实历史成分股上回测(主结果)。

只在「那一天这只票确实是纳指 100 成员」的日子算信号, 避免只测今天回头看的赢家。
先跑 python fetch.py 和 python fetch_ndx.py。口径和 backtest.py 一样:
当天收盘判定、第二天开盘买、同一只票 20 个交易日内只算一次、看 60 天。
"""
import numpy as np
import pandas as pd

import backtest as B

START = '2006-01-01'


def members():
    h = pd.read_csv('data/ndx_members.csv', parse_dates=['opt_in', 'opt_out'])
    h['opt_out'] = h.opt_out.fillna(pd.Timestamp('2100-01-01'))
    return h


def build(vix):
    h = members()
    parts, total, covered, reused = [], 0, 0, set()
    end_all = vix.index.max()
    for sym, g in h.groupby('symbol'):
        df = B.load(sym)
        spans = []
        for _, r in g.iterrows():
            days = len(pd.bdate_range(max(r.opt_in, pd.Timestamp(START)), min(r.opt_out, end_all)))
            total += days
            if df is None:
                continue
            if df.index[0] > r.opt_in + pd.Timedelta(days=30):
                reused.add(sym)  # Yahoo 上这个代码的行情是后来另一家公司的, 不能用
                continue
            covered += days
            spans.append((r.opt_in, r.opt_out))
        if not spans:
            continue
        f = B.features(sym, 'G2', vix)  # 'G2' 只影响「深跌」门槛 35%, 三个条件用不到
        if f is None:
            continue
        df = B.load(sym)
        c = df.Close
        w = c.resample('W-FRI').last().dropna()
        extra = pd.DataFrame({
            'Date': df.index,
            'd200': (c / c.rolling(200).mean() - 1).values,
            'd200w': (c / w.rolling(200).mean().shift(1).reindex(df.index, method='ffill') - 1).values,
            'dd': (c / df.High.rolling(252, min_periods=120).max() - 1).values,
        })
        f = f.merge(extra, on='Date', how='left')
        m = np.zeros(len(f), bool)
        for a, b in spans:
            m |= ((f.Date >= a) & (f.Date < b)).values
        f = f[m & (f.Date >= START).values].copy()
        f['pool'] = 'NDX'
        parts.append(f)
    A = pd.concat(parts, ignore_index=True)
    print(f'成员-天有行情的比例 {covered / total * 100:.0f}%，用到 {A.sym.nunique()} 只')
    print(f'代码被别的公司占用、已剔除: {sorted(reused)}')
    print('每年有行情的成员数:', A.groupby(A.Date.dt.year).sym.nunique().to_dict(), '\n')
    return A


def main():
    vix = B.load('VIX')
    assert vix is not None, '先跑 python fetch.py'
    A = build(vix.Close)
    every = pd.Series(True, index=A.index)
    P, D = A.panic, A.panic & A.dry
    core = D & A.up200

    print('== 三个条件逐层叠加 ==')
    for k, m in (('随便哪天买', every), ('1 VIX>25', P), ('1+2 再加缩量', D), ('1+2+3 再要站上200日线', core)):
        B.line(k, B.episodes(A, m))

    print('\n== 200 日线: 恐慌+缩量里站上 vs 跌破 ==')
    for name, m in (('站上', core), ('跌破', D & ~A.up200)):
        e = B.episodes(A, m)
        B.line(name, e)
        B.line(f'  {name} 2015 年以前', e[e.Date < '2015-01-01'])
        B.line(f'  {name} 2015 年以后', e[e.Date >= '2015-01-01'])
        B.line(f'  {name} 去掉 2020 年', e[e.Date.dt.year != 2020])
    B.line('只恐慌 站上200日线', B.episodes(A, P & A.up200))
    B.line('只恐慌 跌破200日线', B.episodes(A, P & ~A.up200))

    print('\n== 原帖其他条件 ==')
    B.line('只缩量(不看 VIX)', B.episodes(A, A.dry))
    B.line('恐慌 深跌 30%+', B.episodes(A, P & (A.dd <= -0.3)))
    B.line('恐慌 没深跌', B.episodes(A, P & (A.dd > -0.3)))
    B.line('恐慌 深跌+200周线±10%', B.episodes(A, P & (A.dd <= -0.3) & (A.d200w.abs() <= 0.1)))
    B.line('禁买区(深跌但高出200周线10%+)', B.episodes(A, (A.dd <= -0.3) & (A.d200w > 0.1)))
    B.line('近似C级(不恐慌 回撤15%+ 踩200日线)', B.episodes(A, ~P & (A.dd <= -0.15) & (A.d200.abs() <= 0.03)))

    x = B.episodes(A, core).dropna(subset=['f60'])
    y = x.groupby(x.Date.dt.year).f60.agg(次数='count', 平均='mean', 胜率=lambda s: (s > 0).mean())
    y[['平均', '胜率']] = (y[['平均', '胜率']] * 100).round(1)
    print('\n== 三个条件 按年 =='); print(y.to_string())
    print('没有信号的年份:', [yr for yr in range(2006, x.Date.dt.year.max() + 1) if yr not in y.index])

    print(f'\n== 懒人版: 恐慌时直接买指数 ETF ({START[:4]} 年起) ==')
    for s in B.ETFS:
        df = B.load(s)
        if df is None:
            continue
        df = df[df.index >= START]
        a = pd.DataFrame({'Date': df.index, 'sym': s, 'valid': True,
                          'f60': (df.Close.shift(-60) / df.Open.shift(-1) - 1).values})
        out = []
        for name, m in (('随便哪天', np.ones(len(a), bool)), ('VIX>25', (vix.Close.reindex(df.index, method='ffill') > 25).values)):
            r = B.episodes(a, pd.Series(m, index=a.index)).f60.dropna()
            out.append(f'{name} {len(r):>3} 次 {r.mean() * 100:+5.1f}% 胜率{(r > 0).mean() * 100:3.0f}%')
        print(f'{s:<5} ' + ' | '.join(out))

    x[['sym', 'Date', 'f20', 'f60', 'f250', 'mae60']].to_csv('out/episodes_ndx.csv', index=False)
    print('\n逐笔明细: out/episodes_ndx.csv')


if __name__ == '__main__':
    import os
    os.makedirs('out', exist_ok=True)
    main()
