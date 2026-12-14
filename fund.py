#!/usr/bin/env python3
"""把 SEC companyfacts 变成『每个交易日当时能看到的』基本面面板 (按披露日 filed 对齐, 不偷看未来)。
输出 fund/<SYM>.csv: Date, rev, ocf, capex, ni, cash, rev_yoy, ocf_yoy, runway_m, block_cash, warn_shrink, benign_capex, ps, ps_pct, val_low, fund_ok, has_fund
"""
import json, os, sys, glob, time
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')

R = '.'
os.makedirs(f'{R}/fund', exist_ok=True)
REV = ['Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax', 'SalesRevenueNet',
       'RevenueFromContractWithCustomerIncludingAssessedTax', 'SalesRevenueGoodsNet', 'Revenue',
       'RevenuesNetOfInterestExpense']
OCF = ['NetCashProvidedByUsedInOperatingActivities', 'NetCashProvidedByUsedInOperatingActivitiesContinuingOperations',
       'CashFlowsFromUsedInOperatingActivities']
CPX = ['PaymentsToAcquirePropertyPlantAndEquipment', 'PaymentsToAcquireProductiveAssets',
       'PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities',
       'PaymentsToAcquireOtherPropertyPlantAndEquipment']
NI = ['NetIncomeLoss', 'ProfitLoss', 'ProfitLossAttributableToOwnersOfParent']
CASH_ALL = ['CashCashEquivalentsAndShortTermInvestments']
CASH = ['CashAndCashEquivalentsAtCarryingValue', 'CashAndCashEquivalents',
        'CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents']
STI = ['ShortTermInvestments', 'MarketableSecuritiesCurrent', 'AvailableForSaleSecuritiesCurrent',
       'AvailableForSaleSecuritiesDebtSecuritiesCurrent']
SHD = ['WeightedAverageNumberOfDilutedSharesOutstanding', 'DilutedWeightedAverageShares',
       'WeightedAverageNumberOfSharesOutstandingBasic', 'WeightedAverageShares']
EPS = ['EarningsPerShareDiluted', 'DilutedEarningsLossPerShare', 'EarningsPerShareBasic']


def raw(d, tags, want_unit=None):
    """合并多个 tag; 每个 (start,end) 取最早披露的那条。返回 DataFrame[start,end,val,filed]"""
    out = []
    for ns in ('us-gaap', 'ifrs-full', 'dei'):
        g = d['facts'].get(ns, {})
        for pri, t in enumerate(tags):
            if t not in g: continue
            units = g[t]['units']
            if want_unit == 'money':
                ks = [k for k in units if len(k) == 3 and k.isupper()]
            elif want_unit == 'shares':
                ks = [k for k in units if k == 'shares']
            elif want_unit == 'eps':
                ks = [k for k in units if '/shares' in k]
            else:
                ks = list(units)
            if not ks: continue
            k = max(ks, key=lambda k: len(units[k]))
            for e in units[k]:
                out.append((e.get('start'), e['end'], e['val'], e['filed'], pri, k))
    if not out:
        return pd.DataFrame(columns=['start', 'end', 'val', 'filed', 'pri', 'unit'])
    x = pd.DataFrame(out, columns=['start', 'end', 'val', 'filed', 'pri', 'unit'])
    for c in ('start', 'end', 'filed'):
        x[c] = pd.to_datetime(x[c])
    # 主货币: 条数最多的单位
    x = x[x.unit == x.unit.value_counts().idxmax()]
    x = x.sort_values(['filed', 'pri']).drop_duplicates(['start', 'end'], keep='first')
    return x


def ttm(x):
    """时期数 -> 每个期末的 TTM 值及其可见日。"""
    if x.empty: return pd.DataFrame(columns=['end', 'val', 'filed'])
    x = x.dropna(subset=['start']).copy()
    x['dur'] = (x.end - x.start).dt.days
    ann = x[(x.dur >= 340) & (x.dur <= 385)]
    res = []
    for E, g in x[x.dur <= 385].groupby('end'):
        a = g[g.dur >= 340]
        if len(a):
            r = a.iloc[0]; res.append((E, r.val, r.filed)); continue
        y = g.sort_values('dur').iloc[-1]          # 当年累计 YTD
        if y.dur < 60: continue
        A = ann[(ann.end - (y.start - pd.Timedelta(days=1))).abs() <= pd.Timedelta(days=10)]
        P = x[((x.end - (E - pd.Timedelta(days=365))).abs() <= pd.Timedelta(days=12)) & ((x.dur - y.dur).abs() <= 12)]
        if len(A) and len(P):
            res.append((E, A.iloc[0].val + y.val - P.iloc[0].val, max(y.filed, A.iloc[0].filed)))
    return pd.DataFrame(res, columns=['end', 'val', 'filed']).sort_values('end')


def inst(x):
    if x.empty: return pd.DataFrame(columns=['end', 'val', 'filed'])
    return x.sort_values('filed').drop_duplicates('end')[['end', 'val', 'filed']].sort_values('end')


def asof(tbl, idx, name):
    """按披露日对齐到交易日: 每天取『已披露的、期末最新』的值。"""
    if tbl.empty: return pd.DataFrame({name: np.nan, name + '_end': pd.NaT}, index=idx)
    tbl = tbl.copy()
    tbl['end'] = pd.to_datetime(tbl['end']).astype('datetime64[ns]'); tbl['filed'] = pd.to_datetime(tbl['filed']).astype('datetime64[ns]')
    tbl['val'] = tbl['val'].astype(float)
    idx = pd.DatetimeIndex(idx).astype('datetime64[ns]')
    t = tbl.sort_values(['filed', 'end']).copy()
    t['end'] = t['end'].cummax()                      # 防止后来补披露的旧期覆盖新期
    t = t.merge(tbl[['end', 'val']].drop_duplicates('end'), on='end', suffixes=('_x', ''))
    t = t.sort_values('filed').drop_duplicates('filed', keep='last')
    s = pd.merge_asof(pd.DataFrame({'Date': idx}), t[['filed', 'val', 'end']].rename(columns={'filed': 'Date'}),
                      on='Date').set_index('Date')
    return s.rename(columns={'val': name, 'end': name + '_end'})


def yoy(tbl):
    t = tbl.copy(); prev = []
    for E in t.end:
        p = t[(t.end - (E - pd.Timedelta(days=365))).abs() <= pd.Timedelta(days=12)]
        prev.append(p.val.iloc[0] if len(p) else np.nan)
    t['val'] = t.val.values / np.array(prev, dtype=float) - 1
    t.loc[np.array(prev, dtype=float) <= 0, 'val'] = np.nan
    return t


def splits(sym):
    p = f'{R}/fund/_split_{sym}.csv'
    if os.path.exists(p):
        s = pd.read_csv(p, parse_dates=['Date'])
        return s
    import yfinance as yf
    try:
        s = yf.Ticker({'SQ': 'XYZ'}.get(sym, sym)).splits
        s = pd.DataFrame({'Date': pd.to_datetime(s.index.tz_localize(None)), 'r': s.values})
    except Exception as e:
        print('split fail', sym, e); s = pd.DataFrame(columns=['Date', 'r'])
    s.to_csv(p, index=False); time.sleep(0.3)
    return s


def build(sym):
    px = pd.read_csv(f'{R}/data/{sym}.csv', parse_dates=['Date']).set_index('Date').sort_index()
    d = json.load(open(f'{R}/sec/{sym}.json'))
    px.index = pd.DatetimeIndex(px.index).astype('datetime64[ns]'); idx = px.index
    rev_t = ttm(raw(d, REV, 'money')); ocf_t = ttm(raw(d, OCF, 'money'))
    cpx_t = ttm(raw(d, CPX, 'money')); ni_t = ttm(raw(d, NI, 'money'))
    ca = inst(raw(d, CASH_ALL, 'money')); c1 = inst(raw(d, CASH, 'money')); c2 = inst(raw(d, STI, 'money'))
    if len(c1):
        m = c1.merge(c2[['end', 'val']], on='end', how='left', suffixes=('', '_s'))
        m['val'] = m.val + m.val_s.fillna(0)
        cash_t = pd.concat([ca, m[~m.end.isin(ca.end)][['end', 'val', 'filed']]]).sort_values('end')
    else:
        cash_t = ca
    f = pd.concat([asof(rev_t, idx, 'rev'), asof(ocf_t, idx, 'ocf'), asof(cpx_t, idx, 'capex'),
                   asof(ni_t, idx, 'ni'), asof(cash_t, idx, 'cash'),
                   asof(yoy(rev_t), idx, 'rev_yoy'), asof(yoy(ocf_t), idx, 'ocf_yoy')], axis=1)
    f['capex'] = f.capex.abs().fillna(0)
    fcf = f.ocf - f.capex
    age = (pd.Series(idx, index=idx) - f.rev_end).dt.days
    f['has_fund'] = f.rev.notna() & f.ocf.notna() & (age <= 480)
    f['runway_m'] = np.where(fcf < 0, f.cash / (-fcf) * 12, np.inf)
    f['block_cash'] = (f.ni < 0) & (fcf < 0) & (f.runway_m < 12)
    f['warn_shrink'] = (f.rev_yoy < 0) & ((f.ocf_yoy < 0) | (f.ocf < 0))
    f['benign_capex'] = (f.ocf > 0) & (fcf < 0) & (f.rev_yoy > 0)
    f['fund_ok'] = f.has_fund & ~f.block_cash & ~f.warn_shrink
    # 估值: P/S 相对自身过去5年分位
    sh = raw(d, SHD, 'shares')
    sh = sh.sort_values('filed').drop_duplicates('end')[['end', 'val', 'filed']] if len(sh) else sh
    e = raw(d, EPS, 'eps'); n = raw(d, NI, 'money')
    if len(e) and len(n):      # 多类股(如 GOOGL)用 净利/EPS 反推补缺
        j = e.merge(n, on=['start', 'end'], suffixes=('_e', '_n'))
        j = j[(j.val_e.abs() > 0.01)]
        j['val'] = j.val_n / j.val_e
        j['filed'] = j[['filed_e', 'filed_n']].max(axis=1)
        j = j[j.val > 0].sort_values('filed').drop_duplicates('end')[['end', 'val', 'filed']]
        sh = pd.concat([sh, j[~j.end.isin(sh.end)]]) if len(sh) else j
    sp = splits(sym)
    if len(sh):
        sh = sh.sort_values('end').reset_index(drop=True).copy()
        rawv = sh.val.astype(float).values; adj = rawv.copy(); fac = 1.0
        for i in range(len(sh) - 2, -1, -1):   # 从最新往回走, 遇到与真实拆股吻合的跳变就把更早的股数换算到今天口径
            rr = rawv[i + 1] / rawv[i]
            if rr > 1.8 or rr < 0.55:
                w = sp[(sp.Date > sh.end[i] - pd.Timedelta(days=30)) & (sp.Date < sh.end[i + 1] + pd.Timedelta(days=200))] if len(sp) else sp
                if len(w):
                    k = float(np.prod(w.r.values))
                    if 0.6 < rr / k < 1.6: fac *= k
            adj[i] = rawv[i] * fac
        sh['val'] = adj
        f = pd.concat([f, asof(sh, idx, 'shares')], axis=1)
        f['ps'] = px.Close * f.shares / f.rev.where(f.rev > 0)
        # 股数跳变保护: 相邻披露股数变化 >2.5 倍视为拆股错位, 该段 ps 作废
        jump = (f.shares / f.shares.shift(1)).pipe(lambda r: (r > 2.5) | (r < 0.4))
        f['ps_bad'] = jump.rolling(1300, min_periods=1).max().astype(bool) if jump.any() else False
        f['ps_pct'] = f.ps.rolling(1260, min_periods=500).rank(pct=True)
        f['val_low'] = (f.ps_pct <= 0.30) & f.has_fund & ~f.ps_bad
    else:
        f['ps'] = np.nan; f['ps_pct'] = np.nan; f['val_low'] = False; f['ps_bad'] = False
    f.to_csv(f'{R}/fund/{sym}.csv')
    return f


if __name__ == '__main__':
    rows = []
    for p in sorted(glob.glob(f'{R}/sec/*.json')):
        sym = os.path.basename(p)[:-5]
        if not os.path.exists(f'{R}/data/{sym}.csv'): continue
        try:
            f = build(sym)
        except Exception as e:
            print('ERR', sym, repr(e)); continue
        h = f[f.has_fund]
        last = f.iloc[-1]
        rows.append(dict(sym=sym, 首日=str(h.index[0].date()) if len(h) else '-', 覆盖天=len(h),
                         过关占比=round(h.fund_ok.mean(), 2) if len(h) else np.nan,
                         现金拦=round(h.block_cash.mean(), 2) if len(h) else np.nan,
                         双缩=round(h.warn_shrink.mean(), 2) if len(h) else np.nan,
                         估值低占比=round(h.val_low.mean(), 2) if len(h) else np.nan,
                         ps跳变=bool(f.ps_bad.any()),
                         今_rev_yoy=round(last.rev_yoy, 2), 今_ocf_yoy=round(last.ocf_yoy, 2),
                         今_跑道月=round(min(last.runway_m, 999), 0), 今_ps分位=round(last.ps_pct, 2),
                         今_过关=bool(last.fund_ok), 今_估值低=bool(last.val_low), 今_良性capex=bool(last.benign_capex)))
    T = pd.DataFrame(rows)
    T.to_csv(f'{R}/fund/_summary.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print(T.to_string(index=False))
