"""股票池。原池 = 原帖看板的 49 只(G1/G2/G3)，对照 = 另加的「曾经热门后来走弱」的票(G4)。"""
G = {
    'G1': 'GOOGL META NVDA AMZN MSFT AAPL TSLA NOW NFLX ORCL CRM ADBE AVGO TSM'.split(),
    'G2': 'MU AMD MRVL INTC QCOM AMAT LRCX KLAC ASML TXN ON WDC STX SMCI'.split(),
    'G3': 'COIN PLTR OKLO RKLB NBIS AMPX SOFI BB HOOD MSTR RIVN SNOW NET DDOG CRWD SHOP SQ ROKU U AFRM UPST IONQ'.split(),
    'G4': 'PYPL BABA PTON ZM SNAP DOCU TDOC LCID NIO BYND W ETSY PINS TWLO Z ILMN BIDU JD WBA PARA'.split(),
}
# 「深跌」门槛(距 52 周高点的回撤)，按组不同
DEEP = {'G1': .25, 'G2': .35, 'G3': .45, 'G4': .35}
# 改过代码的票: 旧代码 -> 现在的代码
RENAME = {'SQ': 'XYZ', 'PARA': 'PSKY'}
STOCKS = [s for g in G.values() for s in g]
