"""从美国证监会(SEC EDGAR)拉每家公司的历史财报(companyfacts)到 sec/。免费，不用 key。
SEC 要求请求头带上你自己的联系方式: export SEC_UA="你的名字 你的邮箱"
"""
import json, os, sys, time, urllib.request
from pool import STOCKS, RENAME

ua = os.environ.get('SEC_UA')
if not ua:
    sys.exit('先设置环境变量 SEC_UA，例如: export SEC_UA="yourname you@example.com" (SEC 要求带联系方式)')
UA = {'User-Agent': ua, 'Accept-Encoding': 'identity'}


def get(u):
    for _ in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
        except Exception as e:
            err = e; time.sleep(3)
    raise err


os.makedirs('sec', exist_ok=True)
tk = json.loads(get('https://www.sec.gov/files/company_tickers.json'))
m = {v['ticker']: v['cik_str'] for v in tk.values()}
for s in STOCKS:
    cik = m.get(s) or m.get(RENAME.get(s, ''))
    if not cik:
        print('NOCIK', s); continue
    p = f'sec/{s}.json'
    if os.path.exists(p) and os.path.getsize(p) > 1000:
        continue
    try:
        b = get(f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json')
        open(p, 'wb').write(b); print(s, cik, len(b) // 1024, 'KB')
    except Exception as e:
        print('FAIL', s, cik, e)
    time.sleep(0.25)
