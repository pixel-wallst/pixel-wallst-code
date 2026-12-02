"""
量化回測教室｜下載台指期日線，產生 TX_連續.csv（所有集數的教學程式都讀這個檔）

資料來源：FinMind 公開 API（https://finmindtrade.com/），免費使用不需金鑰，但有次數上限；
若有 FinMind 帳號，可設環境變數 FINMIND_TOKEN 提高上限。

    pip install pandas
    python 下載資料.py                 # 從 2001 年抓到今天，約需幾分鐘
    python 下載資料.py --since 2020-01-01

輸出欄位：
  Open/High/Low/Close        加減法向後還原（算點數損益用，早年可能是負數）
  Adj Open/High/Low/Close    比例還原（算報酬率、指標用）
  *_raw                      當天實際合約價格
  合約 / 換月                當天用哪個月份 / 這天收盤後換到下一個月份
"""
import argparse, json, os, time, urllib.parse, urllib.request
from datetime import date, timedelta

import pandas as pd

API = "https://api.finmindtrade.com/api/v4/data"


def finmind(params):
    tok = os.environ.get("FINMIND_TOKEN", "").strip()
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params),
                                 headers={"Authorization": f"Bearer {tok}"} if tok else {})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                js = json.loads(r.read())
            if js.get("status") not in (200, None):
                raise RuntimeError(js.get("msg"))
            return pd.DataFrame(js.get("data", []))
        except Exception as e:
            print("FinMind 重試", i + 1, e)
            time.sleep(20 * (i + 1))
    raise SystemExit("FinMind 連不上或額度用完，下次再跑")


def fetch(since):
    parts = []
    y0 = since.year
    for y in range(y0, date.today().year + 1):
        s = max(since, date(y, 1, 1))
        df = finmind({"dataset": "TaiwanFuturesDaily", "data_id": "TX",
                      "start_date": s.isoformat(), "end_date": date(y, 12, 31).isoformat()})
        print(y, len(df), "筆", list(df.columns) if y == y0 else "")
        parts.append(df)
        time.sleep(2)
    df = pd.concat(parts, ignore_index=True)
    if "trading_session" in df:                      # 只要日盤（position）；早年沒有夜盤欄位
        df = df[df["trading_session"].astype(str).str.lower().isin(["position", "regular", "nan", ""])]
    df["contract_date"] = df["contract_date"].astype(str).str.strip()
    df = df[df["contract_date"].str.fullmatch(r"\d{6}")]     # 排除價差單（202311/202312）與週契約（202311W1）
    df = df.rename(columns={"date": "Date", "open": "Open", "max": "High", "min": "Low", "close": "Close",
                            "volume": "Volume", "settlement_price": "Settle", "open_interest": "OI", "contract_date": "合約"})
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ["Open", "High", "Low", "Close", "Volume", "Settle", "OI"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["Close"] > 0) & (df["Open"] > 0)]
    return df[[c for c in ["Date", "合約", "Open", "High", "Low", "Close", "Volume", "Settle", "OI"] if c in df]]


def third_wed(ym):
    d = date(int(ym[:4]), int(ym[4:]), 1)
    d += timedelta(days=(2 - d.weekday()) % 7)
    return d + timedelta(days=14)


def build(raw):
    """連續月：每天用「最後交易日 > 今天」的最近月份；最後交易日前一天收盤換月。"""
    raw = raw.sort_values(["Date", "合約"]).drop_duplicates(["Date", "合約"], keep="last")
    last_seen = raw.groupby("合約")["Date"].max()
    today = raw["Date"].max()
    last_day = {}
    for c, d in last_seen.items():
        tw = pd.Timestamp(third_wed(c))
        last_day[c] = d if d < today or d >= tw else tw     # 已到期：資料最後一天；還在交易：第三個週三（遇假日會差一兩天）
    days = sorted(raw["Date"].unique())
    by = {d: g.set_index("合約") for d, g in raw.groupby("Date")}
    rows = []
    for d in days:
        g = by[d]
        cand = sorted(c for c in g.index if last_day[c] > d)
        if not cand:
            continue
        c = cand[0]
        r = g.loc[c]
        rows.append({"Date": d, "合約": c, "Open_raw": r.Open, "High_raw": r.High, "Low_raw": r.Low, "Close_raw": r.Close,
                     "Volume": r.get("Volume"), "次月": cand[1] if len(cand) > 1 else None,
                     "次月Close": g.loc[cand[1], "Close"] if len(cand) > 1 else None})
    s = pd.DataFrame(rows).set_index("Date")
    s["換月"] = s["合約"] != s["合約"].shift(-1)
    s.iloc[-1, s.columns.get_loc("換月")] = False
    # 向後還原（加減法）：換月日收盤的價差（次月−近月）加到換月日（含）以前的所有價格
    gaps = (s["次月Close"] - s["Close_raw"]).where(s["換月"], 0.0).fillna(0.0)
    adj = gaps[::-1].cumsum()[::-1]               # 含換月日當天：當天收盤仍是舊合約，加上這次價差才能接到隔天新合約
    for k in ["Open", "High", "Low", "Close"]:
        s[k] = s[f"{k}_raw"] + adj
    s["還原調整"] = adj
    # 比例還原（乘法）：給指標、報酬率用，永遠是正數。加減法還原的早年價格會變負數（長期逆價差累積），不能拿來算百分比。
    ratio = (s["次月Close"] / s["Close_raw"]).where(s["換月"], 1.0).fillna(1.0)
    f = ratio[::-1].cumprod()[::-1]
    for k in ["Open", "High", "Low", "Close"]:
        s[f"Adj {k}"] = s[f"{k}_raw"] * f / f.iloc[-1]
    return s[["Open", "High", "Low", "Close", "Adj Open", "Adj High", "Adj Low", "Adj Close",
              "Open_raw", "High_raw", "Low_raw", "Close_raw", "Volume", "合約", "換月", "還原調整"]]



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2001-01-01")
    a = ap.parse_args()
    raw = fetch(date.fromisoformat(a.since))
    s = build(raw)
    s.to_csv("TX_連續.csv")
    print("完成：TX_連續.csv", s.index.min().date(), "～", s.index.max().date(), len(s), "天")
