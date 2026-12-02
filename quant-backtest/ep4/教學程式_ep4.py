# 量化回測教室 第 4 集：日期處理——事件型訊號（結算週效應，台指期微台 1 口，含成本）
import numpy as np
import pandas as pd

df = pd.read_csv("TX_連續.csv", parse_dates=["Date"], index_col="Date")
df = df.loc["2020-01":"2026-10"]
c = df["Adj Close"]


def side_cost(price, mult=1.0):            # 每口每邊：手續費 25＋期交稅＋滑價 2 點（第 3 集）
    return (25 + price * 10 * 0.00002 + 2 * 10) * mult


def backtest(signal, start="2021-11-01", end="2026-10-31", mult=1.0):
    """第 3 集的回測：收盤出訊號、隔天開盤成交、扣成本與換月。回傳每天淨值。"""
    hold = signal.reindex(df.index).fillna(0).shift(1).fillna(0)
    d, hold = df.loc[start:end], hold.loc[start:end]
    prev = hold.shift(1).fillna(0)
    gap = (d["Open"] - d["Close"].shift(1)).fillna(0) * prev
    day = (d["Close"] - d["Open"]) * hold
    trade = (hold - prev).abs() * side_cost(d["Open_raw"], mult)
    roll = hold * d["換月"].astype(int) * 2 * side_cost(d["Close_raw"], mult)
    roll.iloc[-1] = 0
    return 320_000 + ((gap + day) * 10 - trade - roll).cumsum()


def stats(eq):
    r = eq.pct_change().dropna()
    years = len(eq) / 252
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    mdd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252)     # 夏普：每承擔一份波動，換到多少報酬
    return cagr, mdd, sharpe


def show(eq, name):
    cagr, mdd, sh = stats(eq)
    print(f"{name}：年化 {cagr:.1%}，最大回撤 {mdd:.1%}，夏普 {sh:.2f}")


def n_trades(signal, start="2021-11-01", end="2026-10-31"):
    h = signal.reindex(df.index).fillna(0).shift(1).fillna(0).loc[start:end]
    return int(((h > 0) & (h.shift(1).fillna(0) == 0)).sum())


always = pd.Series(1, index=df.index)          # 買進持有
TRAIN = ("2021-11-01", "2024-10-31")           # 訓練段（前 3 年）
TEST = ("2024-11-01", "2026-10-31")            # 測試段（後 2 年，只跑一次）

# ===== 第 4 集：日期處理——結算週效應 =====
# ① 結算日：每個月第三個星期三（遇休市往後找第一個交易日）
days = df.index
settle = []
for m in pd.period_range(days[0], days[-1], freq="M"):
    first = pd.Timestamp(m.year, m.month, 1)
    wed3 = first + pd.Timedelta(days=(2 - first.weekday()) % 7 + 14)
    i = days.searchsorted(wed3)
    if i < len(days):
        settle.append(days[i])
settle = pd.DatetimeIndex(settle)
print(settle[(settle >= "2022-06") & (settle < "2022-09")].date)

# ② 明天距離下一個結算日還有幾個交易日（0＝明天就是結算日）
pos = np.arange(len(days))
sp = days.get_indexer(settle)
k = np.searchsorted(sp, pos + 1)
r = pd.Series(pos + 1 - sp[np.minimum(k, len(sp) - 1)], index=days)
print(r.loc["2022-06-01":"2022-06-16"].to_dict())

# ③ 訊號：明天落在結算日前 8～4 個交易日 → 持有
signal = r.between(-8, -4).astype(int)
show(backtest(always), "買進持有")
show(backtest(signal), "結算前 8 天起抱 5 天")
print(f"在場時間 {signal.loc['2021-11':'2026-10'].mean():.0%}，交易 {n_trades(signal)} 筆")
