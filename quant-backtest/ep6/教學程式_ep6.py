# 量化回測教室 第 6 集：參數掃描與熱力圖，什麼叫過度擬合（52 週高點，台指期微台 1 口，含成本）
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

# ===== 第 6 集：參數掃描與熱力圖——52 週高點 =====
# 訊號：收盤 ÷ 過去 N 天最高價 ≥ k → 持有（離高點很近時才抱）
def high_signal(N, k):
    return (c / c.rolling(N).max() >= k).astype(int)

Ns = [20, 60, 120, 250]
ks = [0.90, 0.92, 0.94, 0.95, 0.96, 0.98]
grid = pd.DataFrame(index=Ns, columns=ks, dtype=float)
for N in Ns:
    for k in ks:
        grid.loc[N, k] = stats(backtest(high_signal(N, k), *TRAIN))[2]   # 只在訓練段掃
print("訓練段夏普（列＝N 天，欄＝k）")
print(grid.round(2))
print("訓練段 買進持有 夏普", round(stats(backtest(always, *TRAIN))[2], 2))

# 測試段只跑一次：看看「尖峰」和「高原中心」各自怎麼樣
for N, k in [(20, 0.95), (120, 0.95)]:
    show(backtest(high_signal(N, k), *TEST), f"測試段 N={N} k={k}")
show(backtest(always, *TEST), "測試段 買進持有")
