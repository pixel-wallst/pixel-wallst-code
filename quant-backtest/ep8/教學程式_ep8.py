# 量化回測教室 第 8 集：測太多次的陷阱——多重測試與 Deflated Sharpe（FOMC 週期，台指期微台 1 口）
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

FOMC_DATES = [
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22",
    "2021-11-03", "2021-12-15", "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14", "2023-02-01", "2023-03-22",
    "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18",
    "2024-11-07", "2024-12-18", "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10", "2026-01-28", "2026-03-18",
    "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28",
]   # 來源：federalreserve.gov FOMC 會議日程

# ===== 第 8 集：測太多次的陷阱——擲硬幣實驗與 FOMC 週期 =====
# ① 擲硬幣：每天隨機決定持有或空手，做 200 個「策略」，只在訓練段比夏普（不計成本，純看運氣）
rng = np.random.default_rng(2026)
coins = [pd.Series((rng.random(len(df)) < 0.5).astype(int), index=df.index) for _ in range(200)]
def nocost(sig, start, end):
    hold = sig.shift(1).fillna(0).loc[start:end]
    return 320_000 + (df["Close"].diff().fillna(0).loc[start:end] * hold * 10).cumsum()
sh = np.array([stats(nocost(s, *TRAIN))[2] for s in coins])
best = int(sh.argmax())
print(f"200 枚硬幣：夏普中位數 {np.median(sh):.2f}，最好的 {sh.max():.2f}，贏過買進持有 0.73 的有 {(sh > 0.73).sum()} 個")
show(nocost(coins[best], *TEST), "最好的那枚硬幣 測試段")

# ② FOMC 週期（美國聯準會利率會議）：決議後第幾週
fomc = pd.to_datetime(FOMC_DATES)                    # 會議日程事先公告，不算偷看
days = df.index
day0 = np.array(sorted({days.searchsorted(d, side="right") - 1 for d in fomc}))   # 台灣第 0 天（再提前 1 天）
week = np.full(len(days), np.nan)
for i in range(len(days)):
    if (day0 == i + 1).any():
        week[i] = 0
    elif (day0 <= i).any():
        week[i] = (i - day0[day0 <= i][-1] + 1) // 5
week_next = pd.Series(np.r_[week[1:], np.nan], index=days)   # 明天落在第幾週
ma60 = c > c.rolling(60).mean()
signal = (week_next.isin([0, 2]) & ma60).astype(int)
show(backtest(signal, *TRAIN), "訓練段 FOMC 第 0、2 週＋60 日均線")
print("訓練段交易", n_trades(signal, *TRAIN), "筆")

# ③ Deflated Sharpe（Bailey & López de Prado, 2014）：測了 N 組之後，「純靠運氣」最好大概會有多高
from scipy.stats import norm, skew, kurtosis
def deflated_sharpe(eq, trial_sharpes):
    r = eq.pct_change().dropna(); T = len(r); sr = r.mean() / r.std()
    v = np.var(np.array(trial_sharpes) / np.sqrt(252)); N = len(trial_sharpes); g = 0.5772
    sr0 = np.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr ** 2)
    return norm.cdf(z), sr0 * np.sqrt(252)
trials = pd.read_csv("FOMC週期_488組夏普.csv")["Sharpe"]     # 研究時一共試了 488 組
p, luck = deflated_sharpe(backtest(signal, *TRAIN), trials)
print(f"試了 {len(trials)} 組，純靠運氣的最好夏普約 {luck:.2f}；DSR {p:.2f}（越接近 1 越可信）")
show(backtest(signal, *TEST), "測試段 FOMC 第 0、2 週＋60 日均線")
show(backtest(always, *TEST), "測試段 買進持有")
