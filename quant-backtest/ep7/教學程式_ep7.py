# 量化回測教室 第 7 集：穩健度檢查——成本加倍、參數微調、拿掉最好的幾筆（星期效應，台指期微台 1 口）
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

# ===== 第 7 集：穩健度檢查——星期效應 =====
# 訊號：明天是星期三或星期四 → 持有（weekday：0＝星期一）
tomorrow = pd.Series(list(df.index[1:].weekday) + [-1], index=df.index)
def weekday_signal(days):
    return tomorrow.isin(days).astype(int)

sig = weekday_signal([2, 3])
show(backtest(sig, *TRAIN), "訓練段 週三、四")

# ① 成本加倍、三倍
for m in (2, 3):
    show(backtest(sig, *TRAIN, mult=m), f"成本 × {m}")

# ② 參數往旁邊挪一格
for name, dd in [("週二、三", [1, 2]), ("週四、五", [3, 4])]:
    show(backtest(weekday_signal(dd), *TRAIN), name)

# ③ 拿掉最賺的 3 筆
eq = backtest(sig, *TRAIN)
daily = eq.diff().fillna(eq.iloc[0] - 320_000)
h = sig.shift(1).fillna(0).loc[TRAIN[0]:TRAIN[1]]
trade_id = ((h > 0) & (h.shift(1).fillna(0) == 0)).cumsum().where(h > 0)
exit_day = (h == 0) & (h.shift(1).fillna(0) > 0)
trade_id[exit_day] = trade_id.ffill().shift(1)[exit_day]        # 出場那天的開盤跳空和成本也算進這一筆
per_trade = daily.groupby(trade_id).sum()
top3 = per_trade.nlargest(3).sum()
print(f"共 {len(per_trade)} 筆，總賺 {per_trade.sum():,.0f} 元，最賺 3 筆 {top3:,.0f} 元，拿掉後剩 {per_trade.sum() - top3:,.0f} 元")

# ④ 都檢查完，測試段只跑一次
show(backtest(sig, *TEST), "測試段 週三、四")
show(backtest(always, *TEST), "測試段 買進持有")
