# 量化回測教室 第 2 集：第一個訊號——均線，以及「偷看未來」（台指期，未計成本）
import pandas as pd

df = pd.read_csv("TX_連續.csv", parse_dates=["Date"], index_col="Date")
df = df.loc["2020-01":"2026-10"]                 # 多讀一年，均線才算得出來
c = df["Adj Close"]

# ① 訊號：收盤價站上 50 日均線 → 1（持有），否則 0（空手）
ma50 = c.rolling(50).mean()
signal = (c >= ma50).astype(int)

# ② 只看最近 5 年；每天漲跌幾元（微台 1 口，每點 10 元）
c = c.loc["2021-11":"2026-10"]
move = c.diff().fillna(0) * 10

# ③ 錯誤示範：用「今天收盤」的訊號賺「今天」的漲跌 → 偷看未來
wrong = signal * move
# ④ 正確：今天的部位是「昨天收盤」決定的 → shift(1)
right = signal.shift(1) * move

def report(pnl, name):
    pnl = pnl.loc["2021-11":"2026-10"].fillna(0)
    eq = 320_000 + pnl.cumsum()
    years = len(eq) / 252
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    mdd = (eq / eq.cummax() - 1).min()
    print(f"{name}：年化 {cagr:.1%}，最大回撤 {mdd:.1%}，期末 {eq.iloc[-1]:,.0f}")
    return eq

report(move, "買進持有")
report(wrong, "偷看未來")
report(right, "正確 shift(1)")
print(f"在場時間 {signal.loc['2021-11':'2026-10'].mean():.0%}")
