# 量化回測教室 第 1 集：讀資料、算報酬、畫淨值（台指期買進持有，未計成本）
import pandas as pd

# ① 讀資料：台指期日線（近月連續，日盤）
df = pd.read_csv("TX_連續.csv",
                 parse_dates=["Date"],
                 index_col="Date")
df = df.loc["2021-11":"2026-10"]          # 最近 5 年
print(df[["Close_raw",
          "Adj Close"]].tail(3))

# ② 日報酬：用還原價，換月才不跳價
ret = df["Adj Close"].pct_change()

# ③ 微台 1 口：每點 10 元
pnl = df["Adj Close"].diff() * 10
pnl = pnl.fillna(0)
equity = 320_000 + pnl.cumsum()           # 32 萬台幣起

# ④ 年化報酬與最大回撤
years = len(df) / 252
eq = equity
total = eq.iloc[-1] / eq.iloc[0]
cagr = total ** (1 / years) - 1
mdd = (eq / eq.cummax() - 1).min()
print(f"{cagr:.1%}  {mdd:.1%}")

# ⑤ 畫淨值
equity.plot(title="台指期 1 口買進持有（微台）")
