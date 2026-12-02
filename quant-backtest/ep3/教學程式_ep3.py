# 量化回測教室 第 3 集：隔天開盤成交＋手續費、期交稅、滑價、換月（50 日均線，台指期微台 1 口）
import pandas as pd

df = pd.read_csv("TX_連續.csv", parse_dates=["Date"], index_col="Date")
df = df.loc["2020-01":"2026-10"]
c = df["Adj Close"]
signal = (c >= c.rolling(50).mean()).astype(int)      # 上一集的訊號

# ① 隔天開盤成交：今天收盤的訊號，明天開盤才有部位
hold = signal.shift(1).fillna(0)       # 今天開盤起抱著的口數
df, hold = df.loc["2021-11":"2026-10"], hold.loc["2021-11":"2026-10"]   # 最近 5 年
prev = hold.shift(1).fillna(0)         # 昨晚抱著過夜的口數
gap = (df["Open"] - df["Close"].shift(1)).fillna(0) * prev   # 昨收到今開的跳空
day = (df["Close"] - df["Open"]) * hold              # 今開到今收
pnl = (gap + day) * 10

# ② 成本（每口、每邊）：手續費 25 元＋期交稅（契約金額 × 十萬分之二）＋滑價 2 點
def side_cost(price):
    return 25 + price * 10 * 0.00002 + 2 * 10

trade = (hold - prev).abs() * side_cost(df["Open_raw"])          # 進出場
roll = hold * df["換月"].astype(int) * 2 * side_cost(df["Close_raw"])  # 換月：平舊開新

def report(p, name):
    eq = 320_000 + p.cumsum()
    years = len(eq) / 252
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    mdd = (eq / eq.cummax() - 1).min()
    print(f"{name}：年化 {cagr:.1%}，最大回撤 {mdd:.1%}，期末 {eq.iloc[-1]:,.0f}")

roll.iloc[-1] = 0                      # 最後一天不用再換月
report(pnl, "隔天開盤成交（未計成本）")
report(pnl - trade - roll, "加上成本")
print(f"進出場 {int((hold - prev).abs().sum())} 次，換月 {int((roll > 0).sum())} 次，"
      f"成本合計 {(trade + roll).sum():,.0f} 元")
print(f"現在一邊成本約 {side_cost(df['Open_raw'].iloc[-1]):.0f} 元")
