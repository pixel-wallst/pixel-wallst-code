# 財報教室 第 1 集：用 Python 從 SEC 免費 API 抓財報數字（影片裡的數字就是這支程式印出來的）
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

# SEC 規定要附上自己的名字和 email（User-Agent），不然會被擋
headers = {"User-Agent": os.environ.get("SEC_USER_AGENT", "你的名字 your@email.com")}


def get_facts(cik):
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    return requests.get(url, headers=headers, timeout=60).json()


def series(facts, tag, months):
    """抓某個科目：months=12 拿整年（10-K），months=3 拿單季（10-Q）。同一期間留最新申報的那一筆。"""
    rows = pd.DataFrame(facts["facts"]["us-gaap"][tag]["units"]["USD"])
    rows = rows[rows.start.notna()].copy()
    days = (pd.to_datetime(rows.end) - pd.to_datetime(rows.start)).dt.days
    rows = rows[(days > 350) if months == 12 else (days.between(80, 100))]
    rows = rows.sort_values("filed").drop_duplicates("end", keep="last")
    return rows.set_index("end")["val"].sort_index() / 1e9      # 換成十億美元、照日期排


# ① Apple：十年營收、淨利
apple = get_facts(320193)
print(apple["entityName"], "可用的會計科目數：", len(apple["facts"]["us-gaap"]))
rev = series(apple, "RevenueFromContractWithCustomerExcludingAssessedTax", 12)
ni = series(apple, "NetIncomeLoss", 12)
table = pd.DataFrame({"營收": rev, "淨利": ni}).dropna().tail(10).round(1)
table["淨利率%"] = (table["淨利"] / table["營收"] * 100).round(1)
print("\n【Apple 年度】單位：十億美元\n" + table.to_string())

# ② Apple：單季營收（注意：第四季沒有 10-Q，要用全年減前三季）
q = series(apple, "RevenueFromContractWithCustomerExcludingAssessedTax", 3).tail(8).round(1)
print("\n【Apple 單季營收（10-Q 直接有的）】\n" + q.to_string())
fy = rev.iloc[-1]; fy_end = rev.index[-1]
three = series(apple, "RevenueFromContractWithCustomerExcludingAssessedTax", 3)
three = three[(three.index > str(pd.Timestamp(fy_end) - pd.Timedelta(days=360))[:10]) & (three.index < fy_end)]
print(f"\n最近一個會計年度（到 {fy_end}）：全年 {fy:.1f}，前三季合計 {three.sum():.1f}，第四季＝{fy - three.sum():.1f}")

# ③ 換一家：Microsoft（會計年度 6 月底結束；營收科目名稱一樣嗎？）
msft = get_facts(789019)
tags = [t for t in ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues") if t in msft["facts"]["us-gaap"]]
print("\nMicrosoft 有的營收科目：", tags)
mrev = series(msft, tags[0], 12).tail(5).round(1)
print("【Microsoft 年度營收】\n" + mrev.to_string())

# ④ 存成 CSV、畫圖
table.to_csv("apple_10y.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar([d[:4] for d in table.index], table["營收"], label="Revenue")
ax.bar([d[:4] for d in table.index], table["淨利"], label="Net income")
ax.set_ylabel("USD billions"); ax.legend(); ax.set_title("Apple (fiscal years)")
fig.tight_layout(); fig.savefig("apple_10y.png", dpi=150)
print("\n已存：apple_10y.csv、apple_10y.png")
