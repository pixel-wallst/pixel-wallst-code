# 財報教室

用 SEC 的免費 companyfacts API 抓美股財報數字。

## 執行方式
```bash
pip install requests pandas matplotlib
# SEC 規定要附上自己的名字和 email
export SEC_USER_AGENT="你的名字 your@email.com"
cd financial-statements && python ep1/教學程式_ep1.py
```

| 集數 | 程式 | 內容 |
|---|---|---|
| 1 | `ep1/教學程式_ep1.py` | 抓 Apple 十年營收與淨利、單季、第四季推算、Microsoft |

程式僅供教學，不構成任何投資建議。
