"""通知：把預測與規則提醒寄到使用者的 Email。

設定全部放在 GitHub Secrets（不寫進 repo，也不印在公開的 Actions log）：
  MAIL_USER  寄件的 Gmail 帳號
  MAIL_PASS  Gmail「應用程式密碼」（16 碼，不是登入密碼）
  MAIL_TO    收件地址（可用逗號分隔多個；可以和寄件者相同）
  MAIL_HOST / MAIL_PORT  選填，預設 smtp.gmail.com / 465

沒有設定時一律靜默略過；寄信失敗只發警告，不影響預測與頁面。
信件內容只有公開的預測與市場資料，不含任何個人持股。
"""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

URL = "https://Markwu27928.github.io/tw-stock-backtest/today.html"
FOOT = "\n頁面：" + URL + "\n（僅供研究，不構成投資建議）"
NAMES = {"0050": "元大台灣50", "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "1717": "長興"}


def configured() -> bool:
    return all(os.getenv(k) for k in ("MAIL_USER", "MAIL_PASS", "MAIL_TO"))


def send(subject: str, body: str) -> bool:
    """寄出一封信；未設定回傳 False。不印出收件者與密碼。"""
    if not configured():
        print("Email 未設定（MAIL_USER / MAIL_PASS / MAIL_TO），略過通知")
        return False
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.environ["MAIL_USER"]
    msg["To"] = os.environ["MAIL_TO"]
    msg.set_content(body)
    try:
        with smtplib.SMTP_SSL(os.getenv("MAIL_HOST", "smtp.gmail.com"), int(os.getenv("MAIL_PORT", "465")), timeout=30) as s:
            s.login(os.environ["MAIL_USER"], os.environ["MAIL_PASS"])
            s.send_message(msg)
    except Exception as e:  # noqa: BLE001  寄信失敗不能影響主流程
        print(f"::warning title=Email::寄信失敗：{type(e).__name__}")
        return False
    print(f"Email 已寄出：{subject}")
    return True


# ---------------------------------------------------------------- 格式
def _pct(x, d=2, sign=True) -> str:
    if x is None:
        return "—"
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def _conf(p: dict) -> str:
    acc = p.get("bucket_acc")
    if acc is None:
        return f"收漲機率 {_pct(p.get('prob_up'), 0, False)}" if p.get("prob_up") is not None else ""
    s = f"同幅度命中率 {_pct(acc, 0, False)}"
    return s + "（接近擲硬幣，參考價值低）" if acc < 0.6 else s


def _dir(up: bool) -> str:
    return "收漲" if up else "收跌"


def preopen(day: dict) -> tuple[str, str] | None:
    p = day.get("preopen") or {}
    if p.get("status") != "ok":
        return None
    x = p.get("inputs") or {}
    sub = f"【08:20 預測】今日{_dir(p['pred_up'])}・{_conf(p)}"
    lines = [f"{day['date']} 開盤前預測：{_dir(p['pred_up'])}", _conf(p),
             f"依據：台指期夜盤 {_pct(x.get('night_ret'))}・S&P 500 {_pct(x.get('spx'))}・"
             f"費半 {_pct(x.get('sox'))}・台積電 ADR {_pct(x.get('tsm'))}"]
    if p.get("prob_up") is not None and p.get("prob_n"):
        lines.append(f"歷史上同方向、同幅度的 {p['prob_n']:,} 天中，收漲 {_pct(p['prob_up'], 0, False)}。")
    lines.append(f"產生時間 {p.get('made_at', '')}")
    return sub, "\n".join(x for x in lines if x) + "\n" + FOOT


def intraday(day: dict) -> tuple[str, str] | None:
    p = day.get("intraday") or {}
    if p.get("status") != "ok":
        return None
    sub = (f"【09:40 預測】{_dir(p['pred_up'])}・預估 {p['close_mid']:,.0f}"
           f"（{p['close_lo']:,.0f}～{p['close_hi']:,.0f}）")
    lines = [f"{day['date']} 09:40 盤中預測：{_dir(p['pred_up'])}", _conf(p),
             f"09:40 指數 {p['index']:,.0f}（{_pct(p['index'] / p['prev'] - 1)}），昨收 {p['prev']:,.0f}",
             f"收盤預估 {p['close_mid']:,.0f}，80% 區間 {p['close_lo']:,.0f}～{p['close_hi']:,.0f}",
             f"產生時間 {p.get('made_at', '')}"]
    return sub, "\n".join(x for x in lines if x) + "\n" + FOOT


def watch_items(rec: dict) -> list[str]:
    from .today_page import _watch, rule_lots
    return [w for t in rule_lots(rec) for w in _watch(t, long=False)]


def exits_today(rec: dict, today: str) -> list[str]:
    from .today_page import rule_sold_today
    return rule_sold_today(rec, today)


def long_today(rec: dict) -> list[str]:
    """今天第一次超過 60 個交易日的個股批次（只在那一天提醒）。"""
    from .rule_rebound import WARN_DAYS
    from .today_page import rule_lots
    return [f"{t['asset']} {NAMES.get(t['asset'], '')}（{t['entry_date'][5:]} 批）已持有 {t['days']} 個交易日"
            for t in rule_lots(rec) if t.get("long") and t["days"] == WARN_DAYS + 1]


def midday(day: dict, prev: dict | None) -> tuple[str, str] | None:
    """只有出現買進訊號、有出場，或有新的『快觸發』項目時才寄。"""
    m = day.get("midday") or {}
    if m.get("status") != "ok":
        return None
    today = day["date"]
    ex = exits_today(m, today)
    watch = watch_items(m)
    old = set(watch_items((prev or {}).get("rule") or (prev or {}).get("midday") or {}))
    fresh = [w for w in watch if w not in old]
    if not (m.get("new") or ex or fresh):
        return None
    head = []
    if m.get("new"):
        head.append("出現買進訊號")
    if ex:
        head.append("出場條件觸發")
    if fresh and not head:
        head.append("接近出場條件")
    sub = f"【12:40 規則】{'・'.join(head)}"
    lines = [f"{today} 12:40 超跌反彈規則（盤中暫定，收盤後會再確認）",
             f"加權指數 {m['index']:,.0f}・RSI {m['rsi']:.1f}（需 < 30）・布林下軌 {m['lower']:,.0f}"]
    if m.get("new"):
        lines.append("⚠️ 加權指數 RSI 低於 30 且碰到布林下軌：出現買進訊號，每個標的買一批。")
        for a in m.get("skipped_today") or []:
            lines.append(f"{a} {NAMES.get(a, '')}：已滿 3 批，略過")
    if ex:
        lines.append("以目前價格，今天收盤會觸發：" + "；".join(ex))
    if fresh:
        lines.append("接近出場：" + "；".join(fresh))
    return sub, "\n".join(lines) + "\n" + FOOT


def close(day: dict) -> tuple[str, str] | None:
    c = day.get("close") or {}
    if c.get("status") != "ok":
        return None
    p, i, r = day.get("preopen") or {}, day.get("intraday") or {}, day.get("rule") or {}
    mark = lambda x: "—" if x.get("hit") is None else ("✓" if x["hit"] else "✗")
    sub = f"【13:45 收盤】{c['index']:,.0f}（{_pct(c['chg'])}）・08:20 {mark(p)}・09:40 {mark(i)}"
    b = c.get("breadth") or {}
    lines = [f"{day['date']} 收盤總結", f"加權指數 {c['index']:,.2f}（{_pct(c['chg'])}）"
             + (f"・成交 {c['value'] / 1e8:,.0f} 億" if c.get("value") else "")]
    if b:
        lines.append(f"上漲 {b['up']}（漲停 {b['limit_up']}）・下跌 {b['down']}（跌停 {b['limit_down']}）")
    if p.get("status") == "ok":
        lines.append(f"08:20 預測{_dir(p['pred_up'])}：{'命中' if p.get('hit') else '未命中'}")
    if i.get("status") == "ok":
        rng = "" if i.get("in_range") is None else ("，收盤在區間內" if i["in_range"] else "，收盤超出區間")
        lines.append(f"09:40 預測{_dir(i['pred_up'])}：{'命中' if i.get('hit') else '未命中'}{rng}")
    if r:
        ex = exits_today(r, day["date"])
        lines.append("超跌反彈規則：" + ("⚠️ 出現買進訊號，每個標的買一批" if r.get("new") else "無買進訊號")
                     + ("；今天觸發賣出：" + "；".join(ex) if ex else "；今天無賣出"))
        w = watch_items(r)
        if w:
            lines.append("留意：" + "；".join(w))
        for x in long_today(r):
            lines.append(f"⏰ {x}，超過 60 天仍未出場（只提醒，不自動賣出）")
    return sub, "\n".join(lines) + "\n" + FOOT


def test_message(day: dict) -> tuple[str, str]:
    return ("【測試】盤勢通知",
            "這是一封測試信：看到這封信，代表 GitHub 上的寄信設定正確。\n"
            f"之後每個交易日會寄：08:20 預測、09:40 預測、12:40（有訊號才寄）、13:45 收盤總結。\n{FOOT}")
