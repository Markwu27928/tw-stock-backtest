"""Email 通知：未設定時靜默、寄信內容、每日只寄一次、不洩漏收件者。"""
from __future__ import annotations

import smtplib

import pytest

from src import config, market, notify

DAY = {
    "date": "2026-12-02",
    "preopen": {"status": "ok", "made_at": "08:21", "pred_up": False, "prob_up": 0.19, "prob_n": 211,
                "bucket_acc": 0.83, "inputs": {"night_ret": -0.0053, "spx": 0.016, "sox": 0.0469, "tsm": 0.0321}, "hit": False},
    "intraday": {"status": "ok", "made_at": "09:41", "pred_up": True, "prob_up": 0.97, "bucket_acc": 0.97, "index": 41745.0,
                 "prev": 41120.0, "close_mid": 41773.0, "close_lo": 41038.0, "close_hi": 42484.0, "hit": True, "in_range": True},
    "close": {"status": "ok", "index": 41540.04, "chg": 0.0102, "value": 1.0084e12,
              "breadth": {"up": 678, "down": 324, "flat": 82, "limit_up": 53, "limit_down": 0}},
}


def _pos(gap=0.002, macd_exit=None, days=20):
    """規則 v2 的一批：已達 3%，大盤半續抱中；gap＝加權指數高於 20 日線多少。"""
    return [{"asset": "2317", "entry_date": "2026-11-03", "entry_price": 245.5, "now_price": 255.0, "now_ret": 0.04,
             "days": days, "long": days > 60, "open": True,
             "macd": {"hist": [0.2, 0.5, 0.9], "shrink": 0, "sold": macd_exit is not None},
             "mkt": {"index": 40000 * (1 + gap), "ma": 40000.0, "reached": True, "sold": False},
             "macd_exit": macd_exit, "mkt_exit": None}]


class FakeSMTP:
    sent = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, user, pw):
        FakeSMTP.login_args = (user, pw)

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


@pytest.fixture()
def smtp(monkeypatch):
    FakeSMTP.sent = []
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTP)
    for k, v in (("MAIL_USER", "sender@example.com"), ("MAIL_PASS", "app-password-x"), ("MAIL_TO", "me@example.com")):
        monkeypatch.setenv(k, v)
    return FakeSMTP


def test_unconfigured_is_silent(monkeypatch, capsys):
    for k in ("MAIL_USER", "MAIL_PASS", "MAIL_TO"):
        monkeypatch.delenv(k, raising=False)
    assert notify.send("s", "b") is False
    assert "未設定" in capsys.readouterr().out


def test_send_uses_ssl_login_and_never_prints_address(smtp, capsys):
    assert notify.send("標題", "內容") is True
    m = smtp.sent[0]
    assert m["To"] == "me@example.com" and m["From"] == "sender@example.com" and m["Subject"] == "標題"
    assert smtp.login_args == ("sender@example.com", "app-password-x")
    out = capsys.readouterr().out
    assert "me@example.com" not in out and "app-password-x" not in out and "sender@example.com" not in out


def test_send_failure_does_not_raise(monkeypatch, capsys):
    class Boom(FakeSMTP):
        def login(self, *a):
            raise smtplib.SMTPAuthenticationError(535, b"bad")
    monkeypatch.setattr(smtplib, "SMTP_SSL", Boom)
    for k in ("MAIL_USER", "MAIL_PASS", "MAIL_TO"):
        monkeypatch.setenv(k, "x@example.com")
    assert notify.send("s", "b") is False
    assert "::warning" in capsys.readouterr().out


def test_message_builders():
    sub, body = notify.preopen(DAY)
    assert "今日收跌" in sub and "同幅度命中率 83%" in sub and "211" in body and "夜盤 -0.53%" in body
    sub, body = notify.intraday(DAY)
    assert "收漲" in sub and "41,773" in sub and "41,038" in body
    sub, body = notify.close({**DAY, "rule": {"new": False, "open": {"2317": _pos()}, "recent": []}})
    assert "41,540" in sub and "08:20 ✗" in sub and "09:40 ✓" in sub and "留意" in body and "鴻海" in body
    assert "http" in body and "不構成投資建議" in body


def test_low_confidence_is_flagged():
    day = {"date": "2026-12-02", "preopen": dict(DAY["preopen"], bucket_acc=0.54)}
    assert "接近擲硬幣" in notify.preopen(day)[0]


def test_midday_only_when_something_happens():
    quiet = {"date": "2026-12-02", "midday": {"status": "ok", "new": False, "rsi": 50.0, "index": 41970.0, "lower": 36147.0,
                                               "open": {"2317": _pos(gap=0.05)}, "recent": []}}
    assert notify.midday(quiet, None) is None
    sig = {"date": "2026-12-02", "midday": dict(quiet["midday"], new=True)}
    assert "買進訊號" in notify.midday(sig, None)[0]
    near = {"date": "2026-12-02", "midday": dict(quiet["midday"], open={"2317": _pos(gap=0.002)})}
    assert "接近出場" in notify.midday(near, None)[0]
    # 昨天已經提醒過同一項目：不重複寄
    assert notify.midday(near, {"rule": near["midday"]}) is None
    ex = {"date": "2026-12-02", "midday": dict(quiet["midday"], open={"2317": _pos(gap=0.05, macd_exit={"date": "2026-12-02"})})}
    assert "出場條件觸發" in notify.midday(ex, None)[0]


def test_mail_task_sends_once_per_day(tmp_path, monkeypatch, smtp):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("BT_FAKE_NOW", "2026-12-02T08:25")
    market.save_day(dict(DAY))
    market.mail_task("preopen")
    market.mail_task("preopen")                      # 備援排程或重跑：不能再寄
    assert len(smtp.sent) == 1
    assert market.load_day("2026-12-02")["mailed"]["preopen"]
    market.mail_task("intraday")
    assert len(smtp.sent) == 2


def test_mailtest_requires_configuration(monkeypatch):
    for k in ("MAIL_USER", "MAIL_PASS", "MAIL_TO"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit):
        market.task_mailtest()
