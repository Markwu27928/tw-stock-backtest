"""支撐／壓力警戒：判斷、統計、不偷看未來、收盤任務與頁面。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import alert as A, market, mkt_sources as S, today_page
from tests.test_market import mkt_env  # noqa: F401


def _series(vals, start="2016-01-01"):
    return pd.Series(vals, index=pd.bdate_range(start, periods=len(vals)).strftime("%Y-%m-%d"), dtype=float)


def test_break_support_and_levels():
    c = _series(list(np.linspace(100, 120, 200)) + [99.0])
    v = A.view(c, c.index[-1])
    s = v["levels"]["s60"]
    assert s["broke"] and v["danger"] and not v["breakout"]
    assert s["prior"] == pytest.approx(c.iloc[-61:-1].min())
    assert s["next"] == 99.0 and s["since"] == 0 and v["zone"]
    r = v["levels"]["r20"]
    assert not r["broke"] and r["next"] == pytest.approx(120.0) and r["dist"] > 0


def test_breakout():
    c = _series(list(np.linspace(100, 90, 200)) + [101.0])
    v = A.view(c, c.index[-1])
    assert v["breakout"] and v["levels"]["r20"]["broke"] and v["levels"]["r60"]["broke"] and not v["danger"]


def test_stats_count_first_day_only_and_no_lookahead():
    rng = np.random.default_rng(0)
    c = _series(10000 * np.cumprod(1 + rng.normal(0.0003, 0.012, 2500)))
    st = A.stats(c)
    b = A._broke(c, 60, -1)
    first = b & ~b.shift(1, fill_value=False)
    assert 0 < st["s60"]["n"] <= int(first[c.index >= A.START].sum())
    assert 0 <= st["s60"]["crash"] <= 1 and st["base"]["n"] > 2000
    # view(date) 只能用 date 以前的資料：改掉之後的價格不影響
    d = c.index[2000]
    c2 = c.copy()
    c2.iloc[2001:] = c2.iloc[2001:] * 3
    assert A.view(c, d) == A.view(c2, d)


def test_short_history_returns_none():
    assert A.view(_series([100.0] * 50), _series([100.0] * 50).index[-1]) is None


def test_close_task_writes_alert_and_page(mkt_env, monkeypatch):  # noqa: F811
    today = (pd.Timestamp(mkt_env["date"].iloc[-1]) + pd.offsets.BDay(1)).date()
    low = float(mkt_env["close"].iloc[-60:].min()) * 0.9                  # 收盤跌破 60 日低點
    q = {"t00": {"name": "加權", "price": low, "prev": float(mkt_env["close"].iloc[-1]), "open": low,
                 "high": low, "low": low, "date": today.strftime("%Y%m%d"), "time": "13:30:00"}}
    monkeypatch.setattr(S, "fetch_mis", lambda codes: q)
    monkeypatch.setattr(market.sources, "get_json", lambda *a, **k: {"stat": "no"})
    monkeypatch.setenv("BT_FAKE_NOW", today.isoformat() + "T13:45")
    market.task_close(wait_min=0)
    a = market.load_day(today.isoformat())["alert"]
    assert a["date"] == today.isoformat() and a["danger"] and a["levels"]["s60"]["broke"]
    html = today_page.render()
    assert "支撐／壓力警戒" in html and "進入高波動區" in html and "NaN" not in html and "None" not in html


def test_bandwidth_view_and_chart():
    rng = np.random.default_rng(2)
    vol = np.where((np.arange(2500) // 200) % 2 == 0, 0.006, 0.02)
    c = _series(10000 * np.cumprod(1 + rng.normal(0.0003, vol)))
    b = A.bw_view(c)
    assert 0 <= b["pct"] <= 1 and b["q10"] < b["median"] < b["q90"]
    st = b["stats"]
    assert len(st) == 5 and st[b["bucket"]]["lo"] <= b["pct"] <= st[b["bucket"]]["hi"]
    assert st[0]["exp"] > st[-1]["exp"]                    # 帶寬窄→之後變寬；帶寬寬→之後變窄
    bw, _ = A.bandwidth(c)
    up = c.rolling(20).mean() + 2 * c.rolling(20).std()
    dn = c.rolling(20).mean() - 2 * c.rolling(20).std()
    assert bw.iloc[-1] == pytest.approx((up.iloc[-1] - dn.iloc[-1]) / c.rolling(20).mean().iloc[-1])
    svg = A.chart_svg(c, c.index[-1])
    assert svg.count("<svg") == 1 and "nan" not in svg.lower()
    assert A.view(c, c.index[-1])["bw"]["value"] == pytest.approx(b["value"])
