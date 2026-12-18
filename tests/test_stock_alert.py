"""個股支撐／壓力警戒：判斷、還原權息、合併統計、追蹤名單與頁面。"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import config, stock_alert as SA, today_page


def _dates(n, start="2016-01-01"):
    return pd.bdate_range(start, periods=n)


def test_stock_view_break_support_and_new_high():
    s = pd.Series(list(np.linspace(100, 120, 300)) + [90.0], index=_dates(301))
    v = SA.stock_view(s, 90.0, "測試")
    assert v["danger"] == ["s120", "s60"] and not v["breakout"]
    assert v["levels"]["s60"]["prior"] == pytest.approx(s.iloc[-61:-1].min())
    up = pd.Series(list(np.linspace(100, 90, 300)) + [130.0], index=_dates(301))
    w = SA.stock_view(up, 130.0)
    assert w["breakout"] == ["r240", "r60", "r20"] and not w["danger"]


def test_ex_dividend_is_not_a_breakdown():
    """除息當天原始價掉下來，但還原權息後不算跌破。"""
    idx = _dates(200)
    raw = pd.DataFrame({"2330": [100.0] * 199 + [95.0]}, index=idx)
    divs = pd.DataFrame({"date": [idx[-1]], "code": ["2330"], "before": [100.0], "ref": [95.0]})
    adj = SA.RR.adjusted(raw, divs)["2330"]
    assert not SA.stock_view(adj, 95.0)["danger"]
    assert SA.stock_view(raw["2330"], 95.0)["danger"]          # 沒還原就會誤判


def test_pooled_stats_and_universe(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    idx = _dates(1500)
    codes = [str(1101 + i) for i in range(40)]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0003, 0.025, (1500, 40)), axis=0), index=idx, columns=codes)
    value = pd.DataFrame(rng.uniform(1e8, 1e9, (1500, 40)), index=idx, columns=codes)
    st = SA.pooled_stats(close, value, None)
    assert st["base"]["n"] > 10000 and 0 < st["s60"]["n"] < st["base"]["n"]
    assert all(0 <= st[k]["crash"] <= 1 for k in ("s60", "r20"))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "live_log.json").write_text(json.dumps({"2026-12": {"picks": {"B": ["3653", "2330"]}}}), "utf-8")
    (tmp_path / "watchlist.json").write_text(json.dumps({"codes": ["2382", "3653"]}), "utf-8")
    u = {x["code"]: x["tags"] for x in SA.universe()}
    assert u["2330"] == ["反彈規則", "方案 B（12 月）"] and u["3653"] == ["方案 B（12 月）", "觀察名單"]
    assert u["2382"] == ["觀察名單"] and list(u)[:5] == SA.RR.ASSETS


def test_build_and_page(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    (tmp_path / "data" / "market" / "days").mkdir(parents=True)
    rng = np.random.default_rng(1)
    idx = _dates(400)
    codes = SA.RR.ASSETS + ["1101", "1102"]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (400, len(codes))), axis=0), index=idx, columns=codes)
    close.iloc[-1, 1] = close.iloc[-61:-1, 1].min() * 0.9           # 2330 今天跌破
    value = close * 1e6
    names = {c: f"名{c}" for c in codes}
    monkeypatch.setattr(SA, "load_market", lambda *a, **k: (close, value, pd.DataFrame(columns=["date", "code", "before", "ref"]), names))
    today = idx[-1].date()
    sa = SA.build(today)
    x = {s["code"]: s for s in sa["stocks"]}
    assert x["2330"]["danger"] and x["2330"]["status"] == "ok"
    assert (tmp_path / "data" / "market" / "stock_alert_stats.json").exists()
    rec = {"date": today.isoformat(), "stock_alert": sa}
    (tmp_path / "data" / "market" / "days" / f"{today.isoformat()}.json").write_text(json.dumps(rec), "utf-8")
    html = today_page.render()
    assert "個股支撐／壓力警戒" in html and "▼ 跌破" in html and "<svg" in html
    assert "NaN" not in html and "None" not in html
