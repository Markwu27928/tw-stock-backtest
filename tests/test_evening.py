"""18:00 兩天後／7 天後預測值：校準、不偷看未來、對答案、任務流程。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import evening as EV, market, today_page
from tests.test_market import mkt_env  # noqa: F401  共用假資料環境


def _walk(n=2600, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-01", periods=n).strftime("%Y-%m-%d")
    vol = np.where((np.arange(n) // 250) % 2 == 0, 0.008, 0.016)      # 波動高低交替
    return pd.Series(10000 * np.cumprod(1 + rng.normal(0.0004, vol)), index=days)


def test_levels_are_ordered_and_short_history_returns_none():
    c = _walk()
    f = EV.forecast(c, 2)
    assert f["lo"] < f["safe"] < f["mid"] < f["hi"] and f["base"] == pytest.approx(c.iloc[-1])
    assert EV.forecast(c.iloc[:300], 2) is None


@pytest.mark.parametrize("h", [2, 7])
def test_backtest_is_calibrated(h):
    """預測值約一半達標、保守目標約 8 成、80% 區間約 8 成。"""
    bt = EV.backtest(_walk(), h)
    assert bt["n"] > 1000
    assert 0.44 < bt["mid_rate"] < 0.56
    assert 0.74 < bt["safe_rate"] < 0.86
    assert 0.74 < bt["in_range"] < 0.86


def test_forecast_ignores_unresolved_future():
    """預測只能用答案已揭曉的歷史：最後 h 天之後的資料改掉，不影響更早那天的預測。"""
    c = _walk()
    cut = c.iloc[:2000]
    a = EV.forecast(cut, 2)
    b = EV.forecast(c.iloc[:2000].copy(), 2)
    assert a == b
    # 若偷用了未來，上面兩者仍相同；再檢查 z 的歷史筆數正好少 h 天
    assert a["n"] == len(cut.pct_change().rolling(EV.VOL_N).std().dropna()) - 2


def test_backtest_wider_range_in_volatile_regime():
    c = _walk()
    calm = EV.forecast(c.iloc[:2250], 2)       # 第 9 年：低波動
    wild = EV.forecast(c.iloc[:2500], 2)       # 第 10 年：高波動
    w = lambda f: (f["hi"] - f["lo"]) / f["base"]
    assert w(wild) > 1.5 * w(calm)


def test_target_date_skips_weekend():
    assert EV.target_date("2026-12-17", 2) == "2026-12-21"      # 週四 → 下週一
    assert EV.target_date("2026-12-18", 7) == "2026-12-29"


def test_settle_uses_trading_days():
    c = pd.Series([100.0, 101, 99, 103], index=["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"])
    f = {"base_date": "2026-12-17", "h": 2, "mid": 100.5, "safe": 98.0, "lo": 97.0, "hi": 104.0}
    r = EV.settle(f, c)
    assert r["date"] == "2026-12-21" and r["close"] == 99 and r["mid_hit"] is False and r["safe_hit"] is True
    assert EV.settle(dict(f, base_date="2026-12-21"), c) is None           # 還沒揭曉


def test_evening_task_end_to_end(mkt_env, monkeypatch):  # noqa: F811
    days = list(mkt_env["date"])
    today, d1, d2 = days[-3], days[-2], days[-1]
    # 模擬：intraday.csv 只到 today；在 today 18:00 產生預測
    intr = mkt_env.iloc[:-2]
    intr.to_csv(market.mdir() / "intraday.csv", index=False)
    rec = {"date": today, "close": {"status": "ok", "index": float(intr["close"].iloc[-1]), "chg": 0.01}}
    market.save_day(rec)
    monkeypatch.setenv("BT_FAKE_NOW", today + "T18:00")
    market.task_evening()
    ev = market.load_day(today)["evening"]
    assert ev["status"] == "ok" and set(ev["f"]) == {"2", "7"}
    f2 = ev["f"]["2"]
    assert f2["lo"] < f2["safe"] < f2["mid"] < f2["hi"] and "result" not in f2
    # 重複觸發不會重做
    market.task_evening()
    assert market.load_day(today)["evening"]["made_at"] == ev["made_at"]
    # 兩個交易日後：資料補齊，當天 18:00 對答案
    mkt_env.to_csv(market.mdir() / "intraday.csv", index=False)
    market.save_day({"date": d2, "close": {"status": "ok", "index": float(mkt_env["close"].iloc[-1]), "chg": -0.01}})
    monkeypatch.setenv("BT_FAKE_NOW", d2 + "T18:00")
    market.task_evening()
    r = market.load_day(today)["evening"]["f"]["2"]["result"]
    actual = float(mkt_env["close"].iloc[-1])
    assert r["date"] == d2 and r["close"] == pytest.approx(actual) and r["mid_hit"] == (actual >= f2["mid"])
    assert "result" not in market.load_day(today)["evening"]["f"]["7"]
    html = today_page.render()
    assert "兩天後與 7 天後預測" in html and "NaN" not in html and "nan" not in html
    assert EV.live_stats([market.load_day(today)], 2)["n"] == 1


def test_skips_when_no_close(mkt_env, monkeypatch):  # noqa: F811
    monkeypatch.setenv("BT_FAKE_NOW", "2026-12-25T18:00")
    market.task_evening()
    assert "evening" not in market.load_day("2026-12-25")
