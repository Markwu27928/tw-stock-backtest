"""超跌反彈規則 v2：分批進場、MACD 為主出場、大盤半、還原權息、60 天提醒、12:40 與收盤分開紀錄。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, market, mkt_sources as S, notify, rule_rebound as RR, store, today_page


def _path(n=260, seed=1):
    """平穩 → 急跌（觸發）→ 反彈站上均線 → 再回落；再一次急跌。"""
    rng = np.random.default_rng(seed)
    seg = [np.full(80, 0.0005), np.full(12, -0.03), np.full(25, 0.012), np.full(20, -0.006),
           np.full(40, 0.001), np.full(12, -0.03), np.full(n - 189, 0.004)]
    r = np.concatenate(seg) + rng.normal(0, 0.002, n)
    return pd.Series(10000 * np.cumprod(1 + r), index=pd.bdate_range("2024-01-01", periods=n))


def _crashes(k=5, seed=3):
    """平穩與急跌輪流出現 k 次：每次急跌都會產生一個新的買進訊號。"""
    rng = np.random.default_rng(seed)
    seg = [np.full(60, 0.0005)]
    for _ in range(k):
        seg += [np.full(8, -0.03), np.full(30, 0.004)]
    r = np.concatenate(seg) + rng.normal(0, 0.002, sum(len(x) for x in seg))
    return pd.Series(10000 * np.cumprod(1 + r), index=pd.bdate_range("2023-01-02", periods=len(r)))


def _one_signal(extra=200):
    """只有一次訊號，之後平穩緩漲很久（不會再有訊號）。"""
    s = _crashes(1)
    ext = pd.Series(s.iloc[-1] * 1.0003 ** np.arange(1, extra + 1), index=pd.bdate_range(s.index[-1], periods=extra + 1)[1:])
    return pd.concat([s, ext])


def _sinking(index: pd.Series, assets=("0050", "2317")) -> pd.DataFrame:
    """一直緩跌、永遠賺不到 3% 的標的：買了就不會出場。"""
    v = 100 * 0.999 ** np.arange(len(index))
    return pd.DataFrame({a: v for a in assets}, index=index.index)


def _record(res: dict) -> dict:
    return market._rule_record(res, "13:50", final=True)


# ---------------------------------------------------------------- 訊號
def test_entry_signal_needs_both_conditions_and_fires_once():
    s = _path()
    sig = RR.entry_signal(s)
    assert sig["new"].sum() >= 1
    for d in sig.index[sig["new"]]:
        assert sig.at[d, "rsi"] < 30 and sig.at[d, "index"] <= sig.at[d, "lower"]
    assert not (sig["new"] & sig["new"].shift(1, fill_value=False)).any()


# ---------------------------------------------------------------- 1. 持有中出現新訊號 → 新增一批
def test_new_signal_while_holding_adds_a_lot():
    s = _crashes(2)
    sig_days = list(s.index[RR.entry_signal(s)["new"]])
    assert len(sig_days) == 2
    res = RR.replay(s, _sinking(s))
    for a in ("0050", "2317"):
        lots = res["open"][a]
        assert [t["entry_date"] for t in lots] == [str(d)[:10] for d in sig_days]
        assert [t["lot"] for t in lots] == [1, 2]
    assert res["skipped"] == []


# ---------------------------------------------------------------- 2. 已滿 3 批 → 第 4 次略過
def test_fourth_signal_skipped_when_three_lots_open():
    s = _crashes(5)
    sig_days = list(s.index[RR.entry_signal(s)["new"]])
    assert len(sig_days) >= 4
    cut = s.loc[:sig_days[3]]                          # 最後一天就是第 4 次訊號
    res = RR.replay(cut, _sinking(cut))
    assert all(len(res["open"][a]) == RR.MAX_LOTS for a in ("0050", "2317"))
    assert res["new"] and sorted(res["skipped_today"]) == ["0050", "2317"]
    html = today_page._rule_html({"date": res["date"], "rule": _record(res)})
    assert "已滿 3 批，略過" in html and html.count("已滿 3 批，略過") == 2


# ---------------------------------------------------------------- 3. MACD 縮小但報酬 < 3% → 不賣
def test_macd_shrink_without_3pct_does_not_sell():
    ap = np.array([100, 101, 102, 101.5, 101.2, 101.0, 100.8])
    h = np.array([0.5, 1.0, 2.0, 1.5, 1.0, 0.5, 0.2])         # 第 3 天起連續縮小
    iv = np.full(7, 100.0)
    ima = np.full(7, 99.0)
    ex_m, ex_k, hit = RR._lot(ap, h, iv, ima, 0)
    assert ex_m is None and ex_k is None and hit is None
    # 對照：同樣的柱狀體，報酬達 3% 的那天才賣
    ap2 = ap.copy()
    ap2[4] = 103.0
    ex_m, _, hit = RR._lot(ap2, h, iv, ima, 0)
    assert hit == 4 and ex_m == 4


def test_macd_count_starts_from_entry():
    """連續 2 天縮小要從進場後起算：進場前已經在縮小的天數不算。"""
    ap = np.array([100, 104, 104, 104])
    h = np.array([3.0, 2.0, 1.0, 0.5])
    ex_m, _, _ = RR._lot(ap, h, np.full(4, 1.0), np.full(4, 2.0), 0)
    assert ex_m == 2                                          # j-2 = 0 = 進場日，最早第 2 天


# ---------------------------------------------------------------- 4. 大盤半
def test_market_half_sells_same_day_when_index_below_ma20():
    ap = np.array([100, 101, 103.5, 104, 105])
    h = np.zeros(5)
    iv = np.array([100, 100, 98, 99, 101.0])
    ima = np.full(5, 99.0)
    _, ex_k, hit = RR._lot(ap, h, iv, ima, 0)
    assert hit == 2 and ex_k == 2                             # 達 3% 當天大盤在 20 日線下


def test_market_half_holds_until_index_breaks_ma20():
    ap = np.array([100, 101, 103.5, 104, 105, 104, 103])
    h = np.zeros(7)
    iv = np.array([100, 100, 101, 100.5, 99.0, 98.9, 97])     # 第 4 天收盤剛好等於 20 日線：還不算跌破
    ima = np.array([99, 99, 99, 99, 99.0, 99.0, 99])
    _, ex_k, hit = RR._lot(ap, h, iv, ima, 0)
    assert hit == 2 and ex_k == 5
    # 達 3% 之前大盤跌破 20 日線不算
    iv2 = np.array([100, 90, 101, 101, 101, 101, 101.0])
    _, ex_k, _ = RR._lot(ap, h, iv2, ima, 0)
    assert ex_k is None


# ---------------------------------------------------------------- 5. 沒有時間上限
def test_no_forced_exit_after_120_days():
    s = _one_signal()
    first = s.index[RR.entry_signal(s)["new"]][0]
    assert RR.entry_signal(s)["new"].sum() == 1
    res = RR.replay(s, _sinking(s))
    lot = res["open"]["0050"][0]
    assert lot["entry_date"] == str(first)[:10] and lot["days"] > 120
    assert lot["macd_exit"] is None and lot["mkt_exit"] is None and "ret" not in lot


# ---------------------------------------------------------------- 6. 個股第 61 個交易日提醒；0050 不提醒
def test_long_hold_reminder_only_for_stocks():
    s = _one_signal()
    i = int(np.flatnonzero(RR.entry_signal(s)["new"].values)[0])
    for d, expect in ((60, False), (61, True)):
        cut = s.iloc[:i + d + 1]
        res = RR.replay(cut, _sinking(cut))
        stock, etf = res["open"]["2317"][0], res["open"]["0050"][0]
        assert stock["days"] == d and etf["days"] == d
        assert stock["long"] is expect and etf["long"] is False
        rec = _record(res)
        html = today_page._rule_html({"date": res["date"], "rule": rec})
        assert ("已持有 61 個交易日（超過 60 天）" in html) is expect
        day = {"date": res["date"], "close": {"status": "ok", "index": 1.0, "chg": 0.0}, "rule": rec}
        body = notify.close(day)[1]
        assert ("鴻海" in body and "超過 60 天" in body) is expect
        assert "元大台灣50" not in body or "超過 60 天" not in body.split("元大台灣50")[1].split("\n")[0]
    # 隔天（第 62 天）頁面仍標示，但 Email 不再重複提醒
    cut = s.iloc[:i + 63]
    res = RR.replay(cut, _sinking(cut))
    assert notify.long_today(_record(res)) == []
    assert "超過 60 天" in today_page._rule_html({"date": res["date"], "rule": _record(res)})


# ---------------------------------------------------------------- 7. 除息與分割不能產生假的大跌
def test_dividend_and_split_do_not_create_fake_drops():
    idx = pd.to_datetime(["2025-06-09", "2025-06-18", "2025-06-19", "2025-07-18", "2025-07-21", "2025-07-22"])
    px = pd.DataFrame({"0050": [188.65, 47.57, 47.80, 51.45, 51.09, 51.20],
                       "2330": [1000, 1005, 1010, 1010, 1000, 1001.0]}, index=idx)
    div = pd.DataFrame({"date": pd.to_datetime(["2025-07-21", "2025-07-21"]), "code": ["0050", "2330"],
                        "before": [51.45, 1010.0], "ref": [51.09, 995.0]})
    adj = RR.adjusted(px, div)
    r = adj.pct_change()
    assert abs(r.at[pd.Timestamp("2025-06-18"), "0050"]) < 1e-12           # 一拆四：當天報酬 0
    assert abs(r.at[pd.Timestamp("2025-07-21"), "0050"]) < 1e-12           # 除息：還原後不跌
    assert r.at[pd.Timestamp("2025-07-21"), "2330"] == pytest.approx(1000 / 995 - 1)
    assert (r.dropna() > -0.02).all().all()
    # 最近的價格和原始價一致，頁面顯示不受影響
    assert adj.iloc[-1].tolist() == pytest.approx(px.iloc[-1].tolist())


def test_split_inside_replay_keeps_return_small():
    s = _crashes(1)
    i = int(np.flatnonzero(RR.entry_signal(s)["new"].values)[0])
    v = np.full(len(s), 188.0)
    v[i + 3:] = 47.0                                                         # 持有中一拆四
    res = RR.replay(s, pd.DataFrame({"0050": v}, index=s.index))
    lot = res["open"]["0050"][0]
    assert lot["entry_price"] == 188.0 and lot["now_price"] == 47.0
    assert abs(lot["now_ret"]) < 1e-9 and lot["mkt_exit"] is None


# ---------------------------------------------------------------- 8. 12:40 暫定與收盤正式分開紀錄
def _setup_history(tmp_path, monkeypatch, s: pd.Series):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    hist = s.iloc[:-1]
    intr = pd.DataFrame({"date": hist.index.strftime("%Y-%m-%d"), "prev": hist.shift(1).bfill().values,
                         "open": hist.values, "at": hist.values, "hi_at": hist.values, "lo_at": hist.values,
                         "close": hist.values})
    intr.to_csv(market.mdir() / "intraday.csv", index=False)
    for d, v in hist.items():
        store.save_daily("price", d.date(), pd.DataFrame({"code": RR.ASSETS, "name": "x", "close": v / 200,
                                                          "volume": 1.0, "value": 1.0}))


def test_midday_task_end_to_end(tmp_path, monkeypatch):
    s = _path(260).iloc[:100]                          # 急跌後不久：12:40 時部位持有中
    _setup_history(tmp_path, monkeypatch, s)
    today = s.index[-1]
    ymd = today.strftime("%Y%m%d")
    q = {"t00": {"price": float(s.iloc[-1]), "date": ymd, "time": "12:40:00"},
         **{a: {"price": float(s.iloc[-1]) / 200, "date": ymd} for a in RR.ASSETS}}
    monkeypatch.setattr(S, "fetch_mis", lambda codes: {c: q[c] for c in codes if c in q})
    monkeypatch.setenv("BT_FAKE_NOW", today.strftime("%Y-%m-%d") + "T12:40")
    market.task_midday()
    m = market.load_day(today.strftime("%Y-%m-%d"))["midday"]
    assert m["status"] == "ok" and m["final"] is False and m["version"] == 2 and 0 < m["rsi"] < 100
    assert set(m["open"]) <= set(RR.ASSETS) and all(isinstance(v, list) for v in m["open"].values())
    html = today_page.render()
    assert "超跌反彈規則" in html and "NaN" not in html and "MACD 半" in html


def test_midday_and_close_recorded_separately(tmp_path, monkeypatch):
    s = _path(260)
    sig = RR.entry_signal(s)
    d0 = s.index[sig["new"]][0]
    s = s.loc[:d0]                                     # 今天就是訊號日
    _setup_history(tmp_path, monkeypatch, s)
    today = s.index[-1]
    ymd = today.strftime("%Y%m%d")
    low, high = float(s.iloc[-1]), float(s.iloc[-2]) * 1.02          # 12:40 跌破下軌；收盤拉回
    q = {"t00": {"price": low, "date": ymd, "time": "12:40:00"},
         **{a: {"price": low / 200, "date": ymd} for a in RR.ASSETS}}
    monkeypatch.setattr(S, "fetch_mis", lambda codes: {c: q[c] for c in codes if c in q})
    monkeypatch.setenv("BT_FAKE_NOW", today.strftime("%Y-%m-%d") + "T12:40")
    market.task_midday()
    rec = market.load_day(today.strftime("%Y-%m-%d"))
    monkeypatch.setenv("BT_FAKE_NOW", today.strftime("%Y-%m-%d") + "T13:50")
    market.rule_close(rec, high, {a: high / 200 for a in RR.ASSETS})
    m, r = rec["midday"], rec["rule"]
    assert m["final"] is False and r["final"] is True
    assert m["new"] is True and r["new"] is False                     # 盤中暫定有訊號，收盤沒有
    assert m["index"] == pytest.approx(low) and r["index"] == pytest.approx(high)
    assert m["open"] and not r["open"]
    html = today_page._rule_html(rec)                                 # 頁面以收盤正式結果為準
    assert "收盤確認" in html and "出現買進訊號" not in html


# ---------------------------------------------------------------- 統計與頁面
def test_stats_split_closed_and_open():
    trades = [{"asset": "0050", "ret": 0.05, "live": False}, {"asset": "2317", "ret": 0.06, "live": False},
              {"asset": "2317", "open": True, "live": False}, {"asset": "2330", "open": True, "live": True}]
    st = RR.stats(trades, 0.00385, 0.00585)
    assert st["回測"]["n"] == 2 and st["回測"]["open"] == 1 and st["回測"]["win"] == 1.0
    assert st["回測"]["avg"] == pytest.approx((0.05 - 0.00385 + 0.06 - 0.00585) / 2)
    assert st["上線後"]["n"] == 0 and st["上線後"]["open"] == 1


def test_lot_state_texts():
    base = {"asset": "2317", "entry_date": "2026-11-03", "entry_price": 245.5, "now_price": 260.0, "days": 20,
            "long": False, "macd_exit": None, "mkt_exit": None}
    t = dict(base, now_ret=0.01, macd={"hist": [1, 2, 1.5], "shrink": 1, "sold": False},
             mkt={"index": 41000.0, "ma": 40000.0, "reached": False, "sold": False})
    assert today_page._macd_state(t).startswith("未達 3%") and today_page._mkt_state(t) == "未達 3%"
    t = dict(t, now_ret=0.05, mkt=dict(t["mkt"], reached=True))
    assert "已達 3%，等 MACD 連 2 天縮小（目前柱狀體 +1.50、縮小 1 天）" in today_page._macd_state(t)
    assert "大盤在 20 日線上，續抱中，跌破 40,000 就賣" in today_page._mkt_state(t)
    t = dict(t, macd=dict(t["macd"], sold=True), macd_exit={"date": "2026-12-02", "ret": 0.061})
    assert today_page._macd_state(t) == "已賣（12-02，+6.1%）"
    # 舊版紀錄（v1 格式）不會讓頁面或通知出錯
    old = {"new": False, "cond": False, "rsi": 50.0, "index": 1.0, "lower": 0.5, "final": True,
           "open": {"0050": {"asset": "0050", "ma20": {}, "macd": {}}}, "recent": [{"asset": "0050", "ma20_exit": {}}]}
    assert "舊版" in today_page._rule_html({"rule": old})
    assert notify.watch_items(old) == [] and notify.exits_today(old, "2026-12-07") == []
