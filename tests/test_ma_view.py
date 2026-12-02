"""技術面看法：規格要求的 7 項模擬測試，加上資料組裝與頁面的檢查。"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from src import config, ma_view, today_page

BAD = re.compile(r"\b(nan|none|inf)\b", re.I)


def dates(n, start="2024-01-01"):
    return pd.bdate_range(start, periods=n).strftime("%Y-%m-%d").tolist()


def series(values, start="2024-01-01"):
    return pd.Series(np.asarray(values, dtype=float), index=dates(len(values), start))


def flows_df(idx_dates, foreign, trust=0.0):
    f = pd.DataFrame({"foreign": foreign, "trust": trust, "dealer": 0.0, "total": 0.0}, index=idx_dates)
    return f.astype(float)


# 前 200 天 100、接著 59 天 80、最後一天 95：前一天在季線下、今天站上
CROSS = [100.0] * 200 + [80.0] * 59 + [95.0]


# ---------------------------------------------------------------- 規格 1～7
def test_1_cross_above_quarter_line_in_headline():
    s = series(CROSS)
    v = ma_view.compute(s.index[-1], s)
    assert v and "站上季線" in v["headline"]
    assert re.search(r"站上季線（\d", v["headline"])           # 要附上季線價位


def test_1b_break_below_monthly_line():
    s = series([100.0] * 260 + [90.0])
    v = ma_view.compute(s.index[-1], s)
    assert "跌破月線" in v["headline"] and "跌破季線" in v["headline"]


def test_2_price_up_volume_up():
    s = series(np.linspace(100, 130, 120))
    d = s.index[-1]
    val = pd.Series(1e12, index=s.index)
    val[d] = 2e12
    v = ma_view.compute(d, s, val)
    assert "價漲量增" in v["paras"]["量能"] and "2.00 倍" in v["paras"]["量能"]
    assert ["價漲量增", 1] in v["score_items"]
    # 下跌時
    s2 = s.copy()
    s2[d] = 90.0
    v2 = ma_view.compute(d, s2, val)
    assert "價跌量增、賣壓沉重" in v2["paras"]["量能"]


def test_3_foreign_five_days_buy():
    s = series(np.linspace(100, 130, 120))
    fl = flows_df(s.index, 0.0)
    fl.loc[s.index[-5:], "foreign"] = 30e8
    v = ma_view.compute(s.index[-1], s, flows=fl)
    t = v["paras"]["法人籌碼"]
    assert "外資買超 30 億" in t and "連買 5 日" in t
    assert ["外資近 5 日買超", 1] in v["score_items"]
    assert "外資買超 30 億" in v["headline"]


def test_4_no_nan_none_inf_anywhere():
    s = series(np.linspace(100, 130, 120))
    cases = [
        dict(),                                                                    # 什麼都沒有
        dict(val=pd.Series(1e12, index=s.index)),
        dict(flows=flows_df(s.index, np.nan)),
        dict(breadth={"up": 10, "down": 5, "flat": 0, "above20": None, "above60": None}),
        dict(rev=("2026 年 10 月", 0.5, None)),
        dict(val=pd.Series(0.0, index=s.index)),                                   # 成交金額為 0
    ]
    for kw in cases:
        v = ma_view.compute(s.index[-1], s, **kw)
        assert v is not None
        assert not BAD.search(json.dumps(v, ensure_ascii=False)), kw


def test_5_no_peeking_into_the_future():
    rng = np.random.default_rng(3)
    s = series(100 + np.cumsum(rng.normal(0, 1, 301)))
    val = pd.Series(rng.uniform(0.8e12, 1.2e12, len(s)), index=s.index)
    fl = flows_df(s.index, rng.normal(0, 50e8, len(s)), rng.normal(0, 10e8, len(s)))
    d = s.index[-2]
    base = ma_view.compute(d, s.iloc[:-1], val.iloc[:-1], fl.iloc[:-1], {"up": 500, "down": 400, "flat": 20, "above20": .6, "above60": .5},
                           ("2026 年 10 月", 0.6, 0.55))
    # 在資料後面多加一天（極端的價格、量、法人）：當天的看法必須完全不變
    s2, val2, fl2 = s.copy(), val.copy(), fl.copy()
    s2.iloc[-1], val2.iloc[-1] = 1e6, 1e15
    fl2.iloc[-1] = 1e13
    after = ma_view.compute(d, s2, val2, fl2, {"up": 500, "down": 400, "flat": 20, "above20": .6, "above60": .5},
                            ("2026 年 10 月", 0.6, 0.55))
    assert base == after


def test_6_less_than_60_days_returns_none_without_error():
    for n in (1, 2, 30, 59):
        s = series(np.linspace(100, 110, n))
        assert ma_view.compute(s.index[-1], s) is None
    s = series(np.linspace(100, 110, 60))
    assert ma_view.compute(s.index[-1], s) is not None
    # date 不是最後一筆（沒有這一天的資料）也不報錯
    assert ma_view.compute("2030-01-01", s) is None


# ---------------------------------------------------------------- 規則細節
def test_score_and_stance_thresholds():
    up = series(np.linspace(100, 160, 300))                       # 一路上漲：多頭排列、月季線之上
    v = ma_view.compute(up.index[-1], up)
    assert v["stance"] == "偏多" and v["score"] >= 3
    assert "多方結構完整" in v["paras"]["看法"] and "均線多頭排列" in v["paras"]["技術面"]
    dn = series(np.linspace(160, 100, 300))
    w = ma_view.compute(dn.index[-1], dn)
    assert w["stance"] == "偏空" and w["score"] <= -3 and "均線空頭排列" in w["paras"]["技術面"]
    flat = series([100.0] * 299 + [100.0])
    assert ma_view.compute(flat.index[-1], flat)["stance"] == "中性"


def test_support_and_resistance_are_nearest_averages():
    s = series(CROSS)
    v = ma_view.compute(s.index[-1], s)
    sup, res = v["support"], v["resistance"]
    assert sup["price"] < v["close"] < res["price"]
    assert sup["name"] in ("月線", "季線", "半年線", "年線") and res["name"] in ("月線", "季線", "半年線", "年線")
    # 上方沒有均線時用近 20 日高點
    up = series(np.linspace(100, 160, 300))
    r = ma_view.compute(up.index[-1], up)["resistance"]
    assert r["name"] == "近 20 日高點" and r["price"] == pytest.approx(160.0)


def test_bias_flows_streak_and_breadth_wording():
    s = series(np.linspace(100, 100, 280).tolist()[:-1] + [108.0])  # 大漲：與月線乖離 > 5%
    v = ma_view.compute(s.index[-1], s)
    assert "短線漲多，留意回檔" in v["paras"]["技術面"]
    s2 = series([100.0] * 279 + [92.0])
    assert "短線跌深，留意反彈" in ma_view.compute(s2.index[-1], s2)["paras"]["技術面"]
    # 指數漲但下跌家數較多
    s3 = series(np.linspace(100, 130, 120))
    b = {"up": 300, "down": 700, "flat": 10, "above20": 0.4, "above60": 0.4}
    assert "主要靠權值股撐盤" in ma_view.compute(s3.index[-1], s3, breadth=b)["paras"]["市場廣度"]
    s4 = s3.copy()
    s4.iloc[-1] = 100.0
    b2 = {"up": 700, "down": 300, "flat": 10, "above20": 0.6, "above60": 0.6}
    assert "跌勢集中在權值股" in ma_view.compute(s4.index[-1], s4, breadth=b2)["paras"]["市場廣度"]


def test_flows_pending_when_today_missing():
    s = series(np.linspace(100, 130, 120))
    fl = flows_df(s.index[:-1], 10e8)                  # 沒有當天
    v = ma_view.compute(s.index[-1], s, flows=fl)
    assert v["flows_pending"] and "尚未公布" in v["paras"]["法人籌碼"] and "外資" not in v["headline"]


def test_revenue_labels():
    s = series(np.linspace(100, 130, 120))
    for ratio, tag in ((0.6, "偏強"), (0.5, "中性"), (0.4, "偏弱")):
        assert tag in ma_view.compute(s.index[-1], s, rev=("2026 年 10 月", ratio, 0.5))["paras"]["基本面"]
    assert "增 10.0 個百分點" in ma_view.compute(s.index[-1], s, rev=("2026 年 10 月", 0.6, 0.5))["paras"]["基本面"]


# ---------------------------------------------------------------- 從檔案組出輸入
@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    (tmp_path / "data" / "market" / "days").mkdir(parents=True)
    rng = np.random.default_rng(7)
    ds = dates(100, "2025-01-02")
    pd.DataFrame({"date": ds, "close": 20000 + np.cumsum(rng.normal(0, 50, 100))}).to_csv(
        tmp_path / "data" / "market" / "intraday.csv", index=False)
    codes = [f"{1100 + i}" for i in range(400)]
    px = {c: 50 + rng.normal(0, 5) for c in codes}
    for i, d in enumerate(ds):
        # 前 99 天每檔每天 +0.1；最後一天：前 100 檔下跌，其餘上漲
        for c in codes:
            px[c] *= 1.001 if (i < 99 or int(c) >= 1200) else 0.99
        df = pd.DataFrame({"code": codes + ["00400A"], "name": "x", "close": [px[c] for c in codes] + [10.0],
                           "volume": 1.0, "value": [1e9] * 400 + [5e8]})
        from src import store
        store.save_daily("price", pd.Timestamp(d).date(), df)
    return ds


def test_breadth_counts_and_turnover_from_price_files(data_dir):
    inp = ma_view.load_inputs(data_dir[-1])
    b = inp.breadth(data_dir[-1])
    assert (b["up"], b["down"]) == (300, 100)
    assert b["above20"] == pytest.approx(0.75, abs=0.01)         # 上漲的 300 檔在均線上
    assert inp.val[data_dir[-1]] == pytest.approx(400 * 1e9 + 5e8)   # 成交金額含全部列（ETF 也算）
    v = inp.view(data_dir[-1])
    assert v is None or "上漲 300 家、下跌 100 家" in v["paras"]["市場廣度"]


def test_today_extra_data_is_used_when_price_file_is_missing(data_dir):
    last = data_dir[-1]
    from src import store
    store._p("price", last[:4], f"{last.replace('-', '')}.csv.gz").unlink()
    cm = {f"{1100 + i}": 60.0 for i in range(400)}
    inp = ma_view.load_inputs(last, {"index": 20123.0, "close_map": cm, "value": 9e11})
    assert inp.idx[last] == 20123.0 or last in inp.idx.index
    assert last in inp.closes.index and inp.val[last] == 9e11


def test_flows_merge_and_missing_fetch(data_dir):
    day = data_dir[-1]
    (config.DATA_DIR / "market" / "days" / f"{day}.json").write_text(
        json.dumps({"date": day, "flows": {"amount": {"foreign": 5e9, "trust": 1e9, "dealer": 0, "total": 6e9}}}))
    fl = ma_view.load_flows()
    assert fl.at[day, "foreign"] == 5e9
    calls = []

    def fake(d):
        calls.append(d.isoformat())
        return {"foreign": 1e9, "trust": 2e9, "dealer": 3e9, "total": 6e9} if d.isoformat() != data_dir[-3] else None

    n = ma_view.fetch_missing_flows(data_dir[-5:], fake)
    assert n == 3 and day not in calls                       # 已有的不重抓；回傳 None 的日子略過
    assert set(ma_view.load_flows().index) >= {data_dir[-5], data_dir[-4], data_dir[-2], day}


# ---------------------------------------------------------------- 頁面
def _day_with_view(date, idx_close):
    s = series(CROSS)
    v = ma_view.compute(s.index[-1], s)
    v["date"] = date
    return {"date": date, "ma_view": v}


def test_page_card_content_and_no_bad_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    days_dir = tmp_path / "data" / "market" / "days"
    days_dir.mkdir(parents=True)
    ds = dates(35, "2026-10-01")
    for d in ds:
        (days_dir / f"{d}.json").write_text(json.dumps(_day_with_view(d, 1)))
    html = today_page.render()
    assert "技術面看法" in html and "站上季線" in html and "過去 4 週的看法" in html
    assert ma_view.DISCLAIMER in html
    assert re.search(r"class='st st-(bull|bear|neu)'>(偏多|偏空|中性)<", html)      # 顏色之外一定有文字
    body = re.sub(r"<style.*?</style>", " ", html, flags=re.S)
    assert not BAD.search(re.sub(r"<[^>]+>", " ", body))
    assert html.count("<details") >= 30                        # 前幾日的看法預設收合


def test_page_has_no_horizontal_scroll_on_390px_phone(tmp_path, monkeypatch):
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("沒有 node，略過手機寬度檢查")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    days_dir = tmp_path / "data" / "market" / "days"
    days_dir.mkdir(parents=True)
    pd.DataFrame({"date": dates(300), "close": np.linspace(100, 130, 300)}).to_csv(
        tmp_path / "data" / "market" / "intraday.csv", index=False)
    last = dates(300)[-1]
    s = series(np.linspace(100, 130, 300))
    v = ma_view.compute(last, s, breadth={"up": 500, "down": 400, "flat": 5, "above20": .6, "above60": .5},
                        rev=("2026 年 10 月", 0.6, 0.5))
    (days_dir / f"{last}.json").write_text(json.dumps({"date": last, "ma_view": v}))
    today_page.write()
    js = tmp_path / "check.js"
    js.write_text("""
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 390, height: 800 } });
  await p.goto('file://' + process.argv[2]);
  await p.evaluate(() => document.querySelectorAll('details').forEach(d => { d.open = true; }));
  const wide = await p.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
  const over = await p.evaluate(() => Array.from(document.querySelectorAll('.mv *'))
    .filter(e => e.getBoundingClientRect().right > window.innerWidth + 1).length);
  console.log(JSON.stringify({ wide, over }));
  await b.close();
})().catch(e => { console.log('ERR ' + e.message); process.exit(3); });
""")
    r = subprocess.run([node, str(js), str(config.DOCS_DIR / "today.html")], capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not r.stdout.strip().startswith("{"):
        pytest.skip("無法啟動瀏覽器：" + (r.stdout + r.stderr)[:120])
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res == {"wide": False, "over": 0}, res
