"""收盤後「技術面看法」：用規則自動產生的大盤說明（不是漲跌預測）。

每個交易日一則，只用「當天收盤以前」的資料：
  均線事件／位置／排列／乖離、量價、三大法人、市場廣度、月營收，加總成分數 → 偏多／中性／偏空，
  並給出支撐與壓力。

設計重點
- compute() 是純函式：輸入都是已經整理好的資料，方便測試；任何比 date 晚的資料都會被忽略（不偷看未來）
- Inputs 負責從 repo 既有資料組出輸入，不新增任何資料來源
- 這個檔案不寫任何日期的紀錄；由 market.py 把結果放進當天的 data/market/days/YYYY-MM-DD.json 的 ma_view
"""
from __future__ import annotations

import html
import json
import math
import re
from datetime import date as _date

import numpy as np
import pandas as pd

from . import config, store, update_data

VERSION = 1
MIN_DAYS = 60                       # 指數資料少於 60 天不產生看法
MA_EVENTS = [("月線", 20), ("季線", 60), ("半年線", 120), ("年線", 240)]
STOCK = re.compile(r"^[1-9]\d{3}$")
BAD = re.compile(r"\b(nan|none|inf)\b", re.I)
DISCLAIMER = "由規則自動產生的盤勢描述，不是漲跌預測；研究顯示大盤短期方向預測約 5 成準確，請當作觀察重點。"
CONCLUSION = {
    "偏多": "多方結構完整，拉回不破支撐前以偏多看待",
    "偏空": "空方占優，反彈未站回壓力前宜保守",
    "中性": "多空訊號分歧，宜等方向明確",
}


def _n(x, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def _pct(x, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%"


def _yi(x) -> str:
    return f"{abs(x) / 1e8:,.0f}"


def _cmp(a: float, b: float) -> int:
    """a 相對 b 在上（1）、下（-1）或持平（0）；加上容差，避免浮點數誤差造成矛盾。"""
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0
    return 0 if abs(a - b) <= 1e-9 * max(abs(b), 1.0) else (1 if a > b else -1)


def _side(x: float, label_buy: str = "買超", label_sell: str = "賣超") -> str:
    return label_buy if x > 0 else label_sell


# ---------------------------------------------------------------- 規則（純函式）
def _run_length(flag: np.ndarray) -> int:
    """從最後一天往前，連續幾天和最後一天同一邊（NaN 視為中斷）。"""
    n = 0
    last = flag[-1]
    if np.isnan(last):
        return 0
    for v in flag[::-1]:
        if np.isnan(v) or v != last:
            break
        n += 1
    return n


def _streak(flows: pd.DataFrame | None, dates: list[str], col: str) -> tuple[int, int]:
    """外資／投信：連買（+1）或連賣（-1）幾天，依交易日曆往前數，缺資料就中斷。"""
    if flows is None or col not in flows or dates[-1] not in flows.index:
        return 0, 0
    sign = 0
    n = 0
    for d in dates[::-1]:
        if d not in flows.index or not np.isfinite(flows.at[d, col]) or flows.at[d, col] == 0:
            break
        s = 1 if flows.at[d, col] > 0 else -1
        if sign == 0:
            sign = s
        if s != sign:
            break
        n += 1
    return sign, n


def compute(date: str, idx: pd.Series, val: pd.Series | None = None, flows: pd.DataFrame | None = None,
            breadth: dict | None = None, rev: tuple | None = None) -> dict | None:
    """產生 date 這一天的看法。

    idx    ：加權指數收盤（索引為 'YYYY-MM-DD'）
    val    ：全市場成交金額（元）
    flows  ：三大法人買賣超（元），欄位 foreign／trust／dealer／total
    breadth：{'up','down','flat','above20','above60'}（後兩者為比例）
    rev    ：(年月標籤, 年增為正的比例, 前月比例或 None)
    資料不足 60 天，或 date 不是最後一筆時回傳 None。
    """
    s = idx[idx.index <= date].dropna().astype(float)
    if len(s) < MIN_DAYS or s.index[-1] != date:
        return None
    dates = list(s.index)
    c, prev = float(s.iloc[-1]), float(s.iloc[-2])
    pct = c / prev - 1
    mas = {name: s.rolling(w).mean() for name, w in MA_EVENTS if len(s) >= w}
    ma5 = s.rolling(5).mean()
    score_items: list[list] = []

    # 1. 均線事件
    events = []
    for name, ma in mas.items():
        m1, m0 = ma.iloc[-1], ma.iloc[-2]
        if not (np.isfinite(m1) and np.isfinite(m0)):
            continue
        before, now = _cmp(prev, m0), _cmp(c, m1)
        if before <= 0 and now > 0:
            events.append(f"站上{name}（{_n(m1)}）")
        elif before >= 0 and now < 0:
            events.append(f"跌破{name}（{_n(m1)}）")

    # 2. 位置
    named = {"週線": ma5, **mas}
    above = [n for n, ma in named.items() if _cmp(c, ma.iloc[-1]) > 0]
    below = [n for n, ma in named.items() if _cmp(c, ma.iloc[-1]) < 0]
    pos = []
    if above:
        pos.append("、".join(above) + "之上")
    if below:
        pos.append("、".join(below) + "之下")
    tech = ["收盤在" + "，".join(pos) if pos else "收盤與各均線持平"]
    if "季線" in mas:
        flag = np.array([np.nan if (not np.isfinite(m) or _cmp(x, m) == 0) else float(_cmp(x, m) > 0)
                         for x, m in zip(s.values, mas["季線"].values)])
        n = _run_length(flag)
        if n >= 3:
            tech.append(f"已連續 {n} 日站穩季線之上" if flag[-1] == 1 else f"已連續 {n} 日處於季線之下")

    # 3. 均線排列與方向
    order = [ma5.iloc[-1], mas["月線"].iloc[-1] if "月線" in mas else np.nan,
             mas["季線"].iloc[-1] if "季線" in mas else np.nan]
    names = ["週線", "月線", "季線"]
    if "年線" in mas:
        order.append(mas["年線"].iloc[-1])
        names.append("年線")
    if all(np.isfinite(order)):
        if all(_cmp(a, b) > 0 for a, b in zip(order, order[1:])):
            tech.append("均線多頭排列（" + "＞".join(names) + "）")
            bull_order = 1
        elif all(_cmp(a, b) < 0 for a, b in zip(order, order[1:])):
            tech.append("均線空頭排列（" + "＜".join(names) + "）")
            bull_order = -1
        else:
            tech.append("均線糾結")
            bull_order = 0
    else:
        bull_order = 0
    slope = {}
    for name in ("月線", "季線"):
        ma = mas.get(name)
        if ma is not None and len(ma.dropna()) >= 6:
            d = ma.iloc[-1] - ma.iloc[-6]
            slope[name] = 1 if d > 0 else -1 if d < 0 else 0
    if slope:
        tech.append("、".join(f"{n}{'上揚' if v > 0 else '下彎' if v < 0 else '走平'}" for n, v in slope.items())
                    + "（與 5 天前相比）")

    # 4. 乖離與高低點
    if "月線" in mas and np.isfinite(mas["月線"].iloc[-1]):
        bias = c / mas["月線"].iloc[-1] - 1
        t = f"與月線乖離 {_pct(bias, 1)}"
        if bias >= 0.05:
            t += "，短線漲多，留意回檔"
        elif bias <= -0.05:
            t += "，短線跌深，留意反彈"
        tech.append(t)
    hi20, lo20 = s.iloc[-20:].max(), s.iloc[-20:].min()
    if hi20 > lo20:
        if len(s) >= 240 and c >= s.iloc[-240:].max():
            tech.append("創近一年新高")
        elif c >= hi20:
            tech.append("收在近 20 日高點")
        if c <= lo20:
            tech.append("收在近 20 日低點")

    # 5. 量價
    vol_text, vol_pts = "成交金額資料不足，略過量價判斷。", 0
    if val is not None:
        v = val[val.index <= date].dropna()
        past = v[v.index < date].tail(20)
        if date in v.index and len(past) == 20 and past.mean() > 0:
            ratio = float(v[date] / past.mean())
            vol_text = f"成交金額 {_n(v[date] / 1e8)} 億，為前 20 日均量的 {ratio:.2f} 倍"
            if ratio >= 1.3:
                if pct > 0:
                    vol_text += "，價漲量增"
                    vol_pts = 1
                elif pct < 0:
                    vol_text += "，價跌量增、賣壓沉重"
                    vol_pts = -1
            elif ratio <= 0.7:
                vol_text += "，價漲量縮" if pct > 0 else "，價跌量縮" if pct < 0 else "，量縮"
            else:
                vol_text += "，量能無明顯變化"
            vol_text += "。"

    # 6. 法人
    f_text, f_pts, pending = "三大法人買賣超尚未公布（約 15:00 後），略過。", 0, True
    fl = None
    if flows is not None and len(flows):
        fl = flows[flows.index <= date]
    if fl is not None and date in fl.index and np.isfinite(fl.at[date, "foreign"]):
        pending = False
        r = fl.loc[date]
        parts = [f"外資{_side(r['foreign'])} {_yi(r['foreign'])} 億"]
        if "trust" in fl and np.isfinite(r["trust"]):
            parts[0] += f"、投信{_side(r['trust'])} {_yi(r['trust'])} 億"
        last5 = dates[-5:]
        if all(d in fl.index for d in last5):
            cum_f = float(fl.loc[last5, "foreign"].sum())
            t5 = f"近 5 日累計外資{_side(cum_f)} {_yi(cum_f)} 億"
            if "trust" in fl:
                cum_t = float(fl.loc[last5, "trust"].sum())
                t5 += f"、投信{_side(cum_t)} {_yi(cum_t)} 億"
            parts.append(t5)
            f_pts = 1 if cum_f > 0 else -1 if cum_f < 0 else 0
        for col, nm in (("foreign", "外資"), ("trust", "投信")):
            sg, n = _streak(fl, dates, col)
            if n >= 3:
                parts.append(f"{nm}{'連買' if sg > 0 else '連賣'} {n} 日")
        f_text = "；".join(parts) + "。"
        if f_pts == 0 and not all(d in fl.index for d in last5):
            f_text += "（近 5 日資料不全，累計不計分）"

    # 7. 市場廣度
    b_text, b_pts = "市場廣度資料不足。", 0
    if breadth and breadth.get("above20") is not None:
        up, down = breadth["up"], breadth["down"]
        b_text = (f"上漲 {up} 家、下跌 {down} 家；站上月線的個股 {breadth['above20'] * 100:.0f}%、"
                  f"站上季線 {breadth['above60'] * 100:.0f}%")
        if pct > 0 and down > up * 1.2:
            b_text += "；指數收漲但下跌家數較多，主要靠權值股撐盤"
        elif pct < 0 and up > down * 1.2:
            b_text += "；指數收跌但上漲家數較多，跌勢集中在權值股"
        b_text += "。"
        b_pts = 1 if breadth["above20"] >= 0.5 else -1

    # 8. 月營收
    r_text, r_pts = "月營收資料不足。", 0
    if rev:
        label, ratio, prev_ratio = rev
        tag = "偏強" if ratio >= 0.55 else "偏弱" if ratio < 0.45 else "中性"
        r_text = f"最新已公告的 {label}月營收，年增為正的公司占 {ratio * 100:.0f}%"
        if prev_ratio is not None:
            dp = (ratio - prev_ratio) * 100
            r_text += f"（比前月{'增' if dp >= 0 else '減'} {abs(dp):.1f} 個百分點）"
        r_text += f"，{tag}。"
        r_pts = 1 if tag == "偏強" else -1 if tag == "偏弱" else 0

    # 9. 綜合分數
    def add(label, pts):
        if pts:
            score_items.append([label, pts])

    if "月線" in mas:
        k = _cmp(c, mas["月線"].iloc[-1])
        add("在月線之上" if k > 0 else "在月線之下", k)
    if "季線" in mas:
        k = _cmp(c, mas["季線"].iloc[-1])
        add("在季線之上" if k > 0 else "在季線之下", 2 * k)
    add("多頭排列" if bull_order > 0 else "空頭排列", bull_order)
    if "月線" in slope:
        add("月線上揚" if slope["月線"] > 0 else "月線下彎", slope["月線"])
    add("價漲量增" if vol_pts > 0 else "價跌量增", vol_pts)
    add("外資近 5 日買超" if f_pts > 0 else "外資近 5 日賣超", f_pts)
    add("站上月線個股過半" if b_pts > 0 else "站上月線個股不到一半", b_pts)
    add("營收偏強" if r_pts > 0 else "營收偏弱", r_pts)
    score = int(sum(p for _, p in score_items))
    stance = "偏多" if score >= 3 else "偏空" if score <= -3 else "中性"

    # 10. 支撐與壓力
    levels = {n: float(ma.iloc[-1]) for n, ma in mas.items() if np.isfinite(ma.iloc[-1])}
    lows = [(v, n) for n, v in levels.items() if _cmp(v, c) < 0]
    highs = [(v, n) for n, v in levels.items() if _cmp(v, c) > 0]
    sup = max(lows) if lows else (float(s.iloc[-20:].min()), "近 20 日低點")
    res = min(highs) if highs else (float(s.iloc[-20:].max()), "近 20 日高點")

    # 11. 結論句與輸出
    flow_clause = ""
    if not pending and np.isfinite(fl.at[date, "foreign"]) and fl.at[date, "foreign"] != 0:
        flow_clause = f"；外資{_side(fl.at[date, 'foreign'])} {_yi(fl.at[date, 'foreign'])} 億"
    headline = f"加權指數 {_n(c)}（{_pct(pct)}）" + (f"，{'、'.join(events)}" if events else "") + flow_clause
    view = {
        "v": VERSION, "date": date, "close": round(c, 2), "pct": round(pct, 6), "stance": stance, "score": score,
        "score_items": score_items, "headline": headline, "events": events, "flows_pending": pending,
        "support": {"name": sup[1], "price": round(sup[0], 2)}, "resistance": {"name": res[1], "price": round(res[0], 2)},
        "paras": {
            "技術面": "；".join(tech) + "。",
            "量能": vol_text,
            "法人籌碼": f_text,
            "市場廣度": b_text,
            "基本面": r_text,
            "看法": f"{stance}：{CONCLUSION[stance]}。支撐：{sup[1]} {_n(sup[0])}；壓力：{res[1]} {_n(res[0])}。",
        },
    }
    if BAD.search(json.dumps(view, ensure_ascii=False)):
        print(f"::warning title=技術面看法::{date} 的文字出現 nan/None/inf，已略過這一天")
        return None
    return view


# ---------------------------------------------------------------- 從 repo 既有資料組出輸入
def _flows_path():
    return config.DATA_DIR / "market" / "flows_hist.csv"


def load_flows(extra: dict | None = None, day: str | None = None) -> pd.DataFrame:
    """三大法人（元）：flows_hist.csv ＋ 每日 json 的 flows.amount ＋ 今天剛抓到的（extra）。"""
    rows = {}
    p = _flows_path()
    if p.exists():
        for r in pd.read_csv(p, dtype={"date": str}).itertuples(index=False):
            rows[r.date] = {"foreign": r.foreign, "trust": r.trust, "dealer": r.dealer, "total": r.total}
    d = config.DATA_DIR / "market" / "days"
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            amt = (json.loads(f.read_text("utf-8")).get("flows") or {}).get("amount")
        except ValueError:
            continue
        if amt and amt.get("foreign") is not None:
            rows[f.stem] = {k: amt.get(k, np.nan) for k in ("foreign", "trust", "dealer", "total")}
    if extra and day and extra.get("foreign") is not None:
        rows[day] = {k: extra.get(k, np.nan) for k in ("foreign", "trust", "dealer", "total")}
    df = pd.DataFrame.from_dict(rows, orient="index", columns=["foreign", "trust", "dealer", "total"]).astype(float)
    return df.sort_index()


def save_flows(df: pd.DataFrame) -> None:
    out = df.copy()
    out.index.name = "date"
    p = _flows_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(p, index=False)


def fetch_missing_flows(dates: list[str], fetch) -> int:
    """對缺少三大法人的交易日，用 fetch(date) 補抓（BFI82U）；抓不到的日子略過。"""
    have = load_flows()
    new = {}
    for d in dates:
        if d in have.index:
            continue
        try:
            r = fetch(_date.fromisoformat(d))
        except Exception as e:  # noqa: BLE001
            print(f"三大法人 {d} 抓取失敗：{type(e).__name__}")
            continue
        if r and r.get("foreign") is not None:
            new[d] = {k: r.get(k, np.nan) for k in ("foreign", "trust", "dealer", "total")}
    if new:
        save_flows(pd.concat([have, pd.DataFrame.from_dict(new, orient="index")]).sort_index())
    return len(new)


class Inputs:
    """一次載入所有輸入；view(date) 只會用到 date（含）以前的資料。"""

    def __init__(self, idx, val, closes, flows, rev_tbl):
        self.idx, self.val, self.flows, self.rev_tbl = idx, val, flows, rev_tbl
        self.closes = closes
        filled = closes.ffill()
        self.ma20 = filled.rolling(20, min_periods=20).mean()
        self.ma60 = filled.rolling(60, min_periods=60).mean()

    def breadth(self, date: str) -> dict | None:
        c = self.closes
        if date not in c.index:
            return None
        i = c.index.get_loc(date)
        if i < 1:
            return None
        today, prev = c.iloc[i], c.iloc[i - 1]
        both = today.notna() & prev.notna()
        up, down = int((today[both] > prev[both]).sum()), int((today[both] < prev[both]).sum())
        out = {"up": up, "down": down, "flat": int(both.sum()) - up - down, "above20": None, "above60": None}
        for key, ma in (("above20", self.ma20), ("above60", self.ma60)):
            m = ma.loc[date]
            ok = today.notna() & m.notna()
            if ok.sum() >= 300:
                out[key] = float((today[ok] > m[ok]).sum() / ok.sum())
        return out if out["above20"] is not None and out["above60"] is not None else None

    def revenue(self, date: str):
        p = update_data.latest_final_revenue_month(_date.fromisoformat(date))
        cur, prv = self.rev_tbl.get(str(p)), self.rev_tbl.get(str(p - 1))
        if not cur or cur[1] < 300:
            return None
        return (f"{p.year} 年 {p.month} 月", cur[0], prv[0] if prv and prv[1] >= 300 else None)

    def view(self, date: str) -> dict | None:
        return compute(date, self.idx, self.val, self.flows, self.breadth(date), self.revenue(date))


def _rev_table() -> dict:
    rv = store.load_revenue()
    if rv.empty:
        return {}
    rv = rv[rv["code"].astype(str).str.fullmatch(r"[1-9]\d{3}") & (rv["rev_ly"] > 0) & rv["rev"].notna()]
    g = (rv["rev"] > rv["rev_ly"]).groupby(rv["ym"]).agg(["mean", "size"])
    return {str(ym): (float(r["mean"]), int(r["size"])) for ym, r in g.iterrows()}


def load_inputs(upto: str, extra: dict | None = None, n_price_days: int = 170) -> Inputs:
    """extra：收盤任務在 17:20 以前手上才有的當日資料 {'index','close_map','value','flows'}。"""
    extra = extra or {}
    p = config.DATA_DIR / "market" / "intraday.csv"
    idx = pd.Series(dtype=float)
    if p.exists():
        df = pd.read_csv(p, dtype={"date": str})
        idx = pd.Series(df["close"].values, index=df["date"].values, dtype=float)
    if extra.get("index") and upto not in idx.index:
        idx.loc[upto] = float(extra["index"])
    idx = idx.sort_index()

    files = [f for f in sorted(store._p("price").glob("*/*.csv.gz")) if f.name[:8] <= upto.replace("-", "")]
    cl, val = {}, {}
    for f in files[-n_price_days:]:
        d = f"{f.name[:4]}-{f.name[4:6]}-{f.name[6:8]}"
        df = pd.read_csv(f, dtype={"code": str}, usecols=["code", "close", "value"])
        val[d] = float(df["value"].sum())
        st = df[df["code"].str.fullmatch(STOCK.pattern)]
        cl[d] = pd.Series(st["close"].values, index=st["code"].values)
    if extra.get("close_map") and upto not in cl:
        cm = {k: v for k, v in extra["close_map"].items() if STOCK.match(str(k))}
        cl[upto] = pd.Series(cm, dtype=float)
        if extra.get("value"):
            val[upto] = float(extra["value"])
    closes = pd.DataFrame(cl).T.sort_index() if cl else pd.DataFrame()
    closes = closes[closes.index <= upto]
    return Inputs(idx, pd.Series(val, dtype=float).sort_index(), closes,
                  load_flows(extra.get("flows"), upto), _rev_table())


def view_for(date: str, extra: dict | None = None) -> dict | None:
    return load_inputs(date, extra).view(date)


# ---------------------------------------------------------------- 圖：近 120 日加權指數與月線、季線、年線
def chart_svg(idx: pd.Series, date: str, n: int = 120) -> str:
    s = idx[idx.index <= date].dropna().astype(float)
    if len(s) < MIN_DAYS:
        return ""
    lines = [("加權指數", s, "var(--text-primary)", 1.8), ("月線", s.rolling(20).mean(), "var(--series-1)", 1.3),
             ("季線", s.rolling(60).mean(), "var(--series-2)", 1.3), ("年線", s.rolling(240).mean(), "var(--series-3)", 1.3)]
    tail = s.index[-n:]
    vals = [v.reindex(tail).values for _, v, _, _ in lines]
    finite = np.concatenate([a[np.isfinite(a)] for a in vals])
    lo, hi = float(finite.min()), float(finite.max())
    pad = (hi - lo) * 0.06 or 1.0
    lo, hi = lo - pad, hi + pad
    W, H, L, R, T, B = 360, 190, 46, 6, 8, 20
    X = lambda i: L + (W - L - R) * (i / max(len(tail) - 1, 1))
    Y = lambda v: T + (H - T - B) * (1 - (v - lo) / (hi - lo))
    g = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--grid)"/>'
                 f'<text x="{L - 4}" y="{Y(v) + 3:.1f}" text-anchor="end" font-size="9" fill="var(--text-muted)">{v:,.0f}</text>')
    for i in (0, len(tail) // 2, len(tail) - 1):
        g.append(f'<text x="{X(i):.1f}" y="{H - 6}" text-anchor="{"start" if i == 0 else "end" if i == len(tail) - 1 else "middle"}" '
                 f'font-size="9" fill="var(--text-muted)">{tail[i][5:]}</text>')
    for (name, _, color, w), a in zip(lines, vals):
        d, pen = "", False
        for i, v in enumerate(a):
            if not np.isfinite(v):
                pen = False
                continue
            d += f"{'L' if pen else 'M'}{X(i):.1f} {Y(v):.1f}"
            pen = True
        if d:
            g.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round"/>')
    legend = "".join(f"<span><span class='sw' style='background:{c}'></span>{nm}</span>" for nm, _, c, _ in lines)
    return (f"<div class='legend'>{legend}</div>"
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="近 {len(tail)} 日加權指數與月線、季線、年線" '
            f'style="display:block;width:100%;height:auto">{"".join(g)}</svg>')
