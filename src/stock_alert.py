"""個股「支撐／壓力警戒」：和大盤那張卡同樣的規則，套在選定的個股上。

追蹤哪些個股
- 超跌反彈規則的標的（rule_rebound.ASSETS）
- 方案 B 最新一個月的 10 檔（data/live_log.json）
- 觀察名單（data/watchlist.json 的 codes；公開 repo，只放代號，不放持股）

判斷（以還原權息後的收盤價，除息不會誤判成跌破）
- 跌破前 60／120 日最低收盤＝支撐警戒；突破前 20／60 日最高收盤、一年新高＝壓力突破
- 歷史比例：2017 年起每年取前一年平均成交值前 150 大個股合併回測，「第一天跌破／突破」之後
  10 個交易日內收盤曾再跌／再漲 10% 的比例；結果快取在 data/market/stock_alert_stats.json，每月重算
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from . import config, rule_rebound as RR, store

H, BIG = 10, 0.10
TOP_N = 150
START = "2017-01-01"
STOCK = r"[1-9]\d{3}"
LEVELS = [("s60", "60 日低點", 60, -1), ("s120", "120 日低點", 120, -1),
          ("r20", "20 日高點", 20, 1), ("r60", "60 日高點", 60, 1), ("r240", "一年新高", 240, 1)]
NAME = {k: n for k, n, _, _ in LEVELS}


def _p(name: str):
    return config.DATA_DIR / name


# ---------------------------------------------------------------- 追蹤名單
def universe() -> list[dict]:
    """[{code, tags}]：依規則標的 → 方案 B → 觀察名單的順序，重複的合併標籤。"""
    out: dict[str, list[str]] = {}
    for c in RR.ASSETS:
        out.setdefault(c, []).append("反彈規則")
    p = _p("live_log.json")
    if p.exists():
        log = json.loads(p.read_text("utf-8"))
        if log:
            m = sorted(log)[-1]
            for c in (log[m].get("picks") or {}).get("B", []):
                out.setdefault(str(c), []).append(f"方案 B（{m[5:]} 月）")
    w = _p("watchlist.json")
    if w.exists():
        for c in json.loads(w.read_text("utf-8")).get("codes", []):
            out.setdefault(str(c), []).append("觀察名單")
    return [{"code": c, "tags": t} for c, t in out.items()]


# ---------------------------------------------------------------- 計算
def _prior(s, n: int, side: int):
    r = s.shift(1).rolling(n, min_periods=n)
    return r.min() if side < 0 else r.max()


EPS = 1e-9          # 還原權息的浮點誤差不算跌破／突破


def _broke(s, n: int, side: int):
    p = _prior(s, n, side)
    return (s < p * (1 - EPS)) if side < 0 else (s > p * (1 + EPS))


def pooled_stats(close: pd.DataFrame, value: pd.DataFrame, divs: pd.DataFrame | None) -> dict:
    """close／value：日期 × 代號。回傳 base 與各事件的 {n, crash, boom, up20}。"""
    stocks = [c for c in close.columns if pd.Series([c]).str.fullmatch(STOCK).iloc[0]]
    close, value = close[stocks], value.reindex(columns=stocks)
    adj = RR.adjusted(close, divs)
    yr = value.groupby(value.index.year).mean()
    mask = pd.DataFrame(False, index=adj.index, columns=adj.columns)
    for y in yr.index:
        codes = [c for c in yr.loc[y].nlargest(TOP_N).index if c in mask.columns]
        mask.loc[mask.index.year == y + 1, codes] = True
    fut = [adj.shift(-k) for k in range(1, H + 1)]
    lo = pd.concat(fut, keys=range(H)).groupby(level=1).min() / adj - 1
    hi = pd.concat(fut, keys=range(H)).groupby(level=1).max() / adj - 1
    for k in range(1, H + 1):                      # 未來 10 天有缺值就不算
        lo = lo.where(adj.shift(-k).notna())
    f20 = adj.shift(-20) / adj - 1
    ok = mask & lo.notna() & f20.notna() & np.asarray(adj.index >= START)[:, None]

    def summ(m):
        m = m & ok
        n = int(m.values.sum())
        if not n:
            return {"n": 0, "crash": None, "boom": None, "up20": None}
        return {"n": n, "crash": float((lo[m] < -BIG).sum().sum() / n), "boom": float((hi[m] > BIG).sum().sum() / n),
                "up20": float((f20[m] > 0).sum().sum() / n)}

    out = {"base": summ(pd.DataFrame(True, index=adj.index, columns=adj.columns))}
    for key, _, n, side in LEVELS:
        b = _broke(adj, n, side)
        out[key] = summ(b & ~b.shift(1, fill_value=False))
    return out


def stock_view(adj: pd.Series, raw_close: float, name: str = "") -> dict | None:
    """單一個股：adj 為還原權息收盤（最後一筆＝今天，和原始價同單位）。"""
    s = adj.dropna().astype(float)
    if len(s) < 130:
        return None
    c = float(s.iloc[-1])
    out = {"close": raw_close, "chg": float(s.iloc[-1] / s.iloc[-2] - 1), "name": name, "levels": {}}
    for key, nm, n, side in LEVELS:
        if len(s) <= n:
            continue
        prior = float(_prior(s, n, side).iloc[-1])
        nxt = float(s.iloc[-n:].min() if side < 0 else s.iloc[-n:].max())
        out["levels"][key] = {"prior": prior, "broke": bool(c < prior * (1 - EPS) if side < 0 else c > prior * (1 + EPS)),
                              "next": nxt, "dist": nxt / c - 1}
    lv = out["levels"]
    out["danger"] = [k for k in ("s120", "s60") if lv.get(k, {}).get("broke")]
    out["breakout"] = [k for k in ("r240", "r60", "r20") if lv.get(k, {}).get("broke")]
    return out


def spark_svg(adj: pd.Series, n: int = 120) -> str:
    """迷你圖：收盤、支撐（前 60 日低點）、壓力（前 20 日高點），標出跌破／突破。"""
    s = adj.dropna().astype(float)
    if len(s) < 130:
        return ""
    sup, res = _prior(s, 60, -1), _prior(s, 20, 1)
    bs, br = _broke(s, 60, -1), _broke(s, 20, 1)
    tail = s.index[-n:]
    a = {k: v.reindex(tail).values for k, v in {"c": s, "sup": sup, "res": res}.items()}
    fin = np.concatenate([x[np.isfinite(x)] for x in a.values()])
    lo, hi = float(fin.min()), float(fin.max())
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad
    W, Hh, L, R = 300, 64, 2, 2
    xs = [L + (W - L - R) * i / max(len(tail) - 1, 1) for i in range(len(tail))]
    Y = lambda v: 2 + (Hh - 4) * (1 - (v - lo) / (hi - lo))

    def path(vals, step=False):
        d, pen, prev = "", False, None
        for x, v in zip(xs, vals):
            if not np.isfinite(v):
                pen = False
                continue
            y = Y(v)
            d += (f"L{x:.1f} {prev:.1f}L{x:.1f} {y:.1f}" if step else f"L{x:.1f} {y:.1f}") if pen else f"M{x:.1f} {y:.1f}"
            pen, prev = True, y
        return d

    g = [f'<path d="{path(a["res"], True)}" fill="none" stroke="var(--up)" stroke-width="1" stroke-dasharray="3 2"/>',
         f'<path d="{path(a["sup"], True)}" fill="none" stroke="var(--down)" stroke-width="1" stroke-dasharray="3 2"/>',
         f'<path d="{path(a["c"])}" fill="none" stroke="var(--text-primary)" stroke-width="1.4" stroke-linejoin="round"/>']
    for i, d in enumerate(tail):
        y = Y(a["c"][i])
        if bs.get(d, False):
            g.append(f'<path d="M{xs[i] - 3:.1f} {y + 4:.1f}L{xs[i] + 3:.1f} {y + 4:.1f}L{xs[i]:.1f} {y + 9:.1f}Z" fill="var(--down)"/>')
        if br.get(d, False):
            g.append(f'<path d="M{xs[i] - 3:.1f} {y - 4:.1f}L{xs[i] + 3:.1f} {y - 4:.1f}L{xs[i]:.1f} {y - 9:.1f}Z" fill="var(--up)"/>')
    return (f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="近 {len(tail)} 日收盤與支撐壓力" '
            f'style="display:block;width:100%;height:auto">{"".join(g)}</svg>')


# ---------------------------------------------------------------- 對外
def load_market(today: date, close_map: dict | None = None, today_divs: pd.DataFrame | None = None):
    """全市場個股收盤、成交值（日期 × 代號）與除權息表；close_map＝今天收盤（store 還沒有今天時補上）。"""
    px = store.load_daily("price")
    keep = {u["code"] for u in universe()}
    px = px[px["code"].str.fullmatch(STOCK) | px["code"].isin(keep)]
    names = px.sort_values("date").groupby("code")["name"].last().to_dict()
    close = px.pivot_table(index="date", columns="code", values="close")
    value = px.pivot_table(index="date", columns="code", values="value")
    ts = pd.Timestamp(today)
    if close_map and ts not in close.index:
        row = pd.Series({c: float(v) for c, v in close_map.items() if c in close.columns and v and np.isfinite(v)})
        close.loc[ts] = row
        close = close.sort_index()
    divs = store.load_dividends()
    if today_divs is not None and len(today_divs):
        td = today_divs.copy()
        td["date"] = pd.to_datetime(td["date"])
        divs = pd.concat([divs, td], ignore_index=True).drop_duplicates(["date", "code"])
    return close, value, divs, names


def get_stats(close, value, divs, today: date, force: bool = False) -> dict:
    p = _p("market") / "stock_alert_stats.json"
    if p.exists() and not force:
        st = json.loads(p.read_text("utf-8"))
        if st.get("month") == today.strftime("%Y-%m"):
            return st
    st = {"month": today.strftime("%Y-%m"), "made": today.isoformat(), "top_n": TOP_N, "big": BIG,
          **pooled_stats(close, value, divs)}
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1), "utf-8")
    return st


def build(today: date, close_map: dict | None = None, today_divs: pd.DataFrame | None = None) -> dict | None:
    close, value, divs, names = load_market(today, close_map, today_divs)
    ts = pd.Timestamp(today)
    if ts not in close.index:
        return None
    uni = universe()
    codes = [u["code"] for u in uni if u["code"] in close.columns]
    adj = RR.adjusted(close[codes], divs) if codes else pd.DataFrame()
    stocks, sparks = [], {}
    for u in uni:
        c = u["code"]
        if c not in adj.columns or not np.isfinite(close.at[ts, c]):
            stocks.append({"code": c, "tags": u["tags"], "status": "no_data", "name": names.get(c, "")})
            continue
        v = stock_view(adj[c][adj.index <= ts], float(close.at[ts, c]), names.get(c, ""))
        if v is None:
            stocks.append({"code": c, "tags": u["tags"], "status": "short", "name": names.get(c, "")})
            continue
        stocks.append({"code": c, "tags": u["tags"], "status": "ok", **v})
        sparks[c] = spark_svg(adj[c][adj.index <= ts])
    # 迷你圖只保留最新一天（覆寫），不放進每天的紀錄，避免 repo 越來越大
    (_p("market") / "stock_spark.json").write_text(
        json.dumps({"date": today.isoformat(), "svg": sparks}, ensure_ascii=False), "utf-8")
    return {"date": today.isoformat(), "stats": get_stats(close, value, divs, today), "stocks": stocks}


def load_sparks() -> dict:
    p = _p("market") / "stock_spark.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {}

