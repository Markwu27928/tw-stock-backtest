"""收盤後「支撐／壓力警戒」：加權指數收盤跌破前 60／120 日最低收盤、或突破前 20／60 日最高收盤。

回測結論（2017 起，由 stats() 每天用全部歷史重算，不寫死在頁面上）：
- 跌破支撐＝進入高波動區：10 天內再跌 5% 的機率約平常 3 倍，但急彈 5% 的機率也加倍，方向不明。
- 突破壓力≠暴漲：暴漲機率和平常差不多，但崩跌機率明顯降低，偏多。
純函式；只用到 date 當天收盤以前的資料。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H, BIG = 10, 0.05
START = "2017-01-01"
# (鍵, 名稱, 天數, 方向)：方向 -1＝支撐（跌破）、+1＝壓力（突破）
LEVELS = [("s60", "60 日低點", 60, -1), ("s120", "120 日低點", 120, -1),
          ("r20", "20 日高點", 20, 1), ("r60", "60 日高點", 60, 1)]


def _prior(c: pd.Series, n: int, side: int) -> pd.Series:
    r = c.shift(1).rolling(n)
    return r.min() if side < 0 else r.max()


def _broke(c: pd.Series, n: int, side: int) -> pd.Series:
    p = _prior(c, n, side)
    return (c < p) if side < 0 else (c > p)


def stats(c: pd.Series) -> dict:
    """各事件「第一天突破」之後：10 天內崩 5%／暴漲 5% 的比例、20 天後上漲比例；另附平常日子的基準。"""
    c = c.dropna().astype(float).sort_index()
    win = pd.concat([c.shift(-k) for k in range(1, H + 1)], axis=1)
    lo, hi = win.min(axis=1, skipna=False) / c - 1, win.max(axis=1, skipna=False) / c - 1
    f20 = c.shift(-20) / c - 1
    ok = lo.notna() & f20.notna() & (c.index >= START)

    def summ(m: pd.Series) -> dict:
        m = m & ok
        n = int(m.sum())
        if not n:
            return {"n": 0, "crash": None, "boom": None, "up20": None}
        return {"n": n, "crash": float((lo[m] < -BIG).mean()), "boom": float((hi[m] > BIG).mean()),
                "up20": float((f20[m] > 0).mean())}

    out = {"base": summ(pd.Series(True, index=c.index))}
    for key, _, n, side in LEVELS:
        b = _broke(c, n, side)
        out[key] = summ(b & ~b.shift(1, fill_value=False))
    return out


def view(c: pd.Series, date: str) -> dict | None:
    """date 當天收盤的警戒狀態，以及明天起要看的點位。"""
    c = c[c.index <= date].dropna().astype(float).sort_index()
    if len(c) < 130 or c.index[-1] != date:
        return None
    close = float(c.iloc[-1])
    out = {"date": date, "close": close, "levels": {}, "stats": stats(c)}
    for key, name, n, side in LEVELS:
        today_broke = bool(_broke(c, n, side).iloc[-1])
        b = _broke(c, n, side)
        last = b[b].index[-1] if b.any() else None
        nxt = float(c.iloc[-n:].min() if side < 0 else c.iloc[-n:].max())          # 含今天：明天的警戒值
        when = c.iloc[-n:].idxmin() if side < 0 else c.iloc[-n:].idxmax()
        out["levels"][key] = {"name": name, "side": side, "prior": float(_prior(c, n, side).iloc[-1]),
                              "broke": today_broke, "next": nxt, "next_date": when,
                              "dist": nxt / close - 1, "last_break": last,
                              "since": int(len(c) - 1 - list(c.index).index(last)) if last else None}
    out["danger"] = any(out["levels"][k]["broke"] for k in ("s60", "s120"))
    out["breakout"] = any(out["levels"][k]["broke"] for k in ("r20", "r60"))
    # 最近 10 個交易日內跌破過 60 日低點，仍算高波動區
    s = out["levels"]["s60"]
    out["zone"] = bool(s["since"] is not None and s["since"] < H)
    out["bw"] = bw_view(c)
    return out


# ---------------------------------------------------------------- 布林帶寬
BW_BUCKETS = [(0.0, 0.1, "最窄 10%（擠壓）"), (0.1, 0.3, "偏窄"), (0.3, 0.7, "一般"), (0.7, 0.9, "偏寬"), (0.9, 1.01, "最寬 10%")]


def bandwidth(c: pd.Series) -> tuple[pd.Series, pd.Series]:
    """布林帶寬＝(上軌−下軌)／中線＝4×20 日標準差／20 日均線；百分位＝今天在過去 250 天（不含今天）中的位置。"""
    c = c.dropna().astype(float).sort_index()
    bw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    pct = bw.rolling(251).apply(lambda x: float((x[:-1] < x[-1]).mean()), raw=True)
    return bw, pct


def bw_stats(c: pd.Series) -> list[dict]:
    """依帶寬百分位分組：之後 10 天內再跌／再漲 5% 的比例、10 日漲跌幅絕對值平均、20 天後帶寬變成幾倍（中位數）。"""
    c = c.dropna().astype(float).sort_index()
    bw, pct = bandwidth(c)
    win = pd.concat([c.shift(-k) for k in range(1, H + 1)], axis=1)
    lo, hi = win.min(axis=1, skipna=False) / c - 1, win.max(axis=1, skipna=False) / c - 1
    absr = (c.shift(-H) / c - 1).abs()
    exp = bw.shift(-20) / bw
    ok = lo.notna() & pct.notna() & exp.notna() & (c.index >= START)
    out = []
    for a, b, name in BW_BUCKETS:
        m = ok & (pct >= a) & (pct < b)
        n = int(m.sum())
        out.append({"name": name, "lo": a, "hi": min(b, 1.0), "n": n,
                    "crash": float((lo[m] < -BIG).mean()) if n else None,
                    "boom": float((hi[m] > BIG).mean()) if n else None,
                    "absr": float(absr[m].mean()) if n else None,
                    "exp": float(exp[m].median()) if n else None})
    return out


def bw_view(c: pd.Series) -> dict | None:
    bw, pct = bandwidth(c)
    if not (np.isfinite(bw.iloc[-1]) and np.isfinite(pct.iloc[-1])):
        return None
    st = bw_stats(c)
    p = float(pct.iloc[-1])
    k = next(i for i, x in enumerate(st) if x["lo"] <= p < x["hi"] or (i == len(st) - 1 and p >= x["lo"]))
    hist = bw[bw.index >= START].dropna()
    return {"value": float(bw.iloc[-1]), "pct": p, "median": float(hist.median()),
            "q10": float(hist.quantile(0.1)), "q90": float(hist.quantile(0.9)), "bucket": k, "stats": st}


# ---------------------------------------------------------------- 圖
def _path(xs, ys) -> str:
    d, pen = "", False
    for x, y in zip(xs, ys):
        if not np.isfinite(y):
            pen = False
            continue
        d += f"{'L' if pen else 'M'}{x:.1f} {y:.1f}"
        pen = True
    return d


def _step(xs, ys) -> str:
    """階梯線（支撐、壓力每天只在收盤後改變）。"""
    d, pen, prev = "", False, None
    for x, y in zip(xs, ys):
        if not np.isfinite(y):
            pen = False
            continue
        if pen:
            d += f"L{x:.1f} {prev:.1f}L{x:.1f} {y:.1f}"
        else:
            d += f"M{x:.1f} {y:.1f}"
        pen, prev = True, y
    return d


def chart_svg(c: pd.Series, date: str, n: int = 120) -> str:
    """近 n 日：收盤、布林通道（陰影）、支撐（前 60 日低點）、壓力（前 20 日高點），標出跌破／突破的日子；下方是布林帶寬。"""
    s = c[c.index <= date].dropna().astype(float).sort_index()
    if len(s) < 130:
        return ""
    ma, sd = s.rolling(20).mean(), s.rolling(20).std()
    up, dn = ma + 2 * sd, ma - 2 * sd
    sup, res = _prior(s, 60, -1), _prior(s, 20, 1)
    bs, br = _broke(s, 60, -1), _broke(s, 20, 1)
    bw, _ = bandwidth(s)
    hist = bw[bw.index >= START].dropna()
    q10, q90 = float(hist.quantile(0.1)), float(hist.quantile(0.9))
    tail = s.index[-n:]
    a = {k: v.reindex(tail).values for k, v in
         {"c": s, "up": up, "dn": dn, "ma": ma, "sup": sup, "res": res, "bw": bw}.items()}
    fin = np.concatenate([a[k][np.isfinite(a[k])] for k in ("c", "up", "dn", "sup", "res")])
    lo, hi = float(fin.min()), float(fin.max())
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    W, L, R, T = 360, 46, 6, 8
    H1, GAP, H2, B = 190, 14, 60, 18
    xs = [L + (W - L - R) * (i / max(len(tail) - 1, 1)) for i in range(len(tail))]
    Y = lambda v: T + (H1 - T) * (1 - (v - lo) / (hi - lo))
    top2 = T + H1 + GAP
    bmax = max(float(np.nanmax(a["bw"])), q90) * 1.1
    Y2 = lambda v: top2 + H2 * (1 - v / bmax)
    g = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--grid)"/>'
                 f'<text x="{L - 4}" y="{Y(v) + 3:.1f}" text-anchor="end" font-size="9" fill="var(--text-muted)">{v:,.0f}</text>')
    # 布林通道陰影
    ok = [i for i in range(len(tail)) if np.isfinite(a["up"][i]) and np.isfinite(a["dn"][i])]
    if ok:
        poly = " ".join(f"{xs[i]:.1f},{Y(a['up'][i]):.1f}" for i in ok) + " " + \
               " ".join(f"{xs[i]:.1f},{Y(a['dn'][i]):.1f}" for i in reversed(ok))
        g.append(f'<polygon points="{poly}" fill="var(--series-1)" fill-opacity="0.10" stroke="none"/>')
    g.append(f'<path d="{_path(xs, [Y(v) for v in a["ma"]])}" fill="none" stroke="var(--series-1)" stroke-width="1" stroke-opacity="0.6"/>')
    g.append(f'<path d="{_step(xs, [Y(v) for v in a["res"]])}" fill="none" stroke="var(--up)" stroke-width="1.2" stroke-dasharray="4 3"/>')
    g.append(f'<path d="{_step(xs, [Y(v) for v in a["sup"]])}" fill="none" stroke="var(--down)" stroke-width="1.2" stroke-dasharray="4 3"/>')
    g.append(f'<path d="{_path(xs, [Y(v) for v in a["c"]])}" fill="none" stroke="var(--text-primary)" stroke-width="1.8" stroke-linejoin="round"/>')
    # 跌破（▼ 綠）／突破（▲ 紅）
    for i, d in enumerate(tail):
        y = Y(a["c"][i])
        if bs.get(d, False):
            g.append(f'<path d="M{xs[i] - 4:.1f} {y + 6:.1f}L{xs[i] + 4:.1f} {y + 6:.1f}L{xs[i]:.1f} {y + 12:.1f}Z" fill="var(--down)"/>')
        if br.get(d, False):
            g.append(f'<path d="M{xs[i] - 4:.1f} {y - 6:.1f}L{xs[i] + 4:.1f} {y - 6:.1f}L{xs[i]:.1f} {y - 12:.1f}Z" fill="var(--up)"/>')
    # 帶寬
    for v, lab in ((q10, "擠壓"), (q90, "極寬")):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y2(v):.1f}" y2="{Y2(v):.1f}" stroke="var(--text-muted)" stroke-dasharray="2 3"/>'
                 f'<text x="{L - 4}" y="{Y2(v) + 3:.1f}" text-anchor="end" font-size="9" fill="var(--text-muted)">{lab} {v * 100:.0f}%</text>')
    g.append(f'<line x1="{L}" x2="{W - R}" y1="{top2 + H2:.1f}" y2="{top2 + H2:.1f}" stroke="var(--grid)"/>')
    g.append(f'<path d="{_path(xs, [Y2(v) for v in a["bw"]])}" fill="none" stroke="var(--series-2)" stroke-width="1.5"/>')
    last = a["bw"][-1]
    if np.isfinite(last):
        g.append(f'<text x="{W - R}" y="{Y2(last) - 4:.1f}" text-anchor="end" font-size="9" fill="var(--series-2)">帶寬 {last * 100:.1f}%</text>')
    Ht = top2 + H2 + B
    for i in (0, len(tail) // 2, len(tail) - 1):
        g.append(f'<text x="{xs[i]:.1f}" y="{Ht - 5}" text-anchor="{"start" if i == 0 else "end" if i == len(tail) - 1 else "middle"}" '
                 f'font-size="9" fill="var(--text-muted)">{tail[i][5:]}</text>')
    legend = ("<span><span class='sw' style='background:var(--text-primary)'></span>加權指數</span>"
              "<span><span class='sw' style='background:var(--series-1);opacity:.35'></span>布林通道</span>"
              "<span><span class='sw' style='background:var(--down)'></span>支撐（60 日低點）▼跌破</span>"
              "<span><span class='sw' style='background:var(--up)'></span>壓力（20 日高點）▲突破</span>"
              "<span><span class='sw' style='background:var(--series-2)'></span>布林帶寬</span>")
    return (f"<div class='legend'>{legend}</div>"
            f'<svg viewBox="0 0 {W} {Ht}" role="img" aria-label="近 {len(tail)} 日加權指數、布林通道、支撐壓力與跌破突破點，下方為布林帶寬" '
            f'style="display:block;width:100%;height:auto">{"".join(g)}</svg>')
