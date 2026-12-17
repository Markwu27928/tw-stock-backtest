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
    return out
