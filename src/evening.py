"""18:00 兩天後／7 天後的指數預測值。

做法（純函式，方便測試、不偷看未來）
- 把歷史上「h 個交易日後的報酬」除以「當時最近 20 天的日波動 × √h」，得到標準化報酬 z。
- 今天的預測 = 今天收盤 × (1 + z 的分位數 × 今天的波動 × √h)：
    預測值（mid）＝ 50% 分位：歷史上約一半的日子會達標
    保守目標（safe）＝ 20% 分位：歷史上約 8 成的日子會達標
    80% 區間（lo～hi）＝ 10%～90% 分位
- 達標＝h 個交易日後的收盤 ≥ 預測值（只要超過就算）。
- 驗證過：方向（漲跌）用任何 18:00 能取得的資料都猜不贏「一律猜漲」，所以這裡只做點位與區間，
  不另外宣稱能判斷方向。
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

HORIZONS = (2, 7)
VOL_N = 20
MIN_HIST = 500
TEST_START = "2019-01-01"
Q = {"lo": 0.1, "safe": 0.2, "mid": 0.5, "hi": 0.9}


def _z(c: pd.Series, h: int) -> tuple[pd.Series, pd.Series]:
    vol = c.pct_change().rolling(VOL_N).std()
    f = c.shift(-h) / c - 1
    return f / (vol * math.sqrt(h)), vol


def _levels(base: float, k: float, z_hist: pd.Series) -> dict:
    return {name: base * (1 + float(z_hist.quantile(q)) * k) for name, q in Q.items()}


def forecast(c: pd.Series, h: int) -> dict | None:
    """c：加權指數收盤（索引 'YYYY-MM-DD'，最後一筆是今天）。"""
    c = c.dropna().astype(float).sort_index()
    z, vol = _z(c, h)
    hist = z.dropna()                       # 最後 h 天還不知道答案，自然被排除
    v = float(vol.iloc[-1]) if len(vol) else np.nan
    if len(hist) < MIN_HIST or not np.isfinite(v):
        return None
    base = float(c.iloc[-1])
    out = {"h": h, "base": base, "vol": v, "n": int(len(hist)), **_levels(base, v * math.sqrt(h), hist)}
    fwd = c.shift(-h) / c - 1
    out["up_rate"] = float((fwd.dropna() > 0).mean())
    return out


def backtest(c: pd.Series, h: int) -> dict:
    """逐月滾動：每個月只用「答案在該月以前已揭曉」的歷史算分位數。"""
    c = c.dropna().astype(float).sort_index()
    z, vol = _z(c, h)
    fwd = c.shift(-h) / c - 1
    idx = list(c.index)
    mid_hit, safe_hit, inside, err = [], [], [], []
    for m in sorted({d[:7] for d in idx if d >= TEST_START}):
        start = next(i for i, d in enumerate(idx) if d >= m + "-01")
        tr = z.iloc[:max(start - h, 0)].dropna()
        if len(tr) < MIN_HIST:
            continue
        te = [d for d in idx[start:] if d[:7] == m]
        for d in te:
            f, v = fwd.get(d), vol.get(d)
            if not (np.isfinite(f) and np.isfinite(v)):
                continue
            lv = _levels(1.0, v * math.sqrt(h), tr)
            a = 1 + f
            mid_hit.append(a >= lv["mid"])
            safe_hit.append(a >= lv["safe"])
            inside.append(lv["lo"] <= a <= lv["hi"])
            err.append(abs(a - lv["mid"]))
    n = len(err)
    mean = (lambda x: float(np.mean(x)) if n else None)
    return {"n": n, "mid_rate": mean(mid_hit), "safe_rate": mean(safe_hit),
            "in_range": mean(inside), "mae": mean(err)}


def target_date(d: str, h: int) -> str:
    """預計的第 h 個交易日（只跳過週末；遇到國定假日會再順延，實際以交易日計算）。"""
    x = date.fromisoformat(d)
    k = 0
    while k < h:
        x += timedelta(days=1)
        if x.weekday() < 5:
            k += 1
    return x.isoformat()


def settle(f: dict, c: pd.Series) -> dict | None:
    """對答案：f 是某一天產生的單一期預測（含 base_date、h、mid、safe、lo、hi）。"""
    c = c.dropna().sort_index()
    idx = list(c.index)
    if f.get("base_date") not in idx:
        return None
    j = idx.index(f["base_date"]) + f["h"]
    if j >= len(idx):
        return None
    a = float(c.iloc[j])
    return {"date": idx[j], "close": a, "mid_hit": bool(a >= f["mid"]), "safe_hit": bool(a >= f["safe"]),
            "in_range": bool(f["lo"] <= a <= f["hi"]), "err": a / f["mid"] - 1}


def live_stats(days: list[dict], h: int) -> dict:
    res = [((d.get("evening") or {}).get("f") or {}).get(str(h), {}).get("result") for d in days]
    res = [r for r in res if r]
    n = len(res)
    return {"n": n,
            "mid_rate": sum(r["mid_hit"] for r in res) / n if n else None,
            "safe_rate": sum(r["safe_hit"] for r in res) / n if n else None,
            "in_range": sum(r["in_range"] for r in res) / n if n else None}
