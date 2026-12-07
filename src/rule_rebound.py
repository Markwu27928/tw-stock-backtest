"""使用者的「大盤超跌找反彈」規則 v2（分批進場、MACD 為主出場）。

進場：加權指數 RSI(14) < 30 且收盤碰到或跌破布林下軌（20 日、2 個標準差），
      條件「新出現」的那天，每個標的用收盤價買一批。持有中也照買；
      每個標的資金分 3 份、一批 1 份，已有 3 批還沒完全出場時，第 4 次訊號略過。
出場：每一批各自計算（報酬以該批進場價為準），分兩半
  - MACD 半：收盤報酬 ≥ +3%，且標的 MACD 柱狀體（12、26、9）連續 2 天縮小 → 賣
             （第 j 天：r_j ≥ 3%、j-2 ≥ 進場日、h[j-2] > 0、h[j] < h[j-1] < h[j-2]）
  - 大盤半：該批第一次收盤報酬 ≥ +3% 的那天，加權指數收盤 ≤ 20 日線 → 當天賣；
             否則續抱，直到加權指數收盤 < 20 日線那天才賣
  沒有時間上限。個股（0050 以外）一批持有超過 60 個交易日只提醒，不自動賣。
價格：報酬與 MACD 一律用還原權息價（除權息日的報酬乘上 除權息前收盤 / 參考價）；
      單日還原報酬 < -50% 視為股票分割，當天報酬設為 0。頁面上的價格是原始價。

盤中（12:40）把即時價格當成「今天的收盤」暫時判斷；正式紀錄以收盤價為準。
所有狀態每次都從歷史資料重新推算，不另外存可能出錯的中間狀態。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ASSETS = ["0050", "2330", "2317", "2454", "1717"]
MAX_LOTS = 3                 # 每個標的最多同時 3 批
TARGET = 0.03                # 兩半都要先賺到 3% 才會賣
WARN_DAYS = 60               # 個股持有超過 60 個交易日提醒
SPLIT = -0.5                 # 單日還原報酬低於 -50% 視為分割
GO_LIVE = "2026-11-27"       # 這天以後進場的算「上線後」的實際紀錄


# ---------------------------------------------------------------- 指標
def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    u = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    v = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + u / v)


def boll_lower(s: pd.Series, n: int = 20) -> pd.Series:
    return s.rolling(n, min_periods=n).mean() - 2 * s.rolling(n, min_periods=n).std()


def macd_hist(s: pd.Series) -> pd.Series:
    dif = s.ewm(span=12, adjust=False, min_periods=12).mean() - s.ewm(span=26, adjust=False, min_periods=26).mean()
    return dif - dif.ewm(span=9, adjust=False, min_periods=9).mean()


def entry_signal(index: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({"index": index, "rsi": rsi(index), "lower": boll_lower(index)})
    out["cond"] = (out["rsi"] < 30) & (out["index"] <= out["lower"])
    out["new"] = out["cond"] & ~out["cond"].shift(1, fill_value=False)
    return out


def adjusted(prices: pd.DataFrame, divs: pd.DataFrame | None = None) -> pd.DataFrame:
    """還原權息價。以最後一天的原始價為基準，最近的價格和原始價一致（只影響比例，不影響判斷）。"""
    p = prices.ffill()
    f = pd.DataFrame(1.0, index=p.index, columns=p.columns)
    if divs is not None and len(divs):
        d = divs[divs["code"].isin(p.columns) & (divs["ref"] > 0) & (divs["before"] > 0)]
        for r in d.itertuples():
            ts = pd.Timestamp(r.date)
            if ts in f.index:
                f.at[ts, r.code] = r.before / r.ref
    ret = p / p.shift(1) * f - 1
    ret = ret.mask(ret < SPLIT, 0.0)                      # 分割（例如 0050 2025-06-18 一拆四）
    tri = (1 + ret.fillna(0)).cumprod().where(p.notna())
    return tri / tri.ffill().iloc[-1] * p.iloc[-1]


# ---------------------------------------------------------------- 單一批次推算
def _lot(ap: np.ndarray, h: np.ndarray, iv: np.ndarray, ima: np.ndarray, i: int):
    """第 i 天收盤進場的一批：回傳 (MACD 半出場日, 大盤半出場日, 第一次達 3% 的日子)，None＝還沒發生。"""
    base = ap[i]
    ex_m = ex_k = hit = None
    for j in range(i + 1, len(ap)):
        r = ap[j] / base - 1
        if hit is None and r >= TARGET:
            hit = j
        if ex_m is None and r >= TARGET and j - 2 >= i and h[j - 2] > 0 and h[j] < h[j - 1] < h[j - 2]:
            ex_m = j
        if ex_k is None and hit is not None:
            if (j == hit and iv[j] <= ima[j]) or (j > hit and iv[j] < ima[j]):
                ex_k = j
        if ex_m is not None and ex_k is not None:
            break
    return ex_m, ex_k, hit


def _shrink(h: np.ndarray, j: int) -> int:
    """到第 j 天為止，柱狀體（在正值區）已連續縮小幾天。"""
    n = 0
    while n < 2 and j - n - 1 >= 0 and h[j - n - 1] > 0 and h[j - n] < h[j - n - 1]:
        n += 1
    return n


def replay(index: pd.Series, prices: pd.DataFrame, divs: pd.DataFrame | None = None) -> dict:
    """index：加權指數收盤（日期索引，最後一天可以是盤中暫定值）；prices：各標的原始收盤；divs：除權息表。"""
    sig = entry_signal(index)
    dates = [str(d)[:10] for d in index.index]
    prices = prices.reindex(index.index).ffill()
    adj = adjusted(prices, divs)
    iv = index.values.astype(float)
    ima = index.rolling(20, min_periods=20).mean().values
    last = len(dates) - 1
    trades, skipped = [], []
    for a in prices.columns:
        raw, ap = prices[a].values, adj[a].values
        h = macd_hist(adj[a]).values
        ends: list[int | None] = []           # 每一批完全出場的日子（None＝還沒）
        for i in np.flatnonzero(sig["new"].values):
            if not np.isfinite(ap[i]):
                continue
            if sum(1 for e in ends if e is None or e > i) >= MAX_LOTS:
                skipped.append({"asset": a, "date": dates[i]})
                continue
            ex_m, ex_k, hit = _lot(ap, h, iv, ima, i)
            leg = lambda j: None if j is None else {"date": dates[j], "price": float(raw[j]),
                                                     "ret": float(ap[j] / ap[i] - 1)}
            t = {"asset": a, "lot": len(ends) + 1, "entry_date": dates[i], "entry_price": float(raw[i]),
                 "macd_exit": leg(ex_m), "mkt_exit": leg(ex_k),
                 "hit_date": dates[hit] if hit is not None else None, "live": dates[i] >= GO_LIVE}
            if ex_m is not None and ex_k is not None:
                t["ret"] = float((t["macd_exit"]["ret"] + t["mkt_exit"]["ret"]) / 2)     # 兩半平均
                t["days"] = int(max(ex_m, ex_k) - i)
                ends.append(max(ex_m, ex_k))
            else:
                ends.append(None)
                now_ret = float(ap[last] / ap[i] - 1)
                t.update({"open": True, "now_price": float(raw[last]), "now_ret": now_ret, "days": int(last - i)})
                t["macd"] = {"hist": [float(x) for x in h[max(0, last - 2):last + 1]], "shrink": _shrink(h, last),
                             "sold": ex_m is not None}
                t["mkt"] = {"index": float(iv[last]), "ma": float(ima[last]), "reached": hit is not None,
                            "sold": ex_k is not None}
                t["long"] = bool(a != "0050" and t["days"] > WARN_DAYS)
            trades.append(t)
    open_ = {}
    for t in trades:
        if t.get("open"):
            open_.setdefault(t["asset"], []).append(t)
    s = sig.iloc[-1]
    return {"date": dates[-1], "rsi": float(s["rsi"]), "lower": float(s["lower"]),
            "index": float(s["index"]), "ma20": float(ima[-1]), "cond": bool(s["cond"]), "new": bool(s["new"]),
            "prev_cond": bool(sig["cond"].iloc[-2]) if len(sig) > 1 else False,
            "trades": trades, "open": open_, "skipped": skipped,
            "skipped_today": [x["asset"] for x in skipped if x["date"] == dates[-1]]}


def stats(trades: list[dict], cost_etf: float, cost_stk: float) -> dict:
    """已完全出場批次（兩半平均、扣成本）的統計，另列持有中批數；回測與上線後分開。"""
    out = {}
    for label, sel in (("回測", lambda t: not t["live"]), ("上線後", lambda t: t["live"])):
        rs = [t["ret"] - (cost_etf if t["asset"] == "0050" else cost_stk) for t in trades if "ret" in t and sel(t)]
        out[label] = {"n": len(rs), "win": float(np.mean([r > 0 for r in rs])) if rs else None,
                      "avg": float(np.mean(rs)) if rs else None,
                      "open": sum(1 for t in trades if t.get("open") and sel(t))}
    return out
