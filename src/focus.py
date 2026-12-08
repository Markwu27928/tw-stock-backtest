"""方案 B「最值得關注前三」：從本月 B 清單裡，先看技術與產業地位，再比營收強度。

- 技術與產業地位是人工評估（data/focus_tags.json）：
    tech＝主要產品屬於目前最新的技術；leader＝在自己的領域是龍頭（全球或台灣前二）
    兩者都是 → 2 分；只有一項 → 1 分；都不是 → 0 分；清單裡沒有 → 尚未評估
- 營收強度：在這 10 檔裡，最新月營收年增、近 3 個月營收年增、年增率加速三項的排名平均（0～100）
- 排序：先比地位分數，同分再比營收強度；只從 1 分以上挑，最多 3 檔

這個篩選沒有經過回測（今天的技術評估無法公平套回過去），只是「值得關注」，不代表報酬會比較好。
"""
from __future__ import annotations

import json

import pandas as pd

from . import config

TOP = 3
METRICS = {"rev_yoy": "最新月營收年增", "yoy_3m": "近 3 個月營收年增", "yoy_accel": "年增率加速"}
TIER_TEXT = {2: "新技術＋龍頭", 1: "只符合一項", 0: "都不符合"}


def load_tags() -> dict:
    p = config.DATA_DIR / "focus_tags.json"
    if not p.exists():
        return {}
    return {k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def strength(picks: list[dict]) -> dict[str, float]:
    """營收強度：清單內各項營收指標的百分位排名平均（0～100）；缺的指標略過。"""
    df = pd.DataFrame(picks).set_index("code")
    cols = [c for c in METRICS if c in df.columns and df[c].notna().any()]
    if not cols:
        return {c: None for c in df.index}
    r = df[cols].rank(pct=True).mean(axis=1) * 100
    return {c: (None if pd.isna(v) else float(v)) for c, v in r.items()}


def pick(picks: list[dict], tags: dict | None = None) -> dict:
    tags = load_tags() if tags is None else tags
    if not picks:
        return {"top": [], "rated": [], "unrated": []}
    st = strength(picks)
    rated, unrated = [], []
    for p in picks:
        t = tags.get(p["code"])
        if t is None:
            unrated.append({"code": p["code"], "name": p.get("name", "")})
            continue
        tier = int(bool(t.get("tech"))) + int(bool(t.get("leader")))
        rated.append({**p, "tier": tier, "strength": st.get(p["code"]), "theme": t.get("theme", ""),
                      "position": t.get("position", ""), "reviewed": t.get("reviewed", "")})
    rated.sort(key=lambda x: (-x["tier"], -(x["strength"] if x["strength"] is not None else -1)))
    top = [x for x in rated if x["tier"] >= 1][:TOP]
    return {"top": top, "rated": rated, "unrated": unrated, "metrics": [m for m in METRICS if any(m in p for p in picks)]}
