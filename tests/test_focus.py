"""方案 B 最值得關注前三：地位優先、同級比營收強度、未評估的列出來。"""
from __future__ import annotations

import json

import pytest

from src import config, focus, report

PICKS = [
    {"code": "1111", "name": "甲", "rev_yoy": 0.10, "yoy_3m": 0.10, "yoy_accel": 0.0, "ret": 0.01},
    {"code": "2222", "name": "乙", "rev_yoy": 0.90, "yoy_3m": 0.80, "yoy_accel": 0.3, "ret": -0.02},
    {"code": "3333", "name": "丙", "rev_yoy": 0.50, "yoy_3m": 0.40, "yoy_accel": 0.1, "ret": 0.03},
    {"code": "4444", "name": "丁", "rev_yoy": 2.00, "yoy_3m": 1.50, "yoy_accel": 0.9, "ret": 0.05},
    {"code": "5555", "name": "戊", "rev_yoy": 0.30, "yoy_3m": 0.20, "yoy_accel": 0.2, "ret": 0.00},
]
TAGS = {
    "1111": {"tech": True, "leader": True, "theme": "a", "position": "x", "reviewed": "2026-12-08"},
    "2222": {"tech": True, "leader": False, "theme": "b", "position": "y", "reviewed": "2026-12-08"},
    "3333": {"tech": True, "leader": True, "theme": "c", "position": "z", "reviewed": "2026-12-08"},
    "4444": {"tech": False, "leader": False, "theme": "d", "position": "w", "reviewed": "2026-12-08"},
}


def test_tier_first_then_revenue_strength():
    fc = focus.pick(PICKS, TAGS)
    # 兩項都符合的 3333、1111 先（3333 營收較強），再來只符合一項的 2222；4444 營收最強但都不符合 → 不入選
    assert [x["code"] for x in fc["top"]] == ["3333", "1111", "2222"]
    assert [x["code"] for x in fc["unrated"]] == ["5555"]
    st = focus.strength(PICKS)
    assert st["4444"] == pytest.approx(100) and st["1111"] == pytest.approx(20)


def test_fewer_than_three_eligible():
    tags = {k: dict(v, tech=False, leader=False) for k, v in TAGS.items()}
    tags["2222"]["leader"] = True
    fc = focus.pick(PICKS, tags)
    assert [x["code"] for x in fc["top"]] == ["2222"]


def test_missing_metrics_fall_back():
    picks = [{k: v for k, v in p.items() if k not in ("yoy_3m", "yoy_accel")} for p in PICKS]
    st = focus.strength(picks)
    assert st["4444"] == pytest.approx(100) and st["1111"] == pytest.approx(20)


def test_page_block(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "focus_tags.json").write_text(json.dumps({"_說明": "x", **TAGS}), "utf-8")
    h = report._focus_html(PICKS)
    assert "最值得關注前三" in h and "1. 3333 丙" in h and "尚未評估技術與產業地位：5555 戊" in h
    assert "沒有經過回測" in h and "NaN" not in h and "<table" not in h
    # 沒有標記檔也不會出錯
    (tmp_path / "focus_tags.json").unlink()
    h = report._focus_html(PICKS)
    assert "尚未評估" in h


def test_current_tags_file_is_valid():
    tags = focus.load_tags()
    assert tags and all({"tech", "leader", "theme", "position", "reviewed"} <= set(v) for v in tags.values())
