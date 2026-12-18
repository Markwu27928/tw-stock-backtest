"""個股查詢頁：資料檔只保留最近幾個月、每天只改當月檔、頁面與 meta 齊全。"""
from __future__ import annotations

import json

import pandas as pd

from src import config, stock_page as SP


def _store(root, days):
    for i, d in enumerate(days):
        p = root / "price" / d.strftime("%Y") / f"{d.strftime('%Y%m%d')}.csv.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"code": ["2330", "0050", "00400A", "abc"], "name": ["台積電", "元大台灣50", "主動", "x"],
                      "close": [500 + i, 100.5, 10.0, 1.0], "volume": 1, "value": 1}).to_csv(p, index=False)


def test_write_data_and_page(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path / "docs")
    days = pd.bdate_range("2025-01-01", "2026-03-31")
    _store(tmp_path / "data", days)
    info = SP.write()
    assert len(info["months"]) == SP.MONTHS and info["months"][-1] == "2026-03"
    px = tmp_path / "docs" / "px"
    meta = json.loads((px / "meta.json").read_text("utf-8"))
    assert meta["names"]["2330"] == "台積電" and "abc" not in meta["names"] and "00400A" in meta["names"]
    m = json.loads((px / "2026-03.json").read_text("utf-8"))
    assert m["d"][0] == "2026-03-02" and m["c"]["2330"][-1] == 500 + len(days) - 1 and m["c"]["0050"][0] == 100.5
    assert not (px / "2025-01.json").exists()
    # 再跑一次：沒有新資料就不改任何月份
    assert SP.write()["changed"] == []
    html = (tmp_path / "docs" / "stock.html").read_text("utf-8")
    assert "個股查詢" in html and "px/meta.json" in html and "/*CSS*/" not in html
