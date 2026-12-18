"""產生 docs/today.html：今日盤勢與預測紀錄。

版面原則（手機為主）：
- 最上方「今日重點」一眼看完：大盤、兩個預測與結果、規則有沒有買賣訊號、要留意的事
- 每個區塊只放結論，細節收進「展開」
- 不用寬表格，規則部位改成每檔一張小卡
"""
from __future__ import annotations

import html
import json
from datetime import date

from . import config
from . import rule_rebound as RR
from .mkt_models import NAMES
from .report import CSS, _pct, _sign_cls

WD = "一二三四五六日"
NAMES_RULE = {"0050": "元大台灣50", "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "1717": "長興"}
LOW_ACC = 0.6          # 同幅度命中率低於這個值：接近擲硬幣

EXTRA_CSS = """
.big{font-size:22px;font-weight:700;margin:4px 0}
h3{font-size:14px;margin:12px 0 4px;color:var(--text-secondary)}
.kv{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}
.chip{border:1px solid var(--border);border-radius:999px;padding:2px 9px;font-size:12.5px;white-space:nowrap}
.warn{color:var(--series-2);font-weight:600}
.pt{list-style:none;padding:0;margin:0}
.pt li{padding:7px 0;border-bottom:1px solid var(--grid);font-size:14.5px}
.pt li:last-child{border-bottom:0}
.st{display:inline-block;padding:1px 10px;border-radius:999px;font-weight:700;border:2px solid currentColor;margin-right:6px}
.st-bull{color:var(--up)}.st-bear{color:var(--down)}.st-neu{color:var(--text-muted)}
.mv p{margin:6px 0;overflow-wrap:anywhere}.mv b.k{color:var(--text-secondary);font-weight:600}
.pt b.k{display:inline-block;min-width:4.6em;color:var(--text-secondary);font-weight:500}
.asset{padding:9px 0;border-top:1px solid var(--grid)}
.asset .h{display:flex;justify-content:space-between;gap:8px;font-weight:600}
.asset .l{font-size:13px;color:var(--text-secondary);margin-top:2px}
.lot{margin:6px 0 0 10px;padding-left:8px;border-left:3px solid var(--grid)}
.lot .h{font-weight:500;font-size:14px}
.asset .l.warn{color:var(--series-2);font-weight:600}
tr.hl td{background:var(--grid)}
.stk{border-top:1px solid var(--grid);padding:6px 0}.stk summary{margin:0;cursor:pointer}
.stk .tag{font-size:12px;border:1px solid var(--grid);border-radius:8px;padding:1px 6px;margin-right:4px;color:var(--text-muted)}
details>summary{margin-top:8px}
"""


def _days() -> list[dict]:
    d = config.DATA_DIR / "market" / "days"
    if not d.exists():
        return []
    out = []
    for f in sorted(d.glob("*.json")):
        try:
            out.append(json.loads(f.read_text("utf-8")))
        except ValueError:
            continue
    return out


def _meta() -> dict:
    p = config.DATA_DIR / "market" / "meta.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


def _n(x, d=2):
    return "—" if x is None else f"{x:,.{d}f}"


def _arrow(up):
    if up is None:
        return "—"
    return "<span class='up'>▲ 漲</span>" if up else "<span class='down'>▼ 跌</span>"


def _hit(p: dict) -> str:
    if p.get("hit") is None:
        return "待收盤"
    return "<b class='ok'>✓ 命中</b>" if p["hit"] else "✗ 未中"


def _rerun(p: dict) -> str:
    return f"（{p['rerun_at']} 重新計算）" if p.get("rerun_at") else ""


def live_record(days: list[dict], key: str) -> dict:
    hits = [d[key]["hit"] for d in days if (d.get(key) or {}).get("hit") is not None]
    last20 = hits[-20:]
    return {"n": len(hits), "acc": sum(hits) / len(hits) if hits else None,
            "n20": len(last20), "acc20": sum(last20) / len(last20) if last20 else None}


def _stats_table(stats: dict, chosen: str | None) -> str:
    if not stats:
        return "<p class='note'>回測資料尚未建立。</p>"
    rows = "".join(
        f"<tr><td>{NAMES.get(m, m)}{' ✓' if m == chosen else ''}</td><td>{_pct(v.get('acc'))}</td>"
        f"<td>{_pct(v.get('acc_250'))}</td></tr>" for m, v in stats.items())
    return ("<div class='scroll'><table><tr><th>方法</th><th>回測命中率</th><th>近 250 天</th></tr>"
            f"{rows}</table></div><p class='note'>✓＝目前採用（回測命中率最高；平手時用較簡單的方法）。"
            "2019 年起逐月滾動，只用過去資料訓練。</p>")


def _conf(p: dict) -> str:
    """一句話的信心：同幅度命中率；過低時警告。"""
    acc = p.get("bucket_acc")
    if acc is None:
        return f"收漲機率 {_pct(p.get('prob_up'), 0)}" if p.get("prob_up") is not None else ""
    s = f"同幅度命中率 {_pct(acc, 0)}"
    return f"<span class='warn'>{s}，接近擲硬幣</span>" if acc < LOW_ACC else s


def _prob_detail(p: dict) -> str:
    kind, prob, n = p.get("prob_kind"), p.get("prob_up"), p.get("prob_n")
    if kind == "history" and prob is not None and p.get("bucket"):
        what = {"night_ret": "台指期夜盤", "r_at": "09:40 當下"}.get(p.get("bucket_feat"), "訊號")
        return (f"<p class='sub'>{what}漲跌 {_pct(p.get('bucket_value'), 2, True)}（幅度{p['bucket']}）："
                f"歷史上同方向、同幅度的 {n:,} 天中收漲 {_pct(prob, 0)}；這個幅度下的命中率 "
                f"{_pct(p.get('bucket_acc'), 0)}（{p.get('bucket_n', 0):,} 天）。</p>")
    if kind == "model" and prob is not None:
        return f"<p class='sub'>模型估計收漲機率 {_pct(prob, 0)}。</p>"
    return ""


# ---------------------------------------------------------------- 各區塊
def _late(p: dict) -> str:
    return (f"<p class='note'>排程延遲到 {html.escape(str(p.get('made_at')))} 才執行，已超過 {html.escape(str(p.get('limit')))}，"
            "為了不用到之後的行情，今天不產生這項預測。</p>")


def _preopen_html(p: dict, meta: dict) -> str:
    if not p:
        return "<p class='note'>尚未產生（每個交易日約 08:20）。</p>"
    if p.get("status") == "late":
        return _late(p)
    if p.get("status") == "no_model":
        return "<p class='note'>預測模型的歷史資料還在建立中，今天沒有開盤前預測。</p>"
    if p.get("status") != "ok":
        return "<p class='note'>今天沒有開盤前預測（可能休市，或期貨夜盤資料尚未公布）。</p>"
    x = p["inputs"]
    chip = lambda name, v: f"<span class='chip'>{name} <span class='{_sign_cls(v)}'>{_pct(v, 2, True)}</span></span>"
    return (f"<p class='big'>{_arrow(p['pred_up'])}</p>"
            f"<p class='sub'>{_conf(p)}・結果：{_hit(p)}</p>"
            f"<div class='kv'>{chip('夜盤', x.get('night_ret'))}{chip('S&amp;P', x.get('spx'))}"
            f"{chip('費半', x.get('sox'))}{chip('台積電 ADR', x.get('tsm'))}</div>"
            "<details><summary>依據與回測</summary>"
            f"<p class='sub'>{p['made_at']} 產生{_rerun(p)}・方法：{html.escape(p['method_name'])}</p>"
            f"{_prob_detail(p)}"
            f"{_stats_table(p.get('stats') or (meta.get('preopen') or {}).get('stats'), p.get('method'))}</details>")


def _intraday_html(p: dict) -> str:
    if not p:
        return "<p class='note'>尚未產生（每個交易日約 09:40）。</p>"
    if p.get("status") == "late":
        return _late(p)
    if p.get("status") == "no_model":
        return "<p class='note'>預測模型的歷史資料還在建立中，今天沒有盤中預測。</p>"
    if p.get("status") != "ok":
        return "<p class='note'>今天沒有盤中預測（可能休市）。</p>"
    bt = p.get("close_backtest") or {}
    rng = ""
    if p.get("in_range") is not None:
        rng = "，收盤在區間內" if p["in_range"] else "，<span class='warn'>收盤超出區間</span>"
    return (f"<p class='big'>{_arrow(p['pred_up'])}</p>"
            f"<p class='sub'>{_conf(p)}・結果：{_hit(p)}{rng}</p>"
            f"<p class='sub'>09:40 指數 {_n(p['index'], 0)}（{_pct(p['index'] / p['prev'] - 1, 2, True)}）・"
            f"收盤預估 <b>{_n(p['close_mid'], 0)}</b>（80% 區間 {_n(p['close_lo'], 0)}～{_n(p['close_hi'], 0)}）</p>"
            "<details><summary>依據與回測</summary>"
            f"<p class='sub'>{p['made_at']} 產生{_rerun(p)}（報價 {html.escape(str(p.get('quote_time', '')))}）・"
            f"方法：{html.escape(p['method_name'])}</p>{_prob_detail(p)}"
            f"{_stats_table(p.get('stats'), p.get('method'))}"
            f"<p class='note'>收盤區間回測：實際收盤落在 80% 區間內 {_pct(bt.get('coverage_80'), 0)}，"
            f"平均誤差 {_pct(bt.get('mae'), 2)}。</p></details>")


def _rows(lst, val="chg", amt=False):
    out = []
    for r in lst or []:
        v = r.get(val)
        cell = f"{v / 1e8:+,.1f} 億" if amt else _pct(v, 1, True)
        out.append(f"<tr><td>{html.escape(str(r['code']))} {html.escape(str(r.get('name', '')))}</td>"
                   f"<td class='{_sign_cls(v)}'>{cell}</td></tr>")
    return "".join(out)


def _close_html(c: dict) -> str:
    if not c:
        return "<p class='note'>尚未產生（每個交易日約 13:45）。</p>"
    if c.get("status") != "ok":
        return "<p class='note'>今天休市。</p>"
    b = c.get("breadth") or {}
    out = (f"<p class='big'><span class='{_sign_cls(c['chg'])}'>{_n(c['index'])}　{_pct(c['chg'], 2, True)}</span></p>"
           f"<p class='sub'>{c.get('made_at', '')} 整理{_rerun(c)}"
           + (f"・成交 {c['value'] / 1e8:,.0f} 億" if c.get("value") else "") + "</p>")
    if b:
        out += (f"<p class='sub'>上漲 <span class='up'>{b['up']}</span>（漲停 {b['limit_up']}）・"
                f"下跌 <span class='down'>{b['down']}</span>（跌停 {b['limit_down']}）・持平 {b['flat']}</p>")
    sec = c.get("sectors") or []
    if sec:
        sc = lambda s: f"<span class='chip'>{html.escape(s['name'])} <span class='{_sign_cls(s['pct'])}'>{_pct(s['pct'], 1, True)}</span></span>"
        out += (f"<div class='kv'>最強 {''.join(sc(s) for s in sec[:3])}</div>"
                f"<div class='kv'>最弱 {''.join(sc(s) for s in sec[-3:][::-1])}</div>")
    more = ""
    if c.get("top_gainers"):
        more += ("<h3>漲幅前五（成交 1 億以上）</h3><div class='scroll'><table>" + _rows(c["top_gainers"]) + "</table></div>"
                 "<h3>跌幅前五</h3><div class='scroll'><table>" + _rows(c["top_losers"]) + "</table></div>"
                 "<h3>成交金額前五</h3><div class='scroll'><table>" + _rows(c["top_value"]) + "</table></div>")
    if sec:
        more += ("<h3>全部類股</h3><div class='scroll'><table>"
                 + "".join(f"<tr><td>{html.escape(s['name'])}</td><td class='{_sign_cls(s['pct'])}'>{_pct(s['pct'], 2, True)}</td></tr>" for s in sec)
                 + "</table></div>")
    if more:
        out += f"<details><summary>漲跌幅、成交金額前五與全部類股</summary>{more}</details>"
    return out


def _flows_html(f: dict) -> str:
    if not f:
        return "<p class='note'>三大法人資料約 15:00 後公布，每個交易日約 17:20 整理。</p>"
    a = f["amount"]
    chips = "".join(f"<span class='chip'>{n} <span class='{_sign_cls(a.get(k))}'>{(a.get(k) or 0) / 1e8:+,.1f} 億</span></span>"
                    for k, n in (("foreign", "外資"), ("trust", "投信"), ("dealer", "自營"), ("total", "合計"))
                    if a.get(k) is not None)
    more = ""
    for key, n in (("foreign", "外資"), ("trust", "投信")):
        if f.get(key + "_buy"):
            more += (f"<h3>{n}買超前五</h3><div class='scroll'><table>{_rows(f[key + '_buy'], key + '_amt', True)}</table></div>"
                     f"<h3>{n}賣超前五</h3><div class='scroll'><table>{_rows(f[key + '_sell'], key + '_amt', True)}</table></div>")
    if more:
        more = (f"<details><summary>外資、投信買賣超前五</summary>{more}"
                "<p class='note'>個股金額＝買賣超股數 × 收盤價，為估計值。</p></details>")
    return f"<div class='kv'>{chips}</div>{more}"


# ---------------------------------------------------------------- 技術面看法
STANCE_CLS = {"偏多": "st-bull", "偏空": "st-bear", "中性": "st-neu"}


def _view_body(v: dict, full: bool = True) -> str:
    chip = f"<span class='st {STANCE_CLS.get(v['stance'], 'st-neu')}'>{html.escape(v['stance'])}</span>"
    items = "、".join(f"{html.escape(a)} {b:+d}" for a, b in v.get("score_items") or []) or "無加減分項目"
    head = f"<p>{chip}<b>{html.escape(v['headline'])}</b></p>"
    paras = v.get("paras") or {}
    order = ["技術面", "量能", "法人籌碼", "市場廣度", "基本面"]
    detail = "".join(f"<p><b class='k'>{k}</b>　{html.escape(paras.get(k, ''))}</p>" for k in order if paras.get(k))
    see = f"<p><b class='k'>看法</b>　{html.escape(paras.get('看法', ''))}</p>"
    score = f"<p class='note'>綜合分數 {v['score']:+d}（{items}；≥ +3 偏多、≤ -3 偏空）</p>"
    if not full:
        return head + see + f"<details><summary>完整說明</summary>{detail}{score}</details>"
    return head + see + f"<details><summary>完整說明與分數</summary>{detail}{score}</details>"


def _maview_html(days: list[dict], today: dict) -> str:
    from . import ma_view
    views = [d for d in days if d.get("ma_view")]
    if not views:
        return "<p class='note'>尚未產生（每個交易日收盤後約 13:50 產生，17:20 法人金額公布後會再更新）。</p>"
    last = views[-1]
    v = last["ma_view"]
    stale = last["date"] != today.get("date")
    note = (f"<p class='note'>今天的看法收盤後才會產生，以下是 {last['date'][5:]} 的看法。</p>" if stale else
            "<p class='note'>三大法人金額尚未公布，17:20 後會補上並更新。</p>" if v.get("flows_pending") else "")
    chart = ""
    try:
        p = config.DATA_DIR / "market" / "intraday.csv"
        if p.exists():
            import pandas as pd
            df = pd.read_csv(p, dtype={"date": str})
            idx = pd.Series(df["close"].values, index=df["date"].values, dtype=float)
            if v["date"] not in idx.index:
                idx.loc[v["date"]] = v["close"]
            chart = ma_view.chart_svg(idx.sort_index(), v["date"])
    except Exception:  # noqa: BLE001  圖畫不出來不影響文字
        chart = ""
    past = [d for d in views[:-1][-29:] if d.get("ma_view")]
    older = ""
    if past:
        older = ("<details><summary>過去 4 週的看法（" + str(len(past)) + " 則）</summary>"
                 + "".join(f"<details><summary>{d['date'][5:]}　<span class='st {STANCE_CLS.get(d['ma_view']['stance'], 'st-neu')}'>"
                           f"{html.escape(d['ma_view']['stance'])}</span> {_pct(d['ma_view']['pct'], 2, True)}</summary>"
                           f"{_view_body(d['ma_view'], False)}</details>" for d in reversed(past)) + "</details>")
    return (f"<div class='mv'>{note}{_view_body(v)}{chart}{older}"
            f"<p class='note'>{html.escape(ma_view.DISCLAIMER)}</p></div>")


# ---------------------------------------------------------------- 超跌反彈規則
def rule_lots(r: dict) -> list[dict]:
    """紀錄裡所有還沒完全出場的批次（舊版紀錄的格式不同，略過）。"""
    out = []
    for v in ((r or {}).get("open") or {}).values():
        if isinstance(v, list):
            out += [t for t in v if isinstance(t, dict) and "mkt" in t]
    return out


def _sold(e: dict) -> str:
    return f"已賣（{e.get('date', '')[5:]}，{_pct(e.get('ret'), 1, True)}）"


def _macd_state(t: dict) -> str:
    if t["macd"]["sold"]:
        return _sold(t.get("macd_exit") or {})
    h, k = t["macd"]["hist"], t["macd"].get("shrink", 0)
    if t["now_ret"] < RR.TARGET:
        return f"未達 3%（目前 {_pct(t['now_ret'], 1, True)}）"
    s = f"已達 3%，等 MACD 連 2 天縮小（目前柱狀體 {h[-1]:+.2f}、縮小 {k} 天）"
    return f"<span class='warn'>{s}</span>" if k >= 1 else s


def _mkt_state(t: dict) -> str:
    m = t["mkt"]
    if m["sold"]:
        return _sold(t.get("mkt_exit") or {})
    if not m["reached"]:
        return "未達 3%"
    s = f"大盤在 20 日線上，續抱中，跌破 {_n(m['ma'], 0)} 就賣"
    return f"<span class='warn'>{s}</span>" if m["index"] / m["ma"] - 1 < 0.01 else s


def _watch(t: dict, long: bool = True) -> list[str]:
    """要留意的出場條件：差一點就觸發的（舊版紀錄回傳空）；long＝是否包含持有超過 60 天的提醒。"""
    if "mkt" not in t:
        return []
    out, m, k = [], t["mkt"], t["macd"]
    name = f"{t['asset']} {NAMES_RULE.get(t['asset'], '')}（{t['entry_date'][5:]} 批）"
    if not m["sold"] and m["reached"] and m["index"] / m["ma"] - 1 < 0.01:
        out.append(f"{name} 大盤只比 20 日線高 {_pct(m['index'] / m['ma'] - 1, 1)}，跌破就賣大盤半")
    if not k["sold"] and t["now_ret"] >= RR.TARGET and k.get("shrink", 0) >= 1:
        out.append(f"{name} MACD 柱狀體再縮 1 天就賣一半")
    if long and t.get("long"):
        out.append(f"{name} 已持有 {t['days']} 個交易日（超過 {RR.WARN_DAYS} 天）")
    return out


def _lot_html(t: dict) -> str:
    long = (f"<div class='l warn'>已持有 {t['days']} 個交易日（超過 {RR.WARN_DAYS} 天）</div>" if t.get("long")
            else f"<div class='l'>已持有 {t['days']} 個交易日</div>")
    return (f"<div class='lot'><div class='h'><span>{t['entry_date'][5:]} 進場 {_n(t['entry_price'])}"
            f"（現價 {_n(t['now_price'])}）</span>"
            f"<span class='{_sign_cls(t['now_ret'])}'>{_pct(t['now_ret'], 1, True)}</span></div>"
            f"<div class='l'>MACD 半：{_macd_state(t)}</div>"
            f"<div class='l'>大盤半：{_mkt_state(t)}</div>{long}</div>")


def _rule_html(day: dict) -> str:
    r = day.get("rule") or day.get("midday") or {}
    if not r:
        return "<p class='note'>尚未產生（每個交易日約 12:40，收盤後再確認）。</p>"
    if r.get("status") == "late":
        return _late(r) + "<p class='note'>收盤後會正式確認。</p>"
    if r.get("status") == "closed":
        return "<p class='note'>今天休市。</p>"
    when = "收盤確認" if r.get("final") else f"{r.get('made_at')} 盤中暫定，收盤後會再確認"
    if r["new"]:
        head = "<p class='big up'>⚠️ 出現買進訊號：每個標的買一批</p>"
    elif r["cond"]:
        head = "<p class='big'>條件仍成立（只在新出現那天買進）</p>"
    else:
        head = "<p class='big'>沒有買進訊號</p>"
    out = (head + f"<p class='sub'>{when}・RSI {r['rsi']:.1f}（&lt; 30）・指數 {_n(r['index'], 0)}"
           f"／下軌 {_n(r['lower'], 0)}{'（已碰到）' if r['index'] <= r['lower'] else ''}"
           + (f"・20 日線 {_n(r['ma20'], 0)}" if r.get("ma20") else "") + "</p>")
    for a in r.get("skipped_today") or []:
        out += f"<p class='sub warn'>{a} {NAMES_RULE.get(a, '')}：已滿 {RR.MAX_LOTS} 批，略過</p>"
    lots = rule_lots(r)
    if lots:
        out += "<h3>規則推算的持有批次（每批分兩半出場）</h3>"
        for a in RR.ASSETS:
            ls = [t for t in lots if t["asset"] == a]
            if ls:
                out += (f"<div class='asset'><div class='h'><span>{a} {NAMES_RULE.get(a, '')}</span>"
                        f"<span class='sub'>{len(ls)} 批</span></div>" + "".join(_lot_html(t) for t in ls) + "</div>")
    elif r.get("version"):
        out += "<p class='sub'>目前沒有持有批次。</p>"
    else:
        out += "<p class='sub'>這筆紀錄是舊版規則產生的，下次執行會改用新版。</p>"
    rec = [t for t in r.get("recent") or [] if "mkt_exit" in t]
    st = r.get("stats") or {}
    bt, lv = st.get("回測") or {}, st.get("上線後") or {}
    trs = "".join(f"<tr><td>{t['entry_date']}{' ★' if t.get('live') else ''}</td><td>{t['asset']}</td>"
                  f"<td class='{_sign_cls(t['ret'])}'>{_pct(t['ret'], 1, True)}</td><td>{t['days']}</td></tr>"
                  for t in reversed(rec))
    out += ("<details><summary>最近出場與規則說明</summary>"
            + (f"<div class='scroll'><table><tr><th>進場日</th><th>標的</th><th>報酬</th><th>天數</th></tr>{trs}</table></div>" if trs else "")
            + f"<p class='note'>回測（2016 起）已完全出場 {bt.get('n', 0)} 批，勝率 {_pct(bt.get('win'), 0)}，"
            f"每批 {_pct(bt.get('avg'), 2, True)}（兩半平均、已扣成本），另有 {bt.get('open', 0)} 批持有中；"
            f"上線後已完全出場 {lv.get('n', 0)} 批" + (f"，勝率 {_pct(lv.get('win'), 0)}，每批 {_pct(lv.get('avg'), 2, True)}" if lv.get("n") else "")
            + f"，持有中 {lv.get('open', 0)} 批。★＝上線後。</p>"
            "<p class='note'>進場：加權指數 RSI &lt; 30 且碰到布林下軌，條件新出現那天每個標的買一批（持有中也照買，"
            "每個標的最多同時 3 批）。每批分兩半出場，報酬以該批進場價計算："
            "MACD 半＝報酬達 +3% 且 MACD 柱狀體連續 2 天縮小；"
            "大盤半＝第一次達 +3% 那天若加權指數在 20 日線以下就賣，否則續抱到加權指數跌破 20 日線。"
            "沒有時間上限，個股持有超過 60 個交易日只提醒。報酬用還原權息價計算。"
            "部位是依規則推算，不是你實際的持股；訊號後大盤仍可能再跌 15% 以上。</p></details>")
    return out


def rule_sold_today(r: dict, today: str) -> list[str]:
    """今天觸發賣出的半批：持有中與已完全出場的都算。"""
    names = (("macd_exit", "MACD 半"), ("mkt_exit", "大盤半"))
    out = []
    for t in rule_lots(r) + [t for t in (r or {}).get("recent") or [] if "mkt_exit" in t]:
        for k, n in names:
            if (t.get(k) or {}).get("date") == today:
                out.append(f"{t['asset']} {NAMES_RULE.get(t['asset'], '')}（{t['entry_date'][5:]} 批）{n}")
    return out


# ---------------------------------------------------------------- 今日重點
def _ev_res(r: dict | None) -> str:
    if not r:
        return "待揭曉"
    return (f"{r['date'][5:]} 收 {_n(r['close'], 0)}・預測值{'達標 ✓' if r['mid_hit'] else '未達標 ✗'}・"
            f"保守目標{'達標 ✓' if r['safe_hit'] else '未達標 ✗'}")


def _evening_html(days: list[dict]) -> str:
    from . import evening as EV
    evs = [d for d in days if (d.get("evening") or {}).get("status") == "ok"]
    if not evs:
        return "<p class='note'>尚未產生（每個交易日 18:00）。</p>"
    last = evs[-1]
    ev = last["evening"]
    parts = [f"<p class='sub'>{last['date']} 收盤 {_n(ev['base'], 0)} 為基準・{ev['made_at']} 產生{_rerun(ev)}</p>"]
    for k, fc in ev["f"].items():
        bt = (ev.get("bt") or {}).get(k) or {}
        lv = EV.live_stats(days, int(k))
        live = (f"上線 {lv['n']} 次：預測值達標 {_pct(lv['mid_rate'], 0)}、保守目標達標 {_pct(lv['safe_rate'], 0)}"
                if lv["n"] else "上線後尚無揭曉紀錄")
        parts.append(
            f"<div class='lot'><div class='h'>{k} 個交易日後（預計 {fc['target'][5:]}，遇休市順延）</div>"
            f"<p class='big'>{_n(fc['mid'], 0)}</p>"
            f"<p class='sub'>預測值：當天收盤 ≥ {_n(fc['mid'], 0)} 即達標（{_pct(fc['mid'] / fc['base'] - 1, 2, True)}；"
            f"回測達標 {_pct(bt.get('mid_rate'), 0)}）<br>"
            f"保守目標：≥ {_n(fc['safe'], 0)}（{_pct(fc['safe'] / fc['base'] - 1, 2, True)}；回測達標 {_pct(bt.get('safe_rate'), 0)}）<br>"
            f"80% 區間 {_n(fc['lo'], 0)}～{_n(fc['hi'], 0)}（回測涵蓋 {_pct(bt.get('in_range'), 0)}）</p>"
            f"<p class='sub'>結果：{_ev_res(fc.get('result'))}・{live}</p></div>")
    rows = []
    for d in reversed(evs[-15:]):
        fc = d["evening"]["f"].get("2")
        if not fc:
            continue
        r = fc.get("result")
        rows.append(f"<tr><td>{d['date'][5:]}</td><td>{_n(fc['mid'], 0)}</td><td>{_n(fc['safe'], 0)}</td>"
                    f"<td>{_n(r['close'], 0) if r else '—'}</td>"
                    f"<td>{('✓' if r['mid_hit'] else '✗') + ' / ' + ('✓' if r['safe_hit'] else '✗') if r else '待揭曉'}</td></tr>")
    parts.append("<details><summary>兩天後預測紀錄</summary><div class='scroll'><table>"
                 "<tr><th>預測日</th><th>預測值</th><th>保守</th><th>實際</th><th>達標</th></tr>"
                 + "".join(rows) + "</table></div></details>")
    parts.append("<p class='note'>方法：以最近 20 天波動推估 h 個交易日後的收盤分布；預測值取中位數（約一半機會達標），"
                 "保守目標約 8 成機會達標。驗證顯示 18:00 能取得的資料都猜不贏「一律猜漲」，所以這裡只給點位與區間，不判斷漲跌方向。</p>")
    return "".join(parts)


def _rate(x) -> str:
    return "—" if x is None else f"{x * 100:.0f}%"


def _alert_line(a: dict) -> str:
    """今日重點／通知用的一行。"""
    lv, st = a["levels"], a["stats"]
    if a.get("danger"):
        k = "s120" if lv["s120"]["broke"] else "s60"
        return (f"<span class='warn'>⚠️ 收盤跌破{lv[k]['name']}（{_n(lv[k]['prior'], 0)}），進入高波動區："
                f"10 天內再跌 5% 機率約 {_rate(st[k]['crash'])}，急彈 5% 機率約 {_rate(st[k]['boom'])}</span>")
    if a.get("breakout"):
        k = "r60" if lv["r60"]["broke"] else "r20"
        return (f"收盤突破{lv[k]['name']}（{_n(lv[k]['prior'], 0)}）：崩跌風險降到約 {_rate(st[k]['crash'])}，"
                f"偏多但不代表暴漲（暴漲機率約 {_rate(st[k]['boom'])}）")
    s, r = lv["s60"], lv["r20"]
    zone = "・<span class='warn'>近 10 天內曾跌破支撐，仍屬高波動區</span>" if a.get("zone") else ""
    return (f"支撐 {_n(s['next'], 0)}（{_pct(s['dist'], 1, True)}）・壓力 {_n(r['next'], 0)}（{_pct(r['dist'], 1, True)}）{zone}")


REFS = """<details><summary>原理與出處</summary><ul class='pt'>
<li><b class='k'>布林通道與帶寬</b>John Bollinger，《Bollinger on Bollinger Bands》（2001）：通道＝20 日均線 ± 2 倍標準差；帶寬（BandWidth）＝通道寬度÷中線；「擠壓」（帶寬降到半年低點）之後常出現波動擴大。</li>
<li><b class='k'>支撐與壓力</b>Edwards &amp; Magee，《Technical Analysis of Stock Trends》（1948）：前波低點形成支撐、高點形成壓力，跌破／突破後角色互換。</li>
<li><b class='k'>前 N 日高低點突破</b>Richard Donchian 的通道突破法；海龜交易法以 20／55 日高點突破進場，見 Curtis Faith，《Way of the Turtle》（2007）。</li>
<li><b class='k'>為什麼跌破後兩邊都容易大動</b>波動群聚：Mandelbrot（1963）指出大變動之後常跟著大變動；Engle（1982）以 ARCH 模型描述，2003 年獲諾貝爾經濟學獎。</li>
<li><b class='k'>學術檢驗</b>Brock、Lakonishok、LeBaron（1992，Journal of Finance）檢驗均線與區間突破規則；Osler（2000，紐約聯準銀行）研究支撐壓力點位；Lo、Mamaysky、Wang（2000，Journal of Finance）〈Foundations of Technical Analysis〉。本頁數字以加權指數自行回測，不直接引用這些研究的結論。</li>
</ul></details>"""


def _bw_html(b: dict | None) -> str:
    if not b:
        return ""
    st = b["stats"]
    cur = st[b["bucket"]]
    ex = lambda x: "—" if x["exp"] is None else f"{x['exp']:.2f} 倍"
    rows = []
    for i, x in enumerate(st):
        now = i == b["bucket"]
        rows.append(f"<tr{' class=hl' if now else ''}><td>{x['name']}{' ◀ 現在' if now else ''}</td>"
                    f"<td>{_rate(x['crash'])}</td><td>{_rate(x['boom'])}</td><td>{ex(x)}</td></tr>")
    rows = "".join(rows)
    return (f"<p class='sub'><b>布林帶寬 {b['value'] * 100:.1f}%</b>（過去一年第 {b['pct'] * 100:.0f} 百分位；2017 年起全部日子的中位數 "
            f"{b['median'] * 100:.1f}%，最窄 10% 在 {b['q10'] * 100:.1f}% 以下、最寬 10% 在 {b['q90'] * 100:.1f}% 以上）"
            f"：屬「{cur['name']}」，歷史上之後 10 天再跌 5% 約 {_rate(cur['crash'])}、再漲 5% 約 {_rate(cur['boom'])}，"
            f"20 天後帶寬通常變成 {ex(cur)}。</p>"
            "<div class='scroll'><table><tr><th>帶寬位置</th><th>再跌 5%</th><th>再漲 5%</th><th>20 天後帶寬</th></tr>"
            + rows + "</table></div>")


def _alert_html(days: list[dict]) -> str:
    al = [d["alert"] for d in days if d.get("alert")]
    if not al:
        return "<p class='note'>尚未產生（每個交易日收盤整理時）。</p>"
    a = al[-1]
    lv, st = a["levels"], a["stats"]
    b = st["base"]
    rows = []
    for k in ("s60", "s120", "r20", "r60"):
        x, s = lv[k], st[k]
        kind = "支撐" if x["side"] < 0 else "壓力"
        state = ("<span class='warn'>今天跌破</span>" if x["broke"] and x["side"] < 0
                 else "<span class='up'>今天突破</span>" if x["broke"] else "")
        rows.append(f"<tr><td>{kind}・{x['name']}<br><span class='note'>{x['next_date'][5:]}・過去 {s['n']} 次</span></td>"
                    f"<td>{_n(x['next'], 0)}<br><span class='{_sign_cls(x['dist'])}'>{_pct(x['dist'], 1, True)}</span> {state}</td>"
                    f"<td>{_rate(s['crash'])}</td><td>{_rate(s['boom'])}</td></tr>")
    chart = ""
    try:
        from . import alert as AL
        p = config.DATA_DIR / "market" / "intraday.csv"
        if p.exists():
            import pandas as pd
            df = pd.read_csv(p, dtype={"date": str})
            idx = pd.Series(df["close"].values, index=df["date"].values, dtype=float)
            if a["date"] not in idx.index:
                idx.loc[a["date"]] = a["close"]
            chart = AL.chart_svg(idx.sort_index(), a["date"])
    except Exception:  # noqa: BLE001  圖畫不出來不影響文字
        chart = ""
    return (f"<p class='sub'>{a['date']} 收盤 {_n(a['close'], 0)}：{_alert_line(a)}</p>{chart}"
            "<div class='scroll'><table><tr><th>警戒值</th><th>點位</th><th>再跌 5%</th><th>再漲 5%</th></tr>" + "".join(rows)
            + f"<tr><td>平常日子</td><td>—</td><td>{_rate(b['crash'])}</td><td>{_rate(b['boom'])}</td></tr></table></div>"
            + _bw_html(a.get("bw"))
            + "<p class='note'>點位是明天起的警戒值（含今天收盤）。「再跌／再漲 5%」＝之後 10 個交易日內收盤曾比觸發當天低／高 5% 以上的歷史比例。以收盤價判斷：跌破前 60／120 日最低收盤、或突破前 20／60 日最高收盤。比例取 2017 年起「第一天跌破／突破」的日子，每天重算。跌破支撐代表波動放大（續跌與急彈的機率都變高），"
            "不是一定崩盤；突破壓力代表崩跌風險降低，不是一定暴漲。帶寬＝(上軌−下軌)÷中線，帶寬位置以過去一年的百分位分組。樣本少，請保守看待。</p>"
            + REFS)


def _stock_status(x: dict) -> str:
    from .stock_alert import NAME
    lv = x["levels"]
    if x.get("danger"):
        k = x["danger"][0]
        return f"<span class='warn'>▼ 跌破{NAME[k]}（{_n(lv[k]['prior'], 2)}）</span>"
    if x.get("breakout"):
        k = x["breakout"][0]
        return f"<span class='up'>▲ 突破{NAME[k]}（{_n(lv[k]['prior'], 2)}）</span>"
    return ""


def _stock_alert_line(sa: dict) -> str:
    hits = [f"{x['code']} {html.escape(x.get('name', ''))} {_stock_status(x)}" for x in sa["stocks"]
            if x.get("status") == "ok" and (x.get("danger") or x.get("breakout"))]
    return "；".join(hits)


def _stock_alert_html(days: list[dict]) -> str:
    from . import stock_alert as SA
    al = [d["stock_alert"] for d in days if d.get("stock_alert")]
    if not al:
        return "<p class='note'>尚未產生（每個交易日收盤整理時）。</p>"
    sa = al[-1]
    sp = SA.load_sparks()
    svg = sp.get("svg", {}) if sp.get("date") == sa["date"] else {}
    st = sa["stats"]
    ok = [x for x in sa["stocks"] if x.get("status") == "ok"]

    def near(x):
        d = [abs(v["dist"]) for k, v in x["levels"].items() if k in ("s60", "r20")]
        return min(d) if d else 9

    ok.sort(key=lambda x: (0 if x.get("danger") else 1 if x.get("breakout") else 2, near(x)))
    items = []
    for x in ok:
        lv = x["levels"]
        s60, r20 = lv.get("s60"), lv.get("r20")
        lvl = "・".join(t for t in (
            f"支撐 {_n(s60['next'], 2)}（<span class='down'>{_pct(s60['dist'], 1, True)}</span>）" if s60 else "",
            f"壓力 {_n(r20['next'], 2)}（<span class='up'>{_pct(r20['dist'], 1, True)}</span>）" if r20 else "") if t)
        flag = x.get("danger") or x.get("breakout")
        short = ("<span class='note'>撐 " + (_pct(s60["dist"], 1, True) if s60 else "—") + "・壓 "
                 + (_pct(r20["dist"], 1, True) if r20 else "—") + "</span>")
        tags = "".join(f"<span class='tag'>{html.escape(t)}</span>" for t in x["tags"])
        items.append(
            f"<details class='stk'{' open' if flag else ''}><summary><b>{x['code']} {html.escape(x.get('name', ''))}</b> "
            f"<span class='{_sign_cls(x['chg'])}'>{_n(x['close'], 2)} {_pct(x['chg'], 1, True)}</span> {_stock_status(x) or short}</summary>"
            f"<p class='sub'>{lvl}</p><p class='sub'>{tags}<a href='stock.html?code={x['code']}'>完整圖表 →</a></p>"
            f"{svg.get(x['code'], '')}</details>")
    miss = [x["code"] for x in sa["stocks"] if x.get("status") != "ok"]
    rows = "".join(
        f"<tr><td>{nm}</td><td>{_rate(st[k]['crash'])}</td><td>{_rate(st[k]['boom'])}</td><td>{st[k]['n']:,}</td></tr>"
        for k, nm in (("base", "平常日子"), ("s60", "跌破 60 日低點"), ("s120", "跌破 120 日低點"),
                      ("r20", "突破 20 日高點"), ("r60", "突破 60 日高點"), ("r240", "一年新高")))
    hits = _stock_alert_line(sa)
    return (f"<p class='sub'>{sa['date']} 收盤・{len(ok)} 檔・"
            + (f"今天觸發：{hits}" if hits else "今天沒有個股跌破支撐或突破壓力") + "</p>"
            + "".join(items)
            + (f"<p class='note'>沒有資料：{'、'.join(miss)}</p>" if miss else "")
            + "<div class='scroll'><table><tr><th>事件（個股合併）</th><th>再跌 10%</th><th>再漲 10%</th><th>次數</th></tr>"
            + rows + "</table></div>"
            "<p class='note'>以還原權息後收盤判斷（除息不會誤判成跌破）。支撐＝前 60 日最低收盤、壓力＝前 20 日最高收盤；"
            "比例為 2017 年起每年成交值前 150 大個股合併回測，「第一天跌破／突破」後 10 個交易日內收盤曾再跌／再漲 10% 的比例，每月重算。"
            "個股跌破支撐後再跌 10% 的機率約平常 2 倍，但 20 天後漲跌仍接近一半一半；這是風險警戒，不是買賣訊號。"
            "追蹤名單＝超跌反彈規則標的＋方案 B 最新 10 檔＋觀察名單（data/watchlist.json，公開）。</p>")


def _summary_html(day: dict) -> str:
    p, i, c = day.get("preopen") or {}, day.get("intraday") or {}, day.get("close") or {}
    r = day.get("rule") or day.get("midday") or {}
    f = day.get("flows") or {}
    li = []
    if c.get("status") == "ok":
        li.append(f"<b class='k'>收盤</b><span class='{_sign_cls(c['chg'])}'>{_n(c['index'], 0)}　{_pct(c['chg'], 2, True)}</span>")
    elif c.get("status") == "closed":
        li.append("<b class='k'>收盤</b>今天休市")
    if p.get("status") == "ok":
        li.append(f"<b class='k'>08:20</b>{_arrow(p['pred_up'])}・{_conf(p)}・{_hit(p)}")
    if i.get("status") == "ok":
        li.append(f"<b class='k'>09:40</b>{_arrow(i['pred_up'])}・預估 {_n(i['close_mid'], 0)}・{_hit(i)}")
    if r and r.get("status") not in ("closed", "late"):
        sig = "<span class='warn'>⚠️ 出現買進訊號</span>" if r.get("new") else "無買進訊號"
        sold = rule_sold_today(r, day.get("date", ""))
        li.append(f"<b class='k'>規則</b>{sig}" + (f"・<span class='warn'>今天賣出：{'、'.join(sold)}</span>" if sold else "・無賣出"))
        watch = [w for t in rule_lots(r) for w in _watch(t)]
        if watch:
            li.append(f"<b class='k'>留意</b>{'；'.join(watch)}")
    if day.get("alert"):
        li.append(f"<b class='k'>警戒</b>{_alert_line(day['alert'])}")
    if day.get("stock_alert"):
        h = _stock_alert_line(day["stock_alert"])
        if h:
            li.append(f"<b class='k'>個股</b>{h}")
    if f.get("amount"):
        a = f["amount"]
        li.append(f"<b class='k'>法人</b>外資 <span class='{_sign_cls(a.get('foreign'))}'>{(a.get('foreign') or 0) / 1e8:+,.0f} 億</span>・"
                  f"投信 <span class='{_sign_cls(a.get('trust'))}'>{(a.get('trust') or 0) / 1e8:+,.0f} 億</span>")
    ev = day.get("evening") or {}
    f2 = (ev.get("f") or {}).get("2")
    if ev.get("status") == "ok" and f2:
        li.append(f"<b class='k'>18:00</b>兩天後（{f2['target'][5:]}）預測 {_n(f2['mid'], 0)}・保守 {_n(f2['safe'], 0)}")
    if not li:
        return "<p class='note'>今天的資料尚未產生。</p>"
    return "<ul class='pt'>" + "".join(f"<li>{x}</li>" for x in li) + "</ul>"


def _history_html(days: list[dict]) -> str:
    rows = []
    for d in reversed(days[-30:]):
        p, i, c = d.get("preopen") or {}, d.get("intraday") or {}, d.get("close") or {}
        if c.get("status") == "closed" or (not p and not i and not c):
            continue
        hit = lambda x: "" if x.get("hit") is None else ("✓" if x["hit"] else "✗")
        rows.append(f"<tr><td>{d['date'][5:]}</td>"
                    f"<td>{_arrow(p.get('pred_up')) if p.get('status') == 'ok' else '—'} {hit(p)}</td>"
                    f"<td>{_arrow(i.get('pred_up')) if i.get('status') == 'ok' else '—'} {hit(i)}</td>"
                    f"<td class='{_sign_cls(c.get('chg'))}'>{_pct(c.get('chg'), 2, True) if c.get('status') == 'ok' else '—'}</td></tr>")
    return ("<div class='scroll'><table><tr><th>日期</th><th>08:20</th><th>09:40</th><th>實際</th></tr>"
            + "".join(rows) + "</table></div>")


def render() -> str:
    days = _days()
    meta = _meta()
    today = days[-1] if days else {}
    lp, li = live_record(days, "preopen"), live_record(days, "intraday")
    rec_html = (f"<p class='sub'>08:20：上線 {lp['n']} 天命中 {_pct(lp['acc'], 0)}（回測約 72%）<br>"
                f"09:40：上線 {li['n']} 天命中 {_pct(li['acc'], 0)}（回測約 81%）</p>")
    d = today.get("date", "")
    wd = f"（{WD[date.fromisoformat(d).weekday()]}）" if d else ""
    return f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow">
<title>今日盤勢</title><style>{CSS}{EXTRA_CSS}</style></head>
<body><div class="viz-root"><main>
<h1>今日盤勢 {d}{wd}</h1>
<div class="sub"><a href="index.html">回測報告 →</a>・<a href="stock.html">個股查詢 →</a>・<span class="up">紅＝漲</span> <span class="down">綠＝跌</span></div>
<section class="card"><h2>今日重點</h2>{_summary_html(today)}</section>
<section class="card"><h2>開盤前預測（08:20）</h2>{_preopen_html(today.get('preopen') or {}, meta)}</section>
<section class="card"><h2>盤中收盤預測（09:40）</h2>{_intraday_html(today.get('intraday') or {})}</section>
<section class="card"><h2>超跌反彈規則（12:40）</h2>{_rule_html(today)}</section>
<section class="card"><h2>收盤整理（13:45）</h2>{_close_html(today.get('close') or {})}</section>
<section class="card"><h2>支撐／壓力警戒（收盤後）</h2>{_alert_html(days)}</section>
<section class="card"><h2>個股支撐／壓力警戒（收盤後）</h2>{_stock_alert_html(days)}</section>
<section class="card"><h2>技術面看法（收盤後）</h2>{_maview_html(days, today)}</section>
<section class="card"><h2>三大法人（17:20）</h2>{_flows_html(today.get('flows') or {})}</section>
<section class="card"><h2>兩天後與 7 天後預測（18:00）</h2>{_evening_html(days)}</section>
<details class="card"><summary><h2 style="display:inline">預測紀錄</h2></summary>{rec_html}{_history_html(days)}</details>
<p class="note">預測只看大盤（加權指數）收盤相對前一日漲或跌，僅供研究，不構成投資建議。</p>
</main></div></body></html>"""


def write() -> None:
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (config.DOCS_DIR / "today.html").write_text(render(), "utf-8")
