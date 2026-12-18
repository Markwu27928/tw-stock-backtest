"""個股查詢頁（docs/stock.html）：輸入代號或名稱，在瀏覽器裡畫走勢、布林通道、支撐壓力與跌破／突破點。

GitHub Pages 是靜態網站，所以這裡只負責把資料寫成小檔案，計算都在瀏覽器做：
- docs/px/YYYY-MM.json：該月每個交易日、每檔上市股票／ETF 的收盤價（只保留最近 MONTHS 個月；
  每天只會改到當月那一個檔，避免 repo 越來越大）
- docs/px/meta.json：月份清單、名稱、近期除權息（還原權息用）、個股合併回測的歷史比例
由 run_daily（17:20 後、證交所資料完整時）呼叫。
"""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd

from . import config, store

MONTHS = 13                 # 一年新高要 240 個交易日以上
CODE = re.compile(r"^[0-9]{4,6}[A-Z]?$")


def _dir():
    d = config.DOCS_DIR / "px"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_if_changed(p, text: str) -> bool:
    if p.exists() and p.read_text("utf-8") == text:
        return False
    p.write_text(text, "utf-8")
    return True


def _num(v):
    if v is None or pd.isna(v):
        return None
    v = float(v)
    return int(v) if v.is_integer() else round(v, 2)


def write_data(today: date | None = None) -> dict:
    files = sorted(store._p("price").glob("*/*.csv.gz"))
    if not files:
        return {}
    last = pd.Timestamp(files[-1].name[:8])
    first_month = (last.to_period("M") - (MONTHS - 1)).strftime("%Y-%m")
    keep = [f for f in files if f"{f.name[:4]}-{f.name[4:6]}" >= first_month]
    parts = []
    for f in keep:
        df = pd.read_csv(f, dtype={"code": str})
        df["date"] = f"{f.name[:4]}-{f.name[4:6]}-{f.name[6:8]}"
        parts.append(df[df["code"].str.match(CODE)][["date", "code", "name", "close"]])
    px = pd.concat(parts, ignore_index=True)
    names = px.sort_values("date").groupby("code")["name"].last().to_dict()
    months = sorted({d[:7] for d in px["date"]})
    d = _dir()
    changed = []
    for m in months:
        sub = px[px["date"].str.startswith(m)]
        wide = sub.pivot_table(index="date", columns="code", values="close").sort_index()
        body = {"d": list(wide.index), "c": {c: [_num(v) for v in wide[c].values] for c in wide.columns}}
        if _write_if_changed(d / f"{m}.json", json.dumps(body, ensure_ascii=False, separators=(",", ":"))):
            changed.append(m)
    for p in d.glob("????-??.json"):             # 太舊的月份刪掉
        if p.stem not in months:
            p.unlink()
    div = store.load_dividends()
    div = div[div["date"] >= pd.Timestamp(first_month + "-01")]
    sp = config.DATA_DIR / "market" / "stock_alert_stats.json"
    meta = {"updated": months and px["date"].max(), "months": months, "names": names,
            "div": [[r.date.strftime("%Y-%m-%d"), r.code, _num(r.before), _num(r.ref)] for r in div.itertuples()],
            "stats": json.loads(sp.read_text("utf-8")) if sp.exists() else None}
    _write_if_changed(d / "meta.json", json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    return {"months": months, "changed": changed, "codes": len(names)}


def write_page() -> None:
    from .report import CSS
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (config.DOCS_DIR / "stock.html").write_text(PAGE.replace("/*CSS*/", CSS), "utf-8")


def write(today: date | None = None) -> dict:
    info = write_data(today)
    write_page()
    return info


PAGE = r"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow">
<title>個股查詢</title><style>/*CSS*/
.srch{display:flex;gap:8px;margin:10px 0}.srch input{flex:1;min-width:0;font:inherit;padding:8px 10px;border:1px solid var(--border);
border-radius:8px;background:var(--surface-1);color:var(--text-primary)}.srch button{font:inherit;padding:8px 14px;border:0;border-radius:8px;
background:var(--series-1);color:#fff}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--text-secondary);margin:6px 0}
.legend .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.big{font-size:22px;font-weight:600;margin:2px 0}.warn{color:var(--series-2);font-weight:600}
.tbl td,.tbl th{font-size:13px;padding:6px 3px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}.chips a{font-size:13px;border:1px solid var(--border);border-radius:12px;
padding:2px 9px;color:var(--text-secondary);text-decoration:none}
</style></head>
<body><div class="viz-root"><main>
<h1>個股查詢</h1>
<div class="sub"><a href="today.html">今日盤勢 →</a>・<a href="index.html">回測報告 →</a>・<span class="up">紅＝漲</span> <span class="down">綠＝跌</span></div>
<section class="card">
<form class="srch" id="f"><input id="q" list="names" placeholder="輸入代號或名稱，例如 2330 或 台積電" autocomplete="off" inputmode="search">
<button>查詢</button></form><datalist id="names"></datalist>
<div class="chips" id="chips"></div>
<div id="out"><p class="note">資料載入中…</p></div>
</section>
<p class="note">價位為明天起的警戒值（含今天收盤），「再跌／再漲 10%」為觸發後 10 個交易日內的歷史比例。資料：證交所每日收盤（每個交易日約 17:20 後更新，上市股票與 ETF）。以還原權息後收盤判斷，除息不會誤判成跌破。
支撐＝前 60／120 日最低收盤、壓力＝前 20／60 日最高收盤與一年新高。歷史比例為 2017 年起每年成交值前 150 大個股合併回測，
「第一天跌破／突破」後 10 個交易日內收盤曾再跌／再漲 10% 的比例。這是風險警戒，不是買賣訊號；僅供研究，不構成投資建議。</p>
</main></div>
<script>
const $=s=>document.querySelector(s);
let META=null;const CACHE={};
const fmt=(v,d=2)=>v==null||!isFinite(v)?'—':v.toLocaleString('zh-TW',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=(v,d=1)=>v==null||!isFinite(v)?'—':(v>0?'+':'')+(v*100).toFixed(d)+'%';
const cls=v=>v>0?'up':v<0?'down':'';
const rate=v=>v==null?'—':Math.round(v*100)+'%';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function j(u){const r=await fetch(u,{cache:'no-cache'});if(!r.ok)throw new Error(u+' '+r.status);return r.json()}
async function month(m){if(!CACHE[m])CACHE[m]=j('px/'+m+'.json');return CACHE[m]}
function resolve(q){q=q.trim();if(!q)return null;const n=META.names;const up=q.toUpperCase();
 if(n[up])return up;const m=q.match(/^([0-9]{4,6}[A-Z]?)/i);if(m&&n[m[1].toUpperCase()])return m[1].toUpperCase();
 const ex=Object.keys(n).find(c=>n[c]===q);if(ex)return ex;const part=Object.keys(n).find(c=>n[c].includes(q));return part||null}
async function series(code){
 const ms=await Promise.all(META.months.map(month));const d=[],c=[];
 for(const m of ms){const a=m.c[code];if(!a)continue;m.d.forEach((x,i)=>{if(a[i]!=null){d.push(x);c.push(a[i])}})}
 // 還原權息：除權息當天報酬乘上 除權息前收盤／參考價；單日跌超過 50% 視為分割
 const f={};for(const [dt,cd,b,r] of META.div)if(cd===code&&b>0&&r>0)f[dt]=b/r;
 const tri=[1];for(let i=1;i<c.length;i++){let r=c[i]/c[i-1]*(f[d[i]]||1)-1;if(r<-0.5)r=0;tri.push(tri[i-1]*(1+r))}
 const k=c[c.length-1]/tri[tri.length-1];return {d,raw:c,a:tri.map(x=>x*k)}}
const EPS=1e-9;
function prior(a,i,n,side){if(i<n)return null;let v=side<0?Infinity:-Infinity;for(let k=i-n;k<i;k++)v=side<0?Math.min(v,a[k]):Math.max(v,a[k]);return v}
function broke(a,i,n,side){const p=prior(a,i,n,side);return p!=null&&(side<0?a[i]<p*(1-EPS):a[i]>p*(1+EPS))}
const LV=[['s60','60 日低點',60,-1],['s120','120 日低點',120,-1],['r20','20 日高點',20,1],['r60','60 日高點',60,1],['r240','一年新高',240,1]];
function boll(a,i){if(i<19)return null;let s=0;for(let k=i-19;k<=i;k++)s+=a[k];const m=s/20;let v=0;for(let k=i-19;k<=i;k++)v+=(a[k]-m)**2;const sd=Math.sqrt(v/19);return {m,up:m+2*sd,dn:m-2*sd,bw:4*sd/m}}
function chart(S){
 const a=S.a,n=Math.min(120,a.length),s0=a.length-n,W=360,L=50,R=6,T=8,H1=190,GAP=14,H2=56,B=18;
 const rows=[];for(let i=s0;i<a.length;i++){const b=boll(a,i);rows.push({c:a[i],sup:prior(a,i,60,-1),res:prior(a,i,20,1),b,bs:broke(a,i,60,-1),br:broke(a,i,20,1)})}
 const vals=rows.flatMap(r=>[r.c,r.sup,r.res,r.b&&r.b.up,r.b&&r.b.dn]).filter(v=>v!=null&&isFinite(v));
 let lo=Math.min(...vals),hi=Math.max(...vals);const pad=(hi-lo)*0.05||1;lo-=pad;hi+=pad;
 const X=i=>L+(W-L-R)*i/Math.max(n-1,1),Y=v=>T+(H1-T)*(1-(v-lo)/(hi-lo));
 const bws=rows.map(r=>r.b?r.b.bw:null),bmax=Math.max(...bws.filter(v=>v!=null))*1.15||1,top2=T+H1+GAP,Y2=v=>top2+H2*(1-v/bmax);
 const path=(arr,step)=>{let d='',pen=false,prev=0;arr.forEach((v,i)=>{if(v==null||!isFinite(v)){pen=false;return}const y=Y(v);
  d+=pen?(step?`L${X(i).toFixed(1)} ${prev.toFixed(1)}L${X(i).toFixed(1)} ${y.toFixed(1)}`:`L${X(i).toFixed(1)} ${y.toFixed(1)}`):`M${X(i).toFixed(1)} ${y.toFixed(1)}`;pen=true;prev=y});return d};
 let g='';for(let k=0;k<5;k++){const v=lo+(hi-lo)*k/4;g+=`<line x1="${L}" x2="${W-R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--grid)"/><text x="${L-4}" y="${(Y(v)+3).toFixed(1)}" text-anchor="end" font-size="9" fill="var(--text-muted)">${fmt(v,v<100?1:0)}</text>`}
 const ok=rows.map((r,i)=>r.b?i:-1).filter(i=>i>=0);
 if(ok.length)g+=`<polygon points="${ok.map(i=>X(i).toFixed(1)+','+Y(rows[i].b.up).toFixed(1)).join(' ')} ${ok.slice().reverse().map(i=>X(i).toFixed(1)+','+Y(rows[i].b.dn).toFixed(1)).join(' ')}" fill="var(--series-1)" fill-opacity="0.10"/>`;
 g+=`<path d="${path(rows.map(r=>r.b&&r.b.m))}" fill="none" stroke="var(--series-1)" stroke-width="1" stroke-opacity="0.6"/>`;
 g+=`<path d="${path(rows.map(r=>r.res),1)}" fill="none" stroke="var(--up)" stroke-width="1.2" stroke-dasharray="4 3"/>`;
 g+=`<path d="${path(rows.map(r=>r.sup),1)}" fill="none" stroke="var(--down)" stroke-width="1.2" stroke-dasharray="4 3"/>`;
 g+=`<path d="${path(rows.map(r=>r.c))}" fill="none" stroke="var(--text-primary)" stroke-width="1.8" stroke-linejoin="round"/>`;
 rows.forEach((r,i)=>{const x=X(i),y=Y(r.c);
  if(r.bs)g+=`<path d="M${(x-4).toFixed(1)} ${(y+6).toFixed(1)}L${(x+4).toFixed(1)} ${(y+6).toFixed(1)}L${x.toFixed(1)} ${(y+12).toFixed(1)}Z" fill="var(--down)"/>`;
  if(r.br)g+=`<path d="M${(x-4).toFixed(1)} ${(y-6).toFixed(1)}L${(x+4).toFixed(1)} ${(y-6).toFixed(1)}L${x.toFixed(1)} ${(y-12).toFixed(1)}Z" fill="var(--up)"/>`});
 let d2='',pen=false;bws.forEach((v,i)=>{if(v==null){pen=false;return}d2+=(pen?'L':'M')+X(i).toFixed(1)+' '+Y2(v).toFixed(1);pen=true});
 g+=`<line x1="${L}" x2="${W-R}" y1="${top2+H2}" y2="${top2+H2}" stroke="var(--grid)"/><path d="${d2}" fill="none" stroke="var(--series-2)" stroke-width="1.5"/>`;
 const lb=bws[bws.length-1];if(lb!=null)g+=`<text x="${W-R}" y="${(Y2(lb)-4).toFixed(1)}" text-anchor="end" font-size="9" fill="var(--series-2)">帶寬 ${(lb*100).toFixed(1)}%</text>`;
 g+=`<text x="${L-4}" y="${top2+10}" text-anchor="end" font-size="9" fill="var(--text-muted)">帶寬</text>`;
 const Ht=top2+H2+B;[0,Math.floor(n/2),n-1].forEach(i=>{g+=`<text x="${X(i).toFixed(1)}" y="${Ht-5}" text-anchor="${i==0?'start':i==n-1?'end':'middle'}" font-size="9" fill="var(--text-muted)">${S.d[s0+i].slice(5)}</text>`});
 return `<div class="legend"><span><span class="sw" style="background:var(--text-primary)"></span>收盤（還原權息）</span><span><span class="sw" style="background:var(--series-1);opacity:.35"></span>布林通道</span><span><span class="sw" style="background:var(--down)"></span>支撐（60 日低點）▼跌破</span><span><span class="sw" style="background:var(--up)"></span>壓力（20 日高點）▲突破</span><span><span class="sw" style="background:var(--series-2)"></span>布林帶寬</span></div><svg viewBox="0 0 ${W} ${Ht}" role="img" aria-label="近 ${n} 日收盤、布林通道、支撐壓力與跌破突破點" style="display:block;width:100%;height:auto">${g}</svg>`}
async function show(code){
 const out=$('#out');const name=META.names[code]||'';out.innerHTML='<p class="note">載入中…</p>';
 const S=await series(code);const a=S.a,i=a.length-1;
 if(a.length<130){out.innerHTML=`<p class="note">${esc(code)} ${esc(name)} 的資料不足 130 個交易日，無法判斷。</p>`;return}
 history.replaceState(null,'','?code='+encodeURIComponent(code));document.title=code+' '+name+'・個股查詢';
 const chg=S.raw[i]/S.raw[i-1]*1-1, chgA=a[i]/a[i-1]-1;
 const lv={};for(const [k,nm,n,side] of LV){if(i<n)continue;const p=prior(a,i,n,side);let nx=side<0?Infinity:-Infinity;for(let q=i-n+1;q<=i;q++)nx=side<0?Math.min(nx,a[q]):Math.max(nx,a[q]);lv[k]={nm,side,p,br:broke(a,i,n,side),nx,dist:nx/a[i]-1}}
 const st=META.stats||{};const danger=['s120','s60'].filter(k=>lv[k]&&lv[k].br),bo=['r240','r60','r20'].filter(k=>lv[k]&&lv[k].br);
 let head='';if(danger.length){const k=danger[0];head=`<p class="warn">▼ 收盤跌破${lv[k].nm}（${fmt(lv[k].p)}）：歷史上個股之後 10 天內再跌 10% 約 ${rate(st[k]&&st[k].crash)}（平常 ${rate(st.base&&st.base.crash)}），再漲 10% 約 ${rate(st[k]&&st[k].boom)}</p>`}
 else if(bo.length){const k=bo[0];head=`<p class="up"><b>▲ 收盤突破${lv[k].nm}（${fmt(lv[k].p)}）</b>：歷史上之後 10 天內再漲 10% 約 ${rate(st[k]&&st[k].boom)}（平常 ${rate(st.base&&st.base.boom)}），再跌 10% 約 ${rate(st[k]&&st[k].crash)}</p>`}
 else head=`<p class="sub">今天沒有跌破支撐或突破壓力。</p>`;
 const b=boll(a,i);
 const rows=LV.filter(([k])=>lv[k]).map(([k])=>{const x=lv[k];return `<tr><td>${x.side<0?'支撐':'壓力'}・${x.nm}</td><td>${fmt(x.nx)}<br><span class="${cls(x.dist)}">${pct(x.dist)}</span>${x.br?(x.side<0?' <span class="warn">今天跌破</span>':' <span class="up">今天突破</span>'):''}</td><td>${rate(st[k]&&st[k].crash)}</td><td>${rate(st[k]&&st[k].boom)}</td></tr>`}).join('');
 out.innerHTML=`<p class="big">${esc(code)} ${esc(name)}</p>
 <p class="sub">${S.d[i]} 收盤 <b class="${cls(chgA)}">${fmt(S.raw[i])}　${pct(chgA,2)}</b>${b?`・布林帶寬 ${(b.bw*100).toFixed(1)}%（上軌 ${fmt(b.up)}／下軌 ${fmt(b.dn)}）`:''}</p>
 ${head}${chart(S)}
 <div class="scroll"><table class="tbl"><tr><th>警戒值</th><th>價位</th><th>再跌10%</th><th>再漲10%</th></tr>${rows}
 <tr><td>平常日子</td><td>—</td><td>${rate(st.base&&st.base.crash)}</td><td>${rate(st.base&&st.base.boom)}</td></tr></table></div>`}
async function go(q){const code=resolve(q);if(!code){$('#out').innerHTML=`<p class="note">找不到「${esc(q)}」，請輸入上市股票或 ETF 的代號或名稱。</p>`;return}
 $('#q').value=code+' '+(META.names[code]||'');try{await show(code)}catch(e){$('#out').innerHTML='<p class="note">資料載入失敗，請稍後再試。</p>'}}
(async()=>{try{META=await j('px/meta.json')}catch(e){$('#out').innerHTML='<p class="note">資料載入失敗，請稍後再試。</p>';return}
 $('#names').innerHTML=Object.entries(META.names).map(([c,n])=>`<option value="${esc(c)} ${esc(n)}">`).join('');
 $('#chips').innerHTML=['0050','2330','2317','2454'].filter(c=>META.names[c]).map(c=>`<a href="?code=${c}">${c} ${esc(META.names[c])}</a>`).join('');
 $('#f').addEventListener('submit',e=>{e.preventDefault();go($('#q').value)});
 $('#q').addEventListener('change',()=>{if(resolve($('#q').value))go($('#q').value)});
 const c=new URLSearchParams(location.search).get('code');
 if(c)go(c);else $('#out').innerHTML=`<p class="note">資料更新到 ${esc(META.updated)}。輸入代號或名稱後按「查詢」。</p>`})();
</script></body></html>"""
