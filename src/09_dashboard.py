"""D. Interactive analytics app: standalone offline HTML (Plotly.js inline), SaaS-style multi-page layout.

Pages: overview, trends, relationships, map, models (ML / forecast / clusters), data explorer.
Global filters (indicator, region, year + play), click-to-select up to 3 aimags, CSV export, state in the URL hash.
"""
import json
import math

import pandas as pd
from plotly.offline import get_plotlyjs

from config import DASH, DOCS, GEO_PATH, ISO_TO_AIMAG, PROCESSED, TAB


def svg_paths(width=900):
    """Project aimag polygons (lon/lat) to SVG path strings with a simple equirectangular scale."""
    gj = json.loads(GEO_PATH.read_text())
    k = math.cos(math.radians(47))
    rings = [(ISO_TO_AIMAG[f["properties"]["shapeISO"]], f["geometry"]) for f in gj["features"]]
    pts = [(x * k, y) for _, g in rings
           for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]])
           for ring in poly for x, y in ring]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    sc = width / (x1 - x0)
    out = {}
    for name, g in rings:
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        out[name] = "".join("M" + "L".join(f"{(x * k - x0) * sc:.1f},{(y1 - y) * sc:.1f}" for x, y in ring) + "Z"
                            for poly in polys for ring in poly)
    return out, width, round((y1 - y0) * sc)


def table(name, **kw):
    return pd.read_csv(TAB / name, encoding="utf-8-sig", **kw)


PATHS, MAP_W, MAP_H = svg_paths()

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
cl = table("t13_aimag_clusters.csv")[["aimag", "cluster"]]
df = df.merge(cl, on="aimag", how="left")
cols = ["aimag", "region", "year", "cluster", "population_th", "net_mig_rate", "in_mig_rate", "out_mig_rate",
        "pop_growth_pct", "unemployment_rate", "avg_wage", "wage_rel"]
data = df[cols].round(3).to_dict("records")

fc = table("t10_forecast_2025_2029.csv").rename(columns={"Unnamed: 0": "year"})
shap = table("t7_shap_importance.csv").rename(columns={"Unnamed: 0": "feature"})
catalog = pd.read_csv(DOCS / "data_catalog.csv", encoding="utf-8-sig")
RESULTS = {
    "reg": table("t5_panel_regression.csv").to_dict("records"),
    "wfy": table("t6b_ml_walkforward_by_year.csv").to_dict("records"),
    "wfs": table("t6c_ml_walkforward_summary.csv").fillna("").to_dict("records"),
    "shap": shap.sort_values("mean_abs_shap").to_dict("records"),
    "fcm": table("t9_forecast_metrics.csv").to_dict("records"),
    "fc": fc.to_dict("records"),
    "clusters": table("t12_cluster_profiles.csv").to_dict("records"),
    "members": table("t13_aimag_clusters.csv").round(3).to_dict("records"),
    "moran": table("t14_moran_global.csv").to_dict("records"),
    "catalog": catalog[["key", "table_code", "title", "sector", "unit", "time_range", "downloaded", "url"]].to_dict("records"),
}

INDICATORS = {
    "net_mig_rate": "Цэвэр шилжилт, ‰",
    "in_mig_rate": "Шилжин ирэгсэд, ‰",
    "out_mig_rate": "Шилжин явагсад, ‰",
    "pop_growth_pct": "Хүн амын өсөлт, %",
    "unemployment_rate": "Ажилгүйдлийн түвшин, %",
    "avg_wage": "Дундаж цалин, мянган ₮",
    "wage_rel": "Харьцангуй цалин (улсын дундаж = 1)",
    "population_th": "Хүн ам, мянган хүн",
}

TEMPLATE = r"""<!doctype html>
<html lang="mn"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Шилжилт Analytics</title>
<script>__PLOTLY__</script>
<style>
:root{--bg:#f5f6fa;--card:#fff;--ink:#101828;--ink2:#475467;--ink3:#98a2b3;--line:#eaecf0;--navy:#1e2761;--navy2:#2a357a;
 --blue:#2a78d6;--orange:#eb6834;--aqua:#1baf7a;--good:#148f63;--bad:#c2410c;--shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08)}
*{box-sizing:border-box} html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.app{display:grid;grid-template-columns:240px 1fr;min-height:100vh}
aside{background:var(--navy);color:#cfd6ff;padding:20px 14px;position:sticky;top:0;height:100vh;display:flex;flex-direction:column;gap:4px}
.brand{display:flex;align-items:center;gap:10px;color:#fff;font-weight:700;font-size:16px;padding:4px 8px 18px}
.brand .logo{width:32px;height:32px;border-radius:8px;background:var(--orange);display:grid;place-items:center;font-size:16px}
.brand small{display:block;font-weight:400;font-size:11px;color:#aab4ef}
.nav a{display:flex;align-items:center;gap:10px;padding:9px 10px;border-radius:8px;color:#cfd6ff;text-decoration:none;font-weight:500}
.nav a:hover{background:var(--navy2);color:#fff} .nav a.active{background:#fff;color:var(--navy)}
.nav svg{width:18px;height:18px;flex:none}
aside .foot{margin-top:auto;font-size:11px;color:#aab4ef;padding:8px}
main{min-width:0;display:flex;flex-direction:column}
.top{position:sticky;top:0;z-index:4;background:rgba(245,246,250,.92);backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:14px 28px 10px}
.titlebar{display:flex;align-items:baseline;justify-content:space-between;gap:16px;flex-wrap:wrap}
.titlebar h1{font-size:22px;margin:0} .titlebar p{margin:2px 0 0;color:var(--ink2)}
.filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:12px}
.field{display:flex;align-items:center;gap:6px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:2px 4px 2px 10px;box-shadow:var(--shadow)}
.field span{font-size:12px;color:var(--ink3);white-space:nowrap}
select,input,button{font:inherit;color:var(--ink)} select,input[type=search]{border:none;background:transparent;padding:6px 4px;outline:none}
button{cursor:pointer;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 12px;box-shadow:var(--shadow)}
button:hover{border-color:#cfd4dc} button.primary{background:var(--navy);color:#fff;border-color:var(--navy)}
button.icon{width:34px;padding:7px 0;text-align:center}
input[type=range]{accent-color:var(--navy);width:150px}
.yearval{font-weight:600;min-width:36px;text-align:center}
.selbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px;font-size:13px;color:var(--ink2);min-height:30px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 4px 3px 10px;border-radius:999px;background:#fff;border:1px solid var(--line)}
.chip i{width:10px;height:10px;border-radius:50%} .chip button{border:none;box-shadow:none;padding:0 6px;background:none;color:var(--ink2)}
.content{padding:20px 28px 32px}
.page{display:none} .page.active{display:block}
.grid{display:grid;gap:16px} .g2{grid-template-columns:repeat(auto-fit,minmax(440px,1fr))} .g3{grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
.g21{grid-template-columns:2fr 1fr} .span{grid-column:1/-1}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);padding:16px;min-width:0}
.card h3{margin:0 0 2px;font-size:15px} .card .sub{margin:0 0 10px;color:var(--ink2);font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:16px;margin-bottom:16px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
.kpi .l{font-size:12px;color:var(--ink2)} .kpi .v{font-size:24px;font-weight:700;margin:2px 0} .kpi .s{font-size:12px;color:var(--ink3)}
.insight .num{font-size:34px;font-weight:700;font-family:Cambria,Georgia,serif;line-height:1.1}
.insight .lab{font-weight:600;margin-top:6px} .insight .foot{font-size:12px;color:var(--ink2);margin-top:6px}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;color:#fff}
.ok{background:var(--good)} .no{background:var(--bad)}
.plot{height:380px} .plot.tall{height:460px} .plot.short{height:300px}
.mapwrap svg{width:100%;height:auto;display:block} .mapwrap path{stroke:#fff;stroke-width:1;cursor:pointer}
.mapwrap path:hover{stroke:#101828;stroke-width:2} .mapwrap path.sel{stroke:#101828;stroke-width:3}
.legend{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--ink2);margin-top:6px} .legend .bar{width:200px;height:10px;border-radius:3px}
#tip{position:fixed;pointer-events:none;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(16,24,40,.14);display:none;z-index:9}
table.t{width:100%;border-collapse:collapse;font-size:13px} .t th{text-align:left;color:var(--ink2);font-weight:600;border-bottom:1px solid var(--line);padding:8px;white-space:nowrap;cursor:pointer;user-select:none}
.t td{border-bottom:1px solid #f2f4f7;padding:7px 8px} .t tr:hover td{background:#f9fafb} .t .n{text-align:right;font-variant-numeric:tabular-nums}
.t .sig{color:var(--good);font-weight:700} .t .ns{color:var(--bad)}
.scroll{max-height:520px;overflow:auto}
.tabs{display:inline-flex;background:#eaecf5;border-radius:10px;padding:3px;margin-bottom:16px}
.tabs button{border:none;box-shadow:none;background:none;border-radius:8px;padding:7px 14px;color:var(--ink2);font-weight:600}
.tabs button.on{background:#fff;color:var(--navy);box-shadow:var(--shadow)}
.sub-page{display:none} .sub-page.on{display:block}
.list{display:flex;flex-direction:column;gap:6px;margin:0;padding:0;list-style:none} .list li{display:flex;justify-content:space-between;gap:8px}
.list b{font-variant-numeric:tabular-nums}
.muted{color:var(--ink2);font-size:13px}
.ins{margin:10px 0 0;padding:9px 12px;border-radius:8px;background:#f2f5fc;color:var(--ink);font-size:13px;line-height:1.45}
.ins b{color:var(--navy)} .hint{color:var(--ink3);font-size:12px}
.cluster{border-left:none} .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.cat{display:flex;flex-direction:column;gap:2px} .cat code{font-size:12px;color:var(--ink2)}
a{color:var(--blue)}
@media (max-width:900px){.app{grid-template-columns:1fr} aside{position:static;height:auto;flex-direction:row;flex-wrap:wrap;align-items:center;padding:10px}
 .brand{padding:4px 8px} .nav{display:flex;flex-wrap:wrap;gap:2px} aside .foot{display:none} .g21,.g2{grid-template-columns:1fr}
 .top,.content{padding-left:16px;padding-right:16px}}
</style></head><body>
<div class="app">
<aside>
 <div class="brand"><div class="logo">↗</div><div>Шилжилт Analytics<small>Аймгийн шилжилт · 2010–2024</small></div></div>
 <nav class="nav" id="nav"></nav>
 <div class="foot">Эх сурвалж: ҮСХ DataMart<br>Хил: geoBoundaries (ODbL)<br>Бие даалт · Big Data</div>
</aside>
<main>
 <div class="top">
  <div class="titlebar"><div><h1 id="ptitle"></h1><p id="psub"></p></div></div>
  <div class="filters" id="filters">
   <label class="field"><span>Үзүүлэлт</span><select id="ind"></select></label>
   <label class="field"><span>Бүс</span><select id="reg"><option value="all">Бүгд</option></select></label>
   <label class="field"><span>Аймаг</span><select id="add"><option value="">+ харьцуулах (≤3)</option></select></label>
   <div class="field"><span>Он</span><button class="icon" id="play" title="Онуудыг тоглуулах" aria-label="Тоглуулах">▶</button>
    <input id="yr" type="range" min="2010" max="2024" step="1" value="2024" aria-label="Он"><b class="yearval" id="yv"></b></div>
   <button class="primary" id="csv" title="Шүүсэн өгөгдлийг CSV-ээр татах">↓ CSV татах</button>
  </div>
  <div class="selbar" id="selbar"></div>
 </div>
 <div class="content">
  <div class="kpis" id="kpis"></div>

  <section class="page" data-page="overview">
   <div class="grid g3" id="insights" style="margin-bottom:16px"></div>
   <div class="grid g21">
    <div class="card"><h3 id="ov-map-t"></h3><p class="sub">Аймаг дээр дарж сонгоно · хулгана хүргэж утгыг харна</p><div class="mapwrap" id="ov-map"></div><div class="legend" id="ov-leg"></div><p class="ins" id="ov-map-i"></p></div>
    <div class="card"><h3 id="ov-rank-t"></h3><p class="sub">Багана дээр дарж сонгоно</p><div class="plot tall" id="ov-rank"></div><p class="ins" id="ov-rank-i"></p></div>
   </div>
  </section>

  <section class="page" data-page="trends">
   <div class="grid">
    <div class="card"><h3 id="tr-ts-t"></h3><p class="sub" id="tr-ts-s"></p><div class="plot tall" id="tr-ts"></div><p class="ins" id="tr-ts-i"></p></div>
    <div class="card"><h3 id="tr-cmp-t"></h3><p class="sub" id="tr-cmp-s"></p><div class="plot" id="tr-cmp"></div><p class="ins" id="tr-cmp-i"></p></div>
   </div>
  </section>

  <section class="page" data-page="relation">
   <div class="grid g2">
    <div class="card"><h3 id="rel-sc-t"></h3><p class="sub">Бөмбөлөг = хүн ам · өнгө = кластер · цэг дээр дарж сонгоно</p><div class="plot tall" id="rel-sc"></div><p class="ins" id="rel-sc-i"></p></div>
    <div class="card"><h3>Ирэх ба явах шилжилтийн задаргаа</h3><p class="sub">β харьцангуй цалин, онын тогтмол нөлөө, кластерласан SE</p><div class="plot tall" id="rel-dec"></div><p class="ins"><b>Олдвор:</b> цалингийн нөлөө бүхэлдээ <b>ирэх</b> шилжилтээр дамждаг; явах шилжилтэд ач холбогдолгүй. Өндөр цалин шинэ хүн татдаг ч нутгийн хүмүүсээ барьж чаддаггүй — үйлчилгээ, амьдралын чанар чухал.</p></div>
    <div class="card span"><h3>Регрессийн үр дүн</h3><p class="sub">Хамааран хувьсагч: цэвэр шилжилт ‰ (M6–M7: ирэх/явах ‰). Ногоон = p &lt; 0.05.</p><div id="rel-tab"></div><p class="ins"><b>Олдвор:</b> цалингийн коэффициент онын FE, өмнөх оны цалин, нийслэлгүй, 2017–2019-гүй бүх хувилбарт эерэг, ач холбогдолтой; аймгийн FE оруулахад алга болно → нөлөө нь аймгуудын <b>хоорондын</b> урт хугацааны ялгаа. Ажилгүйдэл бүх загварт ≈ 0.</p></div>
   </div>
  </section>

  <section class="page" data-page="map">
   <div class="grid g21">
    <div class="card"><h3 id="mp-t"></h3><p class="sub">Аймаг дээр дарж сонгоно · бүс шүүлтүүр бусдыг бүдгэрүүлнэ</p><div class="mapwrap" id="mp-map"></div><div class="legend" id="mp-leg"></div><p class="ins" id="mp-i"></p></div>
    <div class="grid" style="align-content:start">
     <div class="card"><h3>Хамгийн өндөр</h3><ul class="list" id="mp-top"></ul></div>
     <div class="card"><h3>Хамгийн бага</h3><ul class="list" id="mp-bot"></ul></div>
     <div class="card"><h3>Орон зайн автокорреляци</h3><p class="sub">Moran's I, queen contiguity, 9999 permutation</p><ul class="list" id="mp-moran"></ul></div>
    </div>
   </div>
  </section>

  <section class="page" data-page="models">
   <div class="tabs" id="mtabs"><button data-t="ml" class="on">A · Машин сургалт</button><button data-t="fc">B · Таамаглал</button><button data-t="cl">C · Кластер</button></div>
   <div class="sub-page on" data-t="ml"><div class="grid g2">
    <div class="card span"><h3>Walk-forward үнэлгээ: тест он бүрийн RMSE</h3><p class="sub">2018–2024 он бүрийг өмнөх бүх оноор сургаж таамагласан (бага нь сайн)</p><div class="plot" id="ml-wf"></div><p class="ins" id="ml-wf-i"></p></div>
    <div class="card"><h3>Загваруудын дүн</h3><p class="sub">Wilcoxon: загварын алдаа naive-аас бага эсэх</p><div id="ml-tab"></div></div>
    <div class="card"><h3>SHAP: хувьсагчийн ач холбогдол</h3><p class="sub">Random Forest · дундаж |SHAP|, ‰</p><div class="plot short" id="ml-shap"></div><p class="ins"><b>Олдвор:</b> өмнөх оны шилжилт ба цалингийн өсөлт таамагт хамгийн их нөлөөлдөг; ажилгүйдлийн нөлөө бага — H2 батлагдаагүйтэй нийцнэ.</p></div>
   </div></div>
   <div class="sub-page" data-t="fc"><div class="grid g21">
    <div class="card"><h3>Улаанбаатарын хүн ам: бодит ба 2025–2029 таамаг</h3><p class="sub">Holt (damped) · ARIMA 95% интервал · naive</p><div class="plot tall" id="fc-ch"></div><p class="ins" id="fc-i"></p></div>
    <div class="card"><h3>Holdout 2020–2024</h3><p class="sub">Таамаглалын алдаа, мянган хүн</p><div id="fc-tab"></div></div>
   </div></div>
   <div class="sub-page" data-t="cl"><div class="grid g3" id="cl-cards" style="margin-bottom:16px"></div>
    <div class="card"><h3>Аймгуудын кластер (2020–2024 оны дундаж)</h3><p class="sub">Харьцангуй цалин ба цэвэр шилжилт · цэг дээр дарж сонгоно</p><div class="plot tall" id="cl-sc"></div><p class="ins"><b>Олдвор:</b> уул уурхайн аймгууд (улбар шар) цалин өндөр ч хүн ам алдсаар — ирэх, явах урсгал хоёулаа их (ажиллах хүчний эргэлт). Хөдөөгийн 16 аймаг цалин хамгийн бага, алдагдал хамгийн их.</p></div>
   </div>
  </section>

  <section class="page" data-page="data">
   <div class="card" style="margin-bottom:16px"><div class="filters" style="margin-top:0">
     <label class="field"><span>Хайх</span><input type="search" id="q" placeholder="аймаг, бүс…"></label>
     <label class="field"><span>Он</span><select id="dyear"><option value="all">Бүх он</option></select></label>
     <span class="muted" id="dcount"></span></div>
    <div class="scroll" style="margin-top:12px"><table class="t" id="dtab"></table></div></div>
   <div class="card"><h3>Өгөгдлийн каталог</h3><p class="sub">ҮСХ DataMart, PXWeb API-аар татсан</p><div class="grid g2" id="catalog"></div></div>
  </section>
 </div>
</main>
</div>
<div id="tip"></div>
<script>
const D = __DATA__;
const IND = __IND__;
const R = __RESULTS__;
const PATHS = __PATHS__;
const MAP_W = __MAP_W__, MAP_H = __MAP_H__;
const CL = {1:'#2a78d6',2:'#eb6834',3:'#1baf7a'};
const SELC = ['#2a78d6','#eb6834','#1baf7a'];       // comparison colours, max 3
const YEARS = [...new Set(D.map(d=>d.year))].sort();
const AIMAGS = [...new Set(D.map(d=>d.aimag))].sort((a,b)=>a.localeCompare(b,'mn'));
const $ = id=>document.getElementById(id);
const ind=$('ind'), reg=$('reg'), yr=$('yr'), add=$('add'), play=$('play');
const ICON = {
 overview:'<path d="M3 13h8V3H3zm10 8h8V11h-8zM3 21h8v-6H3zm10-18v6h8V3z"/>',
 trends:'<path d="M3 17l6-6 4 4 8-8M15 7h6v6" fill="none" stroke="currentColor" stroke-width="2"/>',
 relation:'<circle cx="6" cy="16" r="2"/><circle cx="11" cy="11" r="2"/><circle cx="17" cy="7" r="2"/><circle cx="18" cy="15" r="2"/>',
 map:'<path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2zm0 2v12m6-10v12" fill="none" stroke="currentColor" stroke-width="2"/>',
 models:'<path d="M12 2l9 5v10l-9 5-9-5V7zm0 0v20M3 7l9 5 9-5" fill="none" stroke="currentColor" stroke-width="2"/>',
 data:'<path d="M4 6c0-2 16-2 16 0v12c0 2-16 2-16 0zm0 0c0 2 16 2 16 0M4 12c0 2 16 2 16 0" fill="none" stroke="currentColor" stroke-width="2"/>'};
const PAGES = {
 overview:['Тойм','Гол дүгнэлт, газрын зураг ба эрэмбэ'],
 trends:['Чиг хандлага','15 жилийн өөрчлөлт, сонгосон аймгуудын харьцуулалт'],
 relation:['Хамаарал','Цалин, ажилгүйдэл ба шилжилт — регрессийн үр дүн'],
 map:['Газрын зураг','Аймгийн хилтэй choropleth ба орон зайн шинжилгээ'],
 models:['Загварууд','A · машин сургалт, B · хугацааны цувааны таамаг, C · кластерчлал'],
 data:['Өгөгдөл','Нэгтгэсэн панел (330 мөр) ба өгөгдлийн каталог']};
$('nav').innerHTML = Object.entries(PAGES).map(([k,[t]])=>`<a href="#/${k}" data-p="${k}"><svg viewBox="0 0 24 24" fill="currentColor">${ICON[k]}</svg>${t}</a>`).join('');
Object.entries(IND).forEach(([k,v])=>ind.add(new Option(v,k)));
[...new Set(D.map(d=>d.region))].sort().forEach(r=>reg.add(new Option(r,r)));
AIMAGS.forEach(a=>add.add(new Option(a,a)));
YEARS.forEach(y=>$('dyear').add(new Option(y,y)));

let route='overview', SEL=[], mtab='ml', sortKey='aimag', sortDir=1;
const selColor = a => SELC[SEL.indexOf(a)];
function toggle(a){ if(!a||!AIMAGS.includes(a)) return; const i=SEL.indexOf(a);
  if(i>=0) SEL.splice(i,1); else { if(SEL.length>=3) SEL.shift(); SEL.push(a); } render(); }

const FONT={family:'-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif',color:'#475467',size:12};
const L = (x,y,extra={})=>({margin:{l:56,r:16,t:10,b:44},font:FONT,paper_bgcolor:'#fff',plot_bgcolor:'#fff',hovermode:'closest',
  xaxis:{title:x,gridcolor:'#f0f1f4',zeroline:false},yaxis:{title:y,gridcolor:'#f0f1f4',zerolinecolor:'#d0d5dd'},
  legend:{orientation:'h',y:-0.18},...extra});
const cfg={displayModeBar:false,responsive:true};
const fmt=v=>v==null||isNaN(v)?'–':(Math.abs(v)>=100?Number(v).toFixed(0):Number(v).toFixed(2));
const mean=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:NaN;
const pfmt=p=>p===''||p==null?'—':(p<0.001?'<0.001':Number(p).toFixed(3));
const ins=(id,html)=>{ const el=$(id); if(el) el.innerHTML='<b>Олдвор:</b> '+html; };
const corr=(x,y)=>{const n=x.length,mx=mean(x),my=mean(y); let a=0,b=0,c=0; for(let i=0;i<n;i++){a+=(x[i]-mx)*(y[i]-my);b+=(x[i]-mx)**2;c+=(y[i]-my)**2;} return a/Math.sqrt(b*c);};
const unit=k=>IND[k].split(', ').slice(1).join(', ')||'';
function plot(id,traces,layout,onClick){ const gd=$(id); Plotly.react(gd,traces,layout,cfg);
  if(onClick&&!gd._bound){ gd.on('plotly_click',onClick); gd._bound=true; } }

// ---------- state <-> URL ----------
function readHash(){
  const [path,qs]=decodeURIComponent(location.hash.slice(1)).split('?');
  const p=(path||'').replace(/^\//,''); if(PAGES[p]) route=p;
  const H=new URLSearchParams(qs||'');
  if(H.get('ind')&&IND[H.get('ind')]) ind.value=H.get('ind');
  if(H.get('region')) reg.value=H.get('region');
  if(H.get('year')) yr.value=H.get('year');
  if(H.has('sel')) SEL=H.get('sel').split(',').filter(a=>AIMAGS.includes(a)).slice(0,3);
}
function writeHash(){
  const H=new URLSearchParams({ind:ind.value,year:yr.value});
  if(reg.value!=='all') H.set('region',reg.value); if(SEL.length) H.set('sel',SEL.join(','));
  history.replaceState(null,'','#/'+route+'?'+H.toString());
}

// ---------- map ----------
function mapColor(k,y){
  const vals=D.filter(d=>d.year===y).map(d=>d[k]);
  const lo=Math.min(...vals), hi=Math.max(...vals), div=lo<0&&hi>0, m=Math.max(Math.abs(lo),Math.abs(hi));
  const mix=(a,b,t)=>'#'+[0,2,4].map(i=>Math.round(parseInt(a.substr(i+1,2),16)*(1-t)+parseInt(b.substr(i+1,2),16)*t).toString(16).padStart(2,'0')).join('');
  return {lo,hi,div,m,fn:v=>div?(v<0?mix('#f3f2ee','#c2410c',Math.min(1,-v/m)):mix('#f3f2ee','#1d4f91',Math.min(1,v/m))):mix('#eef4fc','#123a6b',(v-lo)/((hi-lo)||1))};
}
function drawMap(el,legEl,k,y,r){
  const c=mapColor(k,y), byA=Object.fromEntries(D.filter(d=>d.year===y).map(d=>[d.aimag,d]));
  const order=Object.keys(PATHS).sort((a,b)=>SEL.includes(a)-SEL.includes(b));
  $(el).innerHTML=`<svg viewBox="0 0 ${MAP_W} ${MAP_H}" role="img" aria-label="Аймгийн газрын зураг">`+order.map(a=>{
    const d=byA[a], on=r==='all'||(d&&d.region===r)||SEL.includes(a);
    return `<path d="${PATHS[a]}" data-a="${a}" class="${SEL.includes(a)?'sel':''}" fill="${d?c.fn(d[k]):'#ddd'}" opacity="${on?1:.25}"></path>`;}).join('')+'</svg>';
  $(legEl).innerHTML=`<span>${fmt(c.div?-c.m:c.lo)}</span><div class="bar" style="background:linear-gradient(90deg,${c.div?'#c2410c,#f3f2ee,#1d4f91':'#eef4fc,#123a6b'})"></div><span>${fmt(c.div?c.m:c.hi)}</span><span>${IND[k]}</span>`;
  const tip=$('tip');
  $(el).querySelectorAll('path').forEach(p=>{
    p.onmousemove=e=>{const d=byA[p.dataset.a]; tip.style.display='block'; tip.style.left=(e.clientX+14)+'px'; tip.style.top=(e.clientY+14)+'px';
      tip.innerHTML=`<b>${p.dataset.a}</b><br>${IND[k]}: <b>${d?fmt(d[k]):'–'}</b><br>Кластер ${d?d.cluster:'–'} · ${d?d.region:''}<br><span class="hint">дарж сонгох</span>`;};
    p.onmouseleave=()=>tip.style.display='none';
    p.onclick=()=>toggle(p.dataset.a);});
}

// ---------- shared pieces ----------
function chips(){
  $('selbar').innerHTML = SEL.length
    ? 'Сонгосон: '+SEL.map(a=>`<span class="chip"><i style="background:${selColor(a)}"></i>${a}<button data-a="${a}" aria-label="${a} хасах">×</button></span>`).join('')+' <button id="clear">Цэвэрлэх</button>'
    : '<span class="hint">Газрын зураг, багана, цэг эсвэл шугам дээр дарж 3 хүртэл аймгийг харьцуулна.</span>';
  document.querySelectorAll('.chip button').forEach(b=>b.onclick=()=>toggle(b.dataset.a));
  if(SEL.length) $('clear').onclick=()=>{SEL=[];render();};
}
function kpis(k,y,sub){
  const has=SEL.length>0, base=has?D.filter(d=>SEL.includes(d.aimag)):sub;
  const cur=base.filter(d=>d.year===y), prev=base.filter(d=>d.year===y-1);
  const top=[...cur].sort((a,b)=>b[k]-a[k])[0], bot=[...cur].sort((a,b)=>a[k]-b[k])[0];
  const dlt=mean(cur.map(d=>d[k]))-mean(prev.map(d=>d[k]));
  const card=(l,v,s,col='')=>`<div class="kpi"><div class="l">${l}</div><div class="v" style="${col?'color:'+col:''}">${v}</div><div class="s">${s}</div></div>`;
  $('kpis').innerHTML=card(`Дундаж · ${y}${has?' · сонгосон':''}`,fmt(mean(cur.map(d=>d[k]))),IND[k])
   +card('Өмнөх оноос',prev.length?(dlt>=0?'+':'')+fmt(dlt):'–','өөрчлөлт',prev.length?(dlt>=0?'var(--good)':'var(--bad)'):'')
   +card('Хамгийн өндөр',top?top.aimag:'–',top?fmt(top[k]):'')
   +card('Хамгийн бага',bot?bot.aimag:'–',bot?fmt(bot[k]):'')
   +card('Хамрагдсан хүн ам',cur.reduce((s,d)=>s+d.population_th,0).toFixed(0),`мянган хүн · ${cur.length} нэгж`);
}
const regRow=(m,t='wage_rel')=>R.reg.find(r=>r.model.startsWith(m)&&r.term.startsWith(t));
function rankChart(id,k,y,sub){
  const has=SEL.length>0, yrs=sub.filter(d=>d.year===y).sort((a,b)=>a[k]-b[k]);
  plot(id,[{type:'bar',orientation:'h',y:yrs.map(d=>d.aimag),x:yrs.map(d=>d[k]),
    marker:{color:yrs.map(d=>SEL.includes(d.aimag)?selColor(d.aimag):CL[d.cluster]),opacity:yrs.map(d=>!has||SEL.includes(d.aimag)?1:.35)},
    hovertemplate:'%{y}: %{x:.2f}<extra></extra>'}],L(IND[k],'',{margin:{l:100,r:16,t:6,b:44}}),e=>toggle(e.points[0].y));
}

// ---------- pages ----------
const PAGE = {
 overview(k,y,r,sub){
  const b1=regRow('M1'), u1=regRow('M1','unemployment'), bi=regRow('M6'), bo=regRow('M7');
  const holt=R.fc[R.fc.length-1]['Holt (damped)'];
  const icard=(num,col,lab,foot,badge)=>`<div class="card insight"><div class="num" style="color:${col}">${num}</div><div class="lab">${lab}</div><div class="foot">${foot} ${badge||''}</div></div>`;
  $('insights').innerHTML=
    icard('+'+(b1.coef/10).toFixed(1)+'‰','var(--good)','Харьцангуй цалин +0.1 → цэвэр шилжилт',`p = ${pfmt(b1.p_value)}`,'<span class="badge ok">H1 батлагдсан</span>')
   +icard('p = '+u1.p_value.toFixed(2),'var(--bad)','Ажилгүйдэл шилжилтийг тайлбарлахгүй','β ≈ 0','<span class="badge no">H2 батлагдаагүй</span>')
   +icard((holt/1000).toFixed(2)+' сая','var(--navy)','Улаанбаатарын хүн ам, 2029 оны таамаг','Holt · MAPE 3.0%')
   +icard(bi.coef.toFixed(0)+' vs '+bo.coef.toFixed(0),'var(--blue)','Цалин хүн татдаг ч барьдаггүй',`ирэх p ${pfmt(bi.p_value)} · явах p ${pfmt(bo.p_value)}`);
  $('ov-map-t').textContent=`${IND[k]} · ${y}`; drawMap('ov-map','ov-leg',k,y,r);
  $('ov-rank-t').textContent=`Эрэмбэ · ${y}`; rankChart('ov-rank',k,y,sub);
  const cur=D.filter(d=>d.year===y).sort((a,b)=>b[k]-a[k]), avgv=mean(cur.map(d=>d[k]));
  const npos=cur.filter(d=>d[k]>0).length, top=cur[0], bot=cur[cur.length-1];
  ins('ov-map-i', (k.endsWith('mig_rate')||k==='pop_growth_pct'?`${y} онд 22 нэгжээс <b>${npos}</b> нь эерэг. `:'')
    +`Хамгийн өндөр <b>${top.aimag}</b> (${fmt(top[k])}), хамгийн бага <b>${bot.aimag}</b> (${fmt(bot[k])}); 22 нэгжийн дундаж ${fmt(avgv)}.`);
  const ub=cur.find(d=>d.aimag==='Улаанбаатар'), rk=cur.indexOf(ub)+1;
  ins('ov-rank-i', `Хамгийн өндөр ба бага аймгийн зөрүү <b>${fmt(top[k]-bot[k])}</b> ${unit(k)}. Нийслэл ${rk}-р байранд.`
    +(SEL.length?' Сонгосон: '+SEL.map(a=>{const d=cur.find(x=>x.aimag===a);return `${a} ${cur.indexOf(d)+1}-р (${fmt(d[k])})`;}).join(', ')+'.':''));
 },
 trends(k,y,r,sub){
  const has=SEL.length>0, aimags=[...new Set(sub.map(d=>d.aimag))];
  const vline={type:'line',x0:y,x1:y,yref:'paper',y0:0,y1:1,line:{color:'#101828',width:1,dash:'dot'}};
  $('tr-ts-t').textContent=IND[k]+' — цаг хугацаагаар';
  $('tr-ts-s').textContent=has?'Сонгосон аймгууд тодорсон, бусад саарал':'Өнгө = кластер · шугам дээр дарж аймаг сонгоно';
  const t=aimags.map(a=>{const s=sub.filter(d=>d.aimag===a), on=SEL.includes(a);
    return {x:s.map(d=>d.year),y:s.map(d=>d[k]),name:a,mode:'lines',showlegend:on,
      line:{width:on?3.5:(has?1:(a==='Улаанбаатар'?3:1.5)),color:on?selColor(a):(has?'#d0d5dd':CL[s[0].cluster])},
      opacity:on||!has?1:.7,hovertemplate:a+'<br>%{x}: %{y:.2f}<extra></extra>'};}).sort((p,q)=>SEL.includes(p.name)-SEL.includes(q.name));
  plot('tr-ts',t,L('Он',IND[k],{shapes:[vline]}),e=>toggle(e.points[0].data.name));
  const y0=k.endsWith('_pct')||k==='wage_growth_pct'?2011:2010;
  const chg=aimags.map(a=>{const s=sub.filter(d=>d.aimag===a); const v0=(s.find(d=>d.year===y0)||{})[k], v1=(s.find(d=>d.year===y)||{})[k]; return {a,d:v1-v0,v0,v1};}).filter(c=>!isNaN(c.d)).sort((p,q)=>q.d-p.d);
  const m0=mean(sub.filter(d=>d.year===y0).map(d=>d[k])), m1=mean(sub.filter(d=>d.year===y).map(d=>d[k]));
  ins('tr-ts-i', y>y0?`${y0} → ${y}: дундаж <b>${fmt(m0)} → ${fmt(m1)}</b> (${m1-m0>=0?'+':''}${fmt(m1-m0)}). Хамгийн их өссөн <b>${chg[0].a}</b> (${chg[0].d>=0?'+':''}${fmt(chg[0].d)}), хамгийн их буурсан <b>${chg[chg.length-1].a}</b> (${fmt(chg[chg.length-1].d)}).`
    +(k.includes('mig')?' 2017–2019 оны ≈0 утгууд бүртгэлийн гажиг.':''):'Он сонгож өөрчлөлтийг харна уу.');
  const nat=YEARS.map(yy=>mean(D.filter(d=>d.year===yy).map(d=>d[k])));
  let t2;
  if(has){
    $('tr-cmp-t').textContent='Харьцуулалт: сонгосон аймгууд ба 22 нэгжийн дундаж'; $('tr-cmp-s').textContent='Тасархай шугам = дундаж';
    t2=SEL.map(a=>{const s=D.filter(d=>d.aimag===a); return {x:s.map(d=>d.year),y:s.map(d=>d[k]),name:a,mode:'lines+markers',line:{color:selColor(a),width:2.5},marker:{size:5}};});
    t2.push({x:YEARS,y:nat,name:'22 нэгжийн дундаж',mode:'lines',line:{color:'#475467',width:2,dash:'dash'}});
  } else {
    $('tr-cmp-t').textContent='Бүсийн дундаж'; $('tr-cmp-s').textContent='Аймаг сонговол сонгосон аймгуудын харьцуулалт болно';
    const regs=[...new Set(sub.map(d=>d.region))].sort(), pal=['#2a78d6','#eb6834','#1baf7a','#eda100','#6250d6'];
    t2=regs.map((g,i)=>({x:YEARS,y:YEARS.map(yy=>mean(sub.filter(d=>d.region===g&&d.year===yy).map(d=>d[k]))),name:g,mode:'lines+markers',line:{color:pal[i%5],width:2},marker:{size:5}}));
  }
  plot('tr-cmp',t2,L('Он',IND[k],{shapes:[vline]}),e=>toggle(e.points[0].data.name));
  const natY=nat[YEARS.indexOf(y)];
  if(has) ins('tr-cmp-i', `${y} онд 22 нэгжийн дундаж ${fmt(natY)}. `+SEL.map(a=>{const v=(D.find(d=>d.aimag===a&&d.year===y)||{})[k]; return `<b>${a}</b> ${v-natY>=0?'дунджаас '+fmt(v-natY)+'-аар дээгүүр':'дунджаас '+fmt(natY-v)+'-аар доогуур'}`;}).join('; ')+'.');
  else { const rv=[...new Set(sub.map(d=>d.region))].map(g=>({g,v:mean(sub.filter(d=>d.region===g&&d.year===y).map(d=>d[k]))})).sort((a,b)=>b.v-a.v);
    ins('tr-cmp-i', `${y} онд хамгийн өндөр бүс <b>${rv[0].g}</b> (${fmt(rv[0].v)}), хамгийн бага <b>${rv[rv.length-1].g}</b> (${fmt(rv[rv.length-1].v)}). Аймаг сонговол харьцуулалт болно.`); }
 },
 relation(k,y,r,sub){
  const has=SEL.length>0, yrs=sub.filter(d=>d.year===y);
  $('rel-sc-t').textContent=`Харьцангуй цалин ба ${IND[k]} · ${y}`;
  plot('rel-sc',[1,2,3].map(c=>{const s=yrs.filter(d=>d.cluster===c);
    return {x:s.map(d=>d.wage_rel),y:s.map(d=>d[k]),text:s.map(d=>d.aimag),name:'Кластер '+c,mode:'markers+text',textposition:'top center',
      texttemplate:s.map(d=>SEL.includes(d.aimag)?d.aimag:''),
      marker:{size:s.map(d=>Math.max(8,Math.sqrt(d.population_th)*1.2)),color:s.map(d=>SEL.includes(d.aimag)?selColor(d.aimag):CL[c]),
        opacity:s.map(d=>!has||SEL.includes(d.aimag)?.9:.3),line:{color:s.map(d=>SEL.includes(d.aimag)?'#101828':'#fff'),width:s.map(d=>SEL.includes(d.aimag)?2.5:1)}},
      hovertemplate:'%{text}<br>Харьц. цалин %{x:.2f}<br>'+IND[k]+': %{y:.2f}<extra></extra>'};}),
    L('Харьцангуй цалин',IND[k]),e=>toggle(e.points[0].text));
  if(k!=='wage_rel'){ const rr=corr(yrs.map(d=>d.wage_rel),yrs.map(d=>d[k]));
    const lvl=Math.abs(rr)>=.5?'хүчтэй':Math.abs(rr)>=.3?'дунд зэргийн':'сул';
    ins('rel-sc-i', `${y} онд харьцангуй цалин ба «${IND[k].split(',')[0].toLowerCase()}» хоорондын корреляци <b>r = ${rr.toFixed(2)}</b> (n = ${yrs.length}, ${lvl} ${rr>=0?'эерэг':'сөрөг'}). ▶ дарж он бүрээр хэрхэн өөрчлөгдөхийг харна уу.`); }
  else ins('rel-sc-i','Өөр үзүүлэлт сонгож цалинтай харьцуулна уу.');
  const bi=regRow('M6'), bo=regRow('M7');
  plot('rel-dec',[{type:'bar',x:['Ирэх шилжилт','Явах шилжилт'],y:[bi.coef,bo.coef],marker:{color:['#2a78d6','#c4c9d4']},
    text:[`β=${bi.coef.toFixed(1)}<br>p ${pfmt(bi.p_value)}`,`β=${bo.coef.toFixed(1)}<br>p ${pfmt(bo.p_value)}`],textposition:'outside',
    error_y:{type:'data',array:R.reg.filter(r=>(r.model.startsWith('M6')||r.model.startsWith('M7'))&&r.term==='wage_rel').map(r=>1.96*r.se_cluster),color:'#475467'},
    hovertemplate:'%{x}: β=%{y:.1f}<extra></extra>'}],L('','β (‰ / харьцаа)',{showlegend:false,yaxis:{title:'β (‰)',gridcolor:'#f0f1f4',rangemode:'tozero'}}));
  const names={M1:'Үндсэн: онын FE',M2:'Өмнөх оны цалин',M3:'Нийслэлгүй',M4:'Аймаг + онын FE',M5:'2017–2019-гүй',M6:'Ирэх шилжилт',M7:'Явах шилжилт',M8:'Аймгийн дундаж (between)',M9:'Between, нийслэлгүй'};
  const rows=Object.keys(names).map(m=>{const w=R.reg.find(r=>r.model.startsWith(m+':')&&r.term.startsWith('wage')), u=R.reg.find(r=>r.model.startsWith(m+':')&&r.term.startsWith('unemp'));
    if(!w) return ''; const cls=p=>p<0.05?'sig':'ns';
    return `<tr><td>${m}</td><td>${names[m]}</td><td class="n">${w.coef.toFixed(2)}</td><td class="n ${cls(w.p_value)}">${pfmt(w.p_value)}</td><td class="n">${u.coef.toFixed(2)}</td><td class="n ${cls(u.p_value)}">${pfmt(u.p_value)}</td><td class="n">${w.n}</td><td class="n">${w.r2.toFixed(2)}</td></tr>`;}).join('');
  $('rel-tab').innerHTML=`<div class="scroll"><table class="t"><thead><tr><th>Загвар</th><th>Тайлбар</th><th class="n">β цалин</th><th class="n">p</th><th class="n">β ажилгүйдэл</th><th class="n">p</th><th class="n">n</th><th class="n">R²</th></tr></thead><tbody>${rows}</tbody></table></div>`;
 },
 map(k,y,r,sub){
  $('mp-t').textContent=`${IND[k]} · ${y}`+(r==='all'?'':` · ${r}`); drawMap('mp-map','mp-leg',k,y,r);
  const cur=D.filter(d=>d.year===y&&(r==='all'||d.region===r)).sort((a,b)=>b[k]-a[k]);
  const li=d=>`<li><span><span class="dot" style="background:${CL[d.cluster]}"></span>${d.aimag}</span><b>${fmt(d[k])}</b></li>`;
  $('mp-top').innerHTML=cur.slice(0,5).map(li).join(''); $('mp-bot').innerHTML=cur.slice(-5).reverse().map(li).join('');
  $('mp-moran').innerHTML=R.moran.map(m=>`<li><span>${m.label}</span><b class="${m.p_perm<0.05?'':''}" style="color:${m.p_perm<0.05?'var(--good)':'var(--ink2)'}">I=${m.moran_I.toFixed(2)} · p=${m.p_perm.toFixed(3)}</b></li>`).join('')
    +'<li class="hint">Цэвэр шилжилт кластергүй; ирэх шилжилт кластерлагдсан.</li>';
  const byReg=[...new Set(D.map(d=>d.region))].map(g=>({g,v:mean(D.filter(d=>d.region===g&&d.year===y).map(d=>d[k]))})).sort((a,b)=>b.v-a.v);
  ins('mp-i', `${y} онд бүсүүдээс хамгийн өндөр <b>${byReg[0].g}</b> (${fmt(byReg[0].v)}), хамгийн бага <b>${byReg[byReg.length-1].g}</b> (${fmt(byReg[byReg.length-1].v)}). `
    +(k==='net_mig_rate'?'Хүн ам татдаг нь нийслэл ба говийн уул уурхайн бүс; Moran\'s I = 0.07 — хөрш аймгууд бүлэглэгддэггүй.':''));
 },
 models(){
  document.querySelectorAll('#mtabs button').forEach(b=>b.classList.toggle('on',b.dataset.t===mtab));
  document.querySelectorAll('.sub-page').forEach(p=>p.classList.toggle('on',p.dataset.t===mtab));
  const sty={'Baseline: naive (өмнөх оны утга)':['#98a2b3','dash'],'Baseline: аймгийн түүхэн дундаж':['#98a2b3','dot'],'Ridge regression':['#eb6834','solid'],'Random Forest':['#2a78d6','solid'],'Gradient Boosting':['#1baf7a','solid']};
  if(mtab==='ml'){
    const models=[...new Set(R.wfy.map(r=>r.model))];
    plot('ml-wf',models.map(m=>{const s=R.wfy.filter(r=>r.model===m); return {x:s.map(r=>r.test_year),y:s.map(r=>r.RMSE),name:m,mode:'lines+markers',
      line:{color:sty[m][0],dash:sty[m][1],width:m.startsWith('Baseline')?2:2.5},marker:{size:6},hovertemplate:m+'<br>%{x}: RMSE %{y:.2f}<extra></extra>'};}),L('Тест он','RMSE, ‰'));
    $('ml-tab').innerHTML=`<table class="t"><thead><tr><th>Загвар</th><th class="n">RMSE</th><th class="n">± sd</th><th class="n">MAE</th><th class="n">Wilcoxon p</th></tr></thead><tbody>`
      +R.wfs.map(r=>`<tr><td>${r.model}</td><td class="n"><b>${r.RMSE_mean.toFixed(2)}</b></td><td class="n">${r.RMSE_sd.toFixed(2)}</td><td class="n">${r.MAE_mean.toFixed(2)}</td><td class="n ${r.wilcoxon_p_vs_naive!==''&&r.wilcoxon_p_vs_naive<0.05?'sig':''}">${pfmt(r.wilcoxon_p_vs_naive)}</td></tr>`).join('')+'</tbody></table>';
    const rd=R.wfs.find(r=>r.model.startsWith('Ridge')), nv=R.wfs.find(r=>r.model.startsWith('Baseline: naive'));
    ins('ml-wf-i', `Ridge дунджаар RMSE <b>${rd.RMSE_mean.toFixed(2)}</b>, naive ${nv.RMSE_mean.toFixed(2)} → <b>${((1-rd.RMSE_mean/nv.RMSE_mean)*100).toFixed(1)}%</b> бага алдаатай (Wilcoxon p = ${pfmt(rd.wilcoxon_p_vs_naive)}). 2020 онд COVID-ийн шокоор бүх загвар алдсан.`);
    plot('ml-shap',[{type:'bar',orientation:'h',y:R.shap.map(s=>s.feature),x:R.shap.map(s=>s.mean_abs_shap),marker:{color:'#2a78d6'},
      text:R.shap.map(s=>s.mean_abs_shap.toFixed(2)),textposition:'outside',hovertemplate:'%{y}: %{x:.2f}<extra></extra>'}],L('дундаж |SHAP|, ‰','',{margin:{l:150,r:30,t:6,b:44},showlegend:false}));
  }
  if(mtab==='fc'){
    const ub=D.filter(d=>d.aimag==='Улаанбаатар'), fy=R.fc.map(f=>f.year), last=ub[ub.length-1];
    const join=(key)=>[last.year,...fy].map((x,i)=>i?R.fc[i-1][key]:last.population_th);
    const xs=[last.year,...fy];
    plot('fc-ch',[
      {x:[...xs,...xs.slice().reverse()],y:[...join('ARIMA_hi95'),...join('ARIMA_lo95').reverse()],mode:'lines',fill:'toself',fillcolor:'rgba(42,120,214,.14)',line:{width:0},name:'ARIMA 95% интервал',hoverinfo:'skip'},
      {x:ub.map(d=>d.year),y:ub.map(d=>d.population_th),name:'Бодит',mode:'lines+markers',line:{color:'#101828',width:2.5},marker:{size:5}},
      {x:xs,y:join('Holt (damped)'),name:'Holt (damped)',mode:'lines+markers',line:{color:'#2a78d6',width:3},marker:{size:6}},
      {x:xs,y:join('Naive'),name:'Naive',mode:'lines',line:{color:'#98a2b3',dash:'dash',width:2}}],
      L('Он','Мянган хүн',{hovermode:'x unified'}));
    const h29=R.fc[R.fc.length-1]['Holt (damped)'], h25=R.fc[0]['Holt (damped)'];
    ins('fc-i', `Нийслэлийн хүн ам 2024 онд ${last.population_th.toFixed(0)} мянга → 2029 онд <b>${h29.toFixed(0)} мянга</b> (+${((h29/last.population_th-1)*100).toFixed(1)}%). 2025 оны ҮСХ-ны урьдчилсан тоо 1,785 мянга нь таамгаас (${h25.toFixed(0)}) 0.7%-иар зөрүүтэй.`);
    $('fc-tab').innerHTML=`<table class="t"><thead><tr><th>Загвар</th><th class="n">RMSE</th><th class="n">MAE</th><th class="n">MAPE %</th></tr></thead><tbody>`
      +[...R.fcm].sort((a,b)=>a.RMSE-b.RMSE).map((r,i)=>`<tr><td>${i===0?'<b>'+r.model+'</b>':r.model}</td><td class="n">${r.RMSE.toFixed(1)}</td><td class="n">${r.MAE.toFixed(1)}</td><td class="n">${r['MAPE_%'].toFixed(2)}</td></tr>`).join('')
      +'</tbody></table><p class="muted" style="margin-top:12px">2025 оны ҮСХ-ны урьдчилсан тоо 1,785 мянга — Holt таамгаас 0.7%-иар зөрүүтэй.</p>';
  }
  if(mtab==='cl'){
    const nm={1:'Өсөлтийн төв',2:'Уул уурхай, аж үйлдвэр',3:'Хүн ам алдаж буй хөдөө'};
    $('cl-cards').innerHTML=R.clusters.map(c=>`<div class="card insight"><div class="lab"><span class="dot" style="background:${CL[c.cluster]}"></span>Кластер ${c.cluster} · ${nm[c.cluster]}</div>
      <div class="num" style="color:${CL[c.cluster]}">${c['Цэвэр шилжилт ‰']>0?'+':''}${c['Цэвэр шилжилт ‰'].toFixed(1)}‰</div>
      <div class="foot">${c.n} нэгж: ${c.members}<br>Харьц. цалин ${c['Харьц. цалин'].toFixed(2)} · ажилгүйдэл ${c['Ажилгүйдэл %'].toFixed(1)}% · явсан ${c['Явсан ‰'].toFixed(1)}‰</div></div>`).join('');
    const has=SEL.length>0;
    plot('cl-sc',[1,2,3].map(c=>{const s=R.members.filter(m=>m.cluster===c);
      return {x:s.map(m=>m.wage_rel),y:s.map(m=>m.net_mig_rate),text:s.map(m=>m.aimag),name:'Кластер '+c+' · '+nm[c],mode:'markers+text',textposition:'top center',
        textfont:{size:11},marker:{size:14,color:CL[c],opacity:s.map(m=>!has||SEL.includes(m.aimag)?.9:.3),line:{color:s.map(m=>SEL.includes(m.aimag)?'#101828':'#fff'),width:s.map(m=>SEL.includes(m.aimag)?2.5:1)}},
        hovertemplate:'%{text}<br>Харьц. цалин %{x:.2f}<br>Цэвэр шилжилт %{y:.1f}‰<extra></extra>'};}),
      L('Харьцангуй цалин (2020–2024)','Цэвэр шилжилт ‰ (2020–2024)'),e=>toggle(e.points[0].text));
  }
 },
 data(k,y,r){
  const q=$('q').value.trim().toLowerCase(), dy=$('dyear').value;
  let rows=D.filter(d=>(r==='all'||d.region===r)&&(!SEL.length||SEL.includes(d.aimag))&&(dy==='all'||d.year===+dy)
    &&(!q||(d.aimag+' '+d.region).toLowerCase().includes(q)));
  rows.sort((a,b)=>(a[sortKey]>b[sortKey]?1:a[sortKey]<b[sortKey]?-1:0)*sortDir);
  const keys=['aimag','region','year','cluster','population_th',...Object.keys(IND).filter(x=>x!=='population_th')];
  const head={aimag:'Аймаг',region:'Бүс',year:'Он',cluster:'Кл.',population_th:'Хүн ам (мян.)',net_mig_rate:'Цэвэр ‰',in_mig_rate:'Ирэх ‰',out_mig_rate:'Явах ‰',pop_growth_pct:'Өсөлт %',unemployment_rate:'Ажилгүйдэл %',avg_wage:'Цалин',wage_rel:'Харьц. цалин'};
  $('dtab').innerHTML='<thead><tr>'+keys.map(x=>`<th data-k="${x}" class="${typeof D[0][x]==='number'?'n':''}">${head[x]}${sortKey===x?(sortDir>0?' ▲':' ▼'):''}</th>`).join('')+'</tr></thead><tbody>'
    +rows.map(d=>'<tr>'+keys.map(x=>typeof d[x]==='number'&&x!=='year'&&x!=='cluster'?`<td class="n">${fmt(d[x])}</td>`:`<td>${d[x]}</td>`).join('')+'</tr>').join('')+'</tbody>';
  $('dtab').querySelectorAll('th').forEach(th=>th.onclick=()=>{sortDir=sortKey===th.dataset.k?-sortDir:1; sortKey=th.dataset.k; render();});
  $('dcount').textContent=`${rows.length} мөр`;
  $('catalog').innerHTML=R.catalog.map(c=>`<div class="cat"><b>${c.title}</b><code>${c.table_code} · ${c.sector} · ${c.unit} · ${c.time_range} · татсан ${c.downloaded}</code></div>`).join('');
 }
};

function render(){
  const k=ind.value, r=reg.value, y=+yr.value; $('yv').textContent=y;
  const sub=D.filter(d=>r==='all'||d.region===r||SEL.includes(d.aimag));
  document.querySelectorAll('.nav a').forEach(a=>a.classList.toggle('active',a.dataset.p===route));
  document.querySelectorAll('.page').forEach(p=>p.classList.toggle('active',p.dataset.page===route));
  $('ptitle').textContent=PAGES[route][0]; $('psub').textContent=PAGES[route][1];
  $('kpis').style.display=(route==='models'||route==='data')?'none':'grid';
  chips(); kpis(k,y,sub); PAGE[route](k,y,r,sub); writeHash();
  requestAnimationFrame(()=>document.querySelectorAll('.page.active .plot').forEach(p=>p.data&&Plotly.Plots.resize(p)));
}

readHash();
window.addEventListener('hashchange',()=>{readHash();render();});
[ind,reg,yr].forEach(e=>e.addEventListener('input',render));
add.addEventListener('change',()=>{toggle(add.value); add.value='';});
$('q').addEventListener('input',render); $('dyear').addEventListener('change',render);
document.querySelectorAll('#mtabs button').forEach(b=>b.onclick=()=>{mtab=b.dataset.t; render();});

let timer=null;
function stop(){clearInterval(timer);timer=null;play.textContent='▶';play.setAttribute('aria-label','Тоглуулах');}
play.onclick=()=>{ if(timer){stop();return;} if(+yr.value>=2024) yr.value=2010;
  play.textContent='⏸'; play.setAttribute('aria-label','Зогсоох'); render();
  timer=setInterval(()=>{ if(+yr.value>=2024){stop();return;} yr.value=+yr.value+1; render(); },900); };
yr.addEventListener('pointerdown',stop);

$('csv').onclick=()=>{
  const r=reg.value;
  const rows=SEL.length?D.filter(d=>SEL.includes(d.aimag)):D.filter(d=>r==='all'||d.region===r);
  const keys=Object.keys(rows[0]);
  const esc=v=>{const s=String(v??''); return /[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;};
  const csv='﻿'+[keys.join(','),...rows.map(d=>keys.map(k=>esc(d[k])).join(','))].join('\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  a.download='aimag_migration_'+(SEL.length?'songoson':(r==='all'?'buh':'bus'))+'.csv';
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
render();
</script></body></html>"""

html = (TEMPLATE
        .replace("__PLOTLY__", get_plotlyjs())
        .replace("__DATA__", json.dumps(data, ensure_ascii=False))
        .replace("__IND__", json.dumps(INDICATORS, ensure_ascii=False))
        .replace("__RESULTS__", json.dumps(RESULTS, ensure_ascii=False, default=float))
        .replace("__PATHS__", json.dumps(PATHS, ensure_ascii=False))
        .replace("__MAP_W__", str(MAP_W)).replace("__MAP_H__", str(MAP_H)))
out = DASH / "dashboard.html"
out.write_text(html, encoding="utf-8")
print("dashboard ->", out, f"{out.stat().st_size / 1e6:.1f} MB")
