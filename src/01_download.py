"""Download raw tables from the NSO DataMart PXWeb API into data/raw (never edited by hand)."""
import json
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from config import API_BASE, DOCS, RAW, TABLES


def fetch(path):
    url = API_BASE + urllib.parse.quote(path)
    meta = json.load(urllib.request.urlopen(url, timeout=60))
    query = [
        {"code": v["code"], "selection": {"filter": "all", "values": ["*"]}}
        for v in meta["variables"]
    ]
    body = json.dumps({"query": query, "response": {"format": "csv"}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    return meta, raw, url


def download_boundaries(today):
    """Aimag boundaries (ADM1) from geoBoundaries, used only for the geographic map."""
    api = "https://www.geoboundaries.org/api/current/gbOpen/MNG/ADM1/"
    get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=120)
    meta = json.load(get(api))
    geo_dir = RAW / "geo"
    geo_dir.mkdir(exist_ok=True)
    out = geo_dir / "geoBoundaries-MNG-ADM1_simplified.geojson"
    out.write_bytes(get(meta["simplifiedGeometryGeoJSON"]).read())
    print(f"boundaries    geoBoundaries MNG ADM1   -> geo/{out.name}  {out.stat().st_size / 1e3:.0f} KB")
    return {
        "key": "boundaries", "table_code": "geoBoundaries MNG ADM1",
        "title": "Монгол Улсын аймаг, нийслэлийн хил (зөвхөн газрын зурагт)",
        "sector": "Газарзүй", "unit": "полигон",
        "time_range": str(meta["boundaryYearRepresented"]),
        "geography": f"{meta['admUnitCount']} нэгж",
        "dimensions": f"эх: {meta['boundarySource']}; лиценз: {meta['boundaryLicense']}",
        "raw_shape": "-", "url": meta["simplifiedGeometryGeoJSON"], "datamart_link": api,
        "raw_file": f"data/raw/geo/{out.name}", "downloaded": today,
    }


def main():
    today = date.today().isoformat()
    catalog = []
    for key, t in TABLES.items():
        meta, raw, url = fetch(t["path"])
        out = RAW / f"{key}_{t['code']}.csv"
        out.write_bytes(raw)
        (RAW / f"{key}_{t['code']}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        df = pd.read_csv(out, encoding="utf-8-sig")
        dims = {v["text"]: len(v["values"]) for v in meta["variables"]}
        time_var = [v for v in meta["variables"] if v.get("time") or v["text"] in ("Он", "Улирал", "Сар")][0]
        catalog.append({
            "key": key,
            "table_code": t["code"],
            "title": meta["title"],
            "sector": t["sector"],
            "unit": t["unit"],
            "time_range": f"{min(time_var['valueTexts'])}–{max(time_var['valueTexts'])}",
            "geography": "Улсын дүн, бүс, 21 аймаг, нийслэл",
            "dimensions": "; ".join(f"{k} ({n})" for k, n in dims.items()),
            "raw_shape": f"{df.shape[0]}x{df.shape[1]}",
            "url": url,
            "datamart_link": "https://data.nso.mn/newdatamart",
            "raw_file": f"data/raw/{out.name}",
            "downloaded": today,
        })
        print(f"{key:13s} {t['code']:22s} -> {out.name}  shape={df.shape}")
    catalog.append(download_boundaries(today))
    pd.DataFrame(catalog).to_csv(DOCS / "data_catalog.csv", index=False, encoding="utf-8-sig")
    print("catalog ->", DOCS / "data_catalog.csv")


if __name__ == "__main__":
    main()
