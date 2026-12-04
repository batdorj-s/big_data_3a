# Аймгуудын хүн амын шилжих хөдөлгөөн, цалин, ажилгүйдэл (2010–2024)

Бие даалт — ҮСХ-ны DataMart-аас бодит өгөгдөл татаж, судалгааны асуултад хариулах шинжилгээ.

**Судалгааны асуулт:** 2010–2024 онд аймгийн харьцангуй цалин ба ажилгүйдлийн түвшин нь 1000 хүнд ногдох цэвэр шилжилтийн ялгааг хэр тайлбарлаж байна вэ?
- **H1:** цалин өндөр аймаг хүн ам татна → **батлагдсан** (β = 31.0, p = 0.005; аймгийн дунджаар r = 0.72)
- **H2:** ажилгүйдэл өндөр аймгаас хүн ам явна → **батлагдаагүй** (p = 0.89)
- **Нэмэлт олдвор:** цалингийн нөлөө *ирэх* шилжилтээр дамждаг (p < 0.001), *явах* шилжилтэд нөлөөгүй (p = 0.54)

## Өгөгдөл (ҮСХ DataMart, 2026-11-27-нд татсан)

| Код | Хүснэгт | Салбар |
|---|---|---|
| DT_NSO_0300_002V1 | Жилийн дундаж хүн ам, аймаг, нийслэл | Хүн ам |
| DT_NSO_0300_040V1 | Хүн амын шилжих хөдөлгөөн | Хүн ам |
| DT_NSO_0400_020V2_10 | Ажилгүйдлийн түвшин, аймаг | Хөдөлмөр |
| DT_NSO_0400_021V1 | Сарын дундаж нэрлэсэн цалин, аймаг | Хөдөлмөр |

Нэгтгэсэн панел: 22 нэгж × 15 он = 330 мөр, 19 тоон хувьсагч.

Газрын зурагт: аймгийн хил — geoBoundaries MNG ADM1 (OpenStreetMap, ODbL), `data/raw/geo/`.

## Нэмэлт оноо

| Ажил | Хаана |
|---|---|
| SHAP feature importance | `src/06_ml.py`, Зураг 8 |
| Интерактив dashboard (6 хуудастай SaaS апп) | `dashboard/dashboard.html` |
| Scenario analysis (+10%) | `src/06_ml.py`, Зураг 9 |
| Газрын зураг (choropleth) + Moran's I | `src/10_map.py`, `src/11_spatial.py`, Зураг 14–15, dashboard |
| 2-оос дээш ахисан шинжилгээ (A + B + C) | `src/06–08` |

## Файлын бүтэц

```
big_data_project/
├── run_all.py               # бүх алхмыг дарааллаар ажиллуулна
├── requirements.txt
├── src/
│   ├── config.py            # зам, хүснэгтийн жагсаалт, аймгийн нэр/бүс
│   ├── style.py             # графикийн нийтлэг загвар
│   ├── 01_download.py       # DataMart PXWeb API → data/raw + docs/data_catalog.csv
│   ├── 02_clean.py          # урт хэлбэр, нэр стандартчлал, дутуу/давхардал/outlier → docs/cleaning_log.csv
│   ├── 03_merge.py          # (aimag, year) нэгтгэл, мөр шалгалт, шинэ хувьсагч → data/processed/panel_aimag_year.csv
│   ├── 04_figures.py        # Зураг 1–7 (чиг, бүс, хамаарал, heatmap, boxplot, корреляц)
│   ├── 05_analysis.py       # descriptive, корреляц, ANOVA/Kruskal, трэнд, панел регресс
│   ├── 06_ml.py             # A: ML (хугацаагаар хуваасан), baseline, SHAP, сценари
│   ├── 07_forecast.py       # B: УБ-ын хүн амын таамаг (naive, drift, MA, Holt, ARIMA)
│   ├── 08_cluster.py        # C: KMeans + Ward, elbow/silhouette, профайл
│   ├── 09_dashboard.py      # D: «Шилжилт Analytics» — олон хуудастай интерактив апп
│   ├── 10_map.py            # нэмэлт: аймгийн хилтэй choropleth газрын зураг (Зураг 14–15)
│   └── 11_spatial.py        # нэмэлт: Moran's I, LISA (орон зайн автокорреляци)
├── data/
│   ├── raw/                 # татсан хэвээр (гараар засахгүй) + мета JSON
│   └── processed/           # цэвэрлэсэн хүснэгтүүд, нэгтгэсэн панел
├── docs/                    # data_catalog, data_dictionary, cleaning_log, merge_report
├── outputs/
│   ├── figures/             # 18 график (PNG)
│   └── tables/              # үр дүнгийн хүснэгт (CSV) + JSON товчоо
├── dashboard/               # dashboard.html (offline), dashboard_screenshot.png
├── report/                  # report.md → report.docx, report.pdf (build_report.py)
└── slides/                  # presentation.pptx (build_slides.py), 12 слайд
```

## Ажиллуулах заавар

```bash
pip install -r requirements.txt
python run_all.py            # өгөгдлийг шинээр татаад бүгдийг дахин үүсгэнэ (интернет шаардлагатай)
python run_all.py --offline  # data/raw-д байгаа файлаас эхэлнэ
```

Тайлан, слайдыг дахин үүсгэх (pandoc, Google Chrome шаардлагатай):

```bash
python report/build_report.py
python slides/build_slides.py
```

Dashboard: `dashboard/dashboard.html` файлыг хөтчөөр нээнэ (интернетгүй ажиллана) — «Шилжилт Analytics» нэртэй SaaS загварын апп: Тойм · Чиг хандлага · Хамаарал · Газрын зураг · Загварууд (ML, таамаг, кластер) · Өгөгдөл. Үзүүлэлт/бүс/он шүүлтүүр, газрын зураг ба график дээр дарж 3 хүртэл аймаг харьцуулах, ▶ он тоглуулах, CSV татах; төлөв URL-д хадгалагдана (`#/map?sel=Завхан,Өмнөговь`).

Удирдамжийн заалт бүрийн биелэлт: [`docs/udirdamj_shalgalt.md`](docs/udirdamj_shalgalt.md).

## Ашигласан сангууд

pandas, numpy, scipy, matplotlib, statsmodels, scikit-learn, shap, plotly, geopandas, python-pptx, python-docx. Хувилбаруудыг `requirements.txt`-д тогтмол заасан (Python 3.11+); шинэ virtualenv-д суулгаж ажиллуулахад тайлангийн бүх тоо яг давтагдсан.

## AI хэрэглээ

Код, тайлан, слайдын ноорог боловсруулахад Claude (Anthropic) ашигласан; дэлгэрэнгүйг тайлангийн хавсралтад тэмдэглэсэн.
