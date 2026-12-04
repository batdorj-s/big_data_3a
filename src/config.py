from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
DASH = ROOT / "dashboard"
for _d in (RAW, PROCESSED, DOCS, FIG, TAB, DASH):
    _d.mkdir(parents=True, exist_ok=True)

API_BASE = "https://data.1212.mn/api/v1/mn/NSO/"
SOURCE_NOTE = "Эх сурвалж: ҮСХ, DataMart (data.1212.mn)"

YEAR_MIN, YEAR_MAX = 2010, 2024

# Each table: id, API path, sector, unit, filters applied when downloading ({} = all values)
TABLES = {
    "population": {
        "code": "DT_NSO_0300_002V1",
        "path": "Population, household/1_Population, household/DT_NSO_0300_002V1.px",
        "sector": "Хүн ам, өрх",
        "unit": "хүн",
        "filters": {},
    },
    "migration": {
        "code": "DT_NSO_0300_040V1",
        "path": "Population, household/1_Population, household/DT_NSO_0300_040V1.px",
        "sector": "Хүн ам, өрх",
        "unit": "хүн",
        "filters": {},
    },
    "unemployment": {
        "code": "DT_NSO_0400_020V2_10",
        "path": "Regional development/Labour and business/DT_NSO_0400_020V2_10.px",
        "sector": "Хөдөлмөр, бизнес",
        "unit": "хувь",
        "filters": {},
    },
    "wage": {
        "code": "DT_NSO_0400_021V1",
        "path": "Labour, business/Wages/MONTHLY AVERAGE NOMINAL WAGES, by region, aimags and the Capital, by gender/DT_NSO_0400_021V1.px",
        "sector": "Хөдөлмөр, бизнес",
        "unit": "мянган төгрөг",
        "filters": {},
    },
}

# 21 aimags + the Capital
AIMAGS = [
    "Баян-Өлгий", "Говь-Алтай", "Завхан", "Увс", "Ховд",
    "Архангай", "Баянхонгор", "Булган", "Орхон", "Өвөрхангай", "Хөвсгөл",
    "Говьсүмбэр", "Дархан-Уул", "Дорноговь", "Дундговь", "Өмнөговь", "Сэлэнгэ", "Төв",
    "Дорнод", "Сүхбаатар", "Хэнтий",
    "Улаанбаатар",
]
REGION = {
    **{a: "Баруун бүс" for a in ["Баян-Өлгий", "Говь-Алтай", "Завхан", "Увс", "Ховд"]},
    **{a: "Хангайн бүс" for a in ["Архангай", "Баянхонгор", "Булган", "Орхон", "Өвөрхангай", "Хөвсгөл"]},
    **{a: "Төвийн бүс" for a in ["Говьсүмбэр", "Дархан-Уул", "Дорноговь", "Дундговь", "Өмнөговь", "Сэлэнгэ", "Төв"]},
    **{a: "Зүүн бүс" for a in ["Дорнод", "Сүхбаатар", "Хэнтий"]},
    "Улаанбаатар": "Улаанбаатар",
}

# geoBoundaries ADM1 shapeISO -> standard aimag name (used for maps)
GEO_PATH = RAW / "geo" / "geoBoundaries-MNG-ADM1_simplified.geojson"
ISO_TO_AIMAG = {
    "MN-046": "Увс", "MN-043": "Ховд", "MN-057": "Завхан", "MN-067": "Булган", "MN-063": "Дорноговь",
    "MN-1": "Улаанбаатар", "MN-064": "Говьсүмбэр", "MN-051": "Сүхбаатар", "MN-065": "Говь-Алтай",
    "MN-035": "Орхон", "MN-073": "Архангай", "MN-069": "Баянхонгор", "MN-059": "Дундговь",
    "MN-053": "Өмнөговь", "MN-055": "Өвөрхангай", "MN-047": "Төв", "MN-061": "Дорнод", "MN-049": "Сэлэнгэ",
    "MN-041": "Хөвсгөл", "MN-071": "Баян-Өлгий", "MN-037": "Дархан-Уул", "MN-039": "Хэнтий",
}
