"""Read raw CSVs, reshape to long format, standardise names/types, log every cleaning decision."""
import re

import numpy as np
import pandas as pd

from config import AIMAGS, DOCS, PROCESSED, RAW, TABLES, YEAR_MAX, YEAR_MIN

MISSING_TOKENS = ["..", "...", "-", "—", "x", "X", ""]
log = []


def note(table, step, detail, action):
    log.append({"table": table, "step": step, "detail": detail, "action": action})


def std_name(s):
    s = re.sub(r"\s+", " ", str(s)).strip()
    s = s.replace(" дүүрэг", "").replace(" аймаг", "")
    s = re.sub(r"\s*-\s*", "-", s)
    return {"Нийслэл": "Улаанбаатар", "Дархан Уул": "Дархан-Уул"}.get(s, s)


def read_raw(key):
    path = RAW / f"{key}_{TABLES[key]['code']}.csv"
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def to_long(df, key, id_cols, rename):
    year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", c)]
    long = df.melt(id_vars=id_cols, value_vars=year_cols, var_name="year", value_name="raw_value")
    long = long.rename(columns=rename)
    long["year"] = long["year"].astype(int)
    long["aimag"] = long["aimag"].map(std_name)

    tokens = long["raw_value"].str.strip().isin(MISSING_TOKENS)
    note(key, "missing-tokens", f"'..', '-' гэх мэт тусгай тэмдэгт: {int(tokens.sum())} нүд (бүх оноор)", "NaN болгож хөрвүүлсэн")
    long["value"] = pd.to_numeric(long["raw_value"].str.replace(",", "").str.strip().where(~tokens), errors="coerce")
    bad = long["value"].isna() & ~tokens
    if bad.any():
        note(key, "non-numeric", f"{int(bad.sum())} тоон бус утга", "NaN болгосон")

    before = len(long)
    is_unit = long["aimag"].isin(AIMAGS)
    dropped = sorted(set(long.loc[~is_unit, "aimag"]))
    long = long[is_unit]
    note(key, "geo-filter", f"Бүс/улсын дүнгийн мөр хассан: {dropped}", f"{before}→{len(long)} мөр (зөвхөн 21 аймаг + нийслэл)")

    before = len(long)
    long = long[long["year"].between(YEAR_MIN, YEAR_MAX)]
    note(key, "time-filter", f"{YEAR_MIN}–{YEAR_MAX} он сонгосон (2025 оны тоо урьдчилсан)", f"{before}→{len(long)} мөр")
    return long.drop(columns="raw_value")


def check_dups_missing(long, key, keys):
    d = long.duplicated(subset=keys).sum()
    if d == 0:
        note(key, "duplicates", f"{keys} түлхүүрээр давхардал: 0", "давхардал байхгүй")
    else:
        same = long[long.duplicated(subset=keys, keep=False)].groupby(keys)["value"].nunique(dropna=False).max() == 1
        who = sorted(set(long.loc[long.duplicated(subset=keys), "aimag"]))
        note(key, "duplicates", f"{int(d)} давхардал ({who}): 'Улаанбаатар' бүс ба нийслэлийн мөр ижил нэртэй; утга адил={same}",
             "нэгийг нь үлдээсэн" if same else "ЗӨРҮҮТЭЙ — эхнийхийг үлдээсэн")
    long = long.drop_duplicates(subset=keys)
    miss = long["value"].isna().mean() * 100
    note(key, "missing-%", f"{YEAR_MIN}–{YEAR_MAX} хооронд дутуу утга {miss:.2f}%", "нөхөөгүй" if miss == 0 else "доорх алхмаар шийдсэн")
    found = set(long["aimag"])
    missing_units = sorted(set(AIMAGS) - found)
    note(key, "unit-coverage", f"{len(found)} нэгж олдсон; дутуу: {missing_units or 'байхгүй'}", "шалгасан")
    return long


def iqr_outliers(long, key, col="value", by="year"):
    def flag(g):
        q1, q3 = g[col].quantile([.25, .75])
        iqr = q3 - q1
        return (g[col] < q1 - 1.5 * iqr) | (g[col] > q3 + 1.5 * iqr)
    out = long.groupby(by, group_keys=False)[[col]].apply(flag)
    names = long.loc[out[col] if isinstance(out, pd.DataFrame) else out, "aimag"].value_counts()
    top = ", ".join(f"{a}({n})" for a, n in names.head(6).items())
    note(key, "outliers (IQR, жил бүр)", f"{int(names.sum())} ажиглалт; ихэвчлэн: {top or '-'}",
         "Хэвээр үлдээсэн: бодит бүтцийн ялгаа (нийслэл, уул уурхайн аймаг), алдаа биш")


def main():
    # population
    df = read_raw("population")
    pop = to_long(df, "population", ["Бүс"], {"Бүс": "aimag"})
    pop = check_dups_missing(pop, "population", ["aimag", "year"]).rename(columns={"value": "population"})
    iqr_outliers(pop.rename(columns={"population": "value"}), "population")

    # migration (2 indicators -> wide)
    df = read_raw("migration")
    mig = to_long(df, "migration", ["Үзүүлэлт", "Бүс"], {"Бүс": "aimag", "Үзүүлэлт": "indicator"})
    mig =check_dups_missing(mig, "migration", ["indicator", "aimag", "year"])
    mig = mig.pivot_table(index=["aimag", "year"], columns="indicator", values="value", aggfunc="first").reset_index()
    mig = mig.rename(columns={"Шилжин ирсэн": "in_migrants", "Шилжин явсан": "out_migrants"})
    mig.columns.name = None
    iqr_outliers(mig.rename(columns={"in_migrants": "value"}), "migration")

    # unemployment: total, all ages
    df = read_raw("unemployment")
    n0 = len(df)
    df = df[(df["Насны бүлэг"] == "Бүгд") & (df["Хүйс"] == "Нийт")]
    note("unemployment", "slice", "Насны бүлэг='Бүгд', Хүйс='Нийт' сонгосон", f"{n0}→{len(df)} мөр")
    un = to_long(df, "unemployment", ["Бүс", "Насны бүлэг", "Хүйс"], {"Бүс": "aimag"})
    un = un.drop(columns=["Насны бүлэг", "Хүйс"])
    un = check_dups_missing(un, "unemployment", ["aimag", "year"]).rename(columns={"value": "unemployment_rate"})
    iqr_outliers(un.rename(columns={"unemployment_rate": "value"}), "unemployment")

    # wage: both sexes
    df = read_raw("wage")
    n0 = len(df)
    df = df[df["Хүйс"] == "Бүгд"]
    note("wage", "slice", "Хүйс='Бүгд' сонгосон", f"{n0}→{len(df)} мөр")
    wg = to_long(df, "wage", ["Хүйс", "Бүс"], {"Бүс": "aimag"}).drop(columns="Хүйс")
    wg = check_dups_missing(wg, "wage", ["aimag", "year"]).rename(columns={"value": "avg_wage"})
    iqr_outliers(wg.rename(columns={"avg_wage": "value"}), "wage")

    # national wage for relative-wage feature (inflation-neutral)
    df_nat = read_raw("wage")
    nat = df_nat[(df_nat["Хүйс"] == "Бүгд") & (df_nat["Бүс"].str.strip() == "Улсын дүн")]
    nat = nat.melt(id_vars=["Хүйс", "Бүс"], var_name="year", value_name="national_wage")
    nat = nat[nat["year"].str.fullmatch(r"\d{4}")]
    nat["year"] = nat["year"].astype(int)
    nat["national_wage"] = pd.to_numeric(nat["national_wage"], errors="coerce")
    nat[["year", "national_wage"]].to_csv(PROCESSED / "national_wage.csv", index=False)

    for name, d in [("population", pop), ("migration", mig), ("unemployment", un), ("wage", wg)]:
        d.sort_values(["aimag", "year"]).to_csv(PROCESSED / f"clean_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"clean_{name}.csv  {d.shape}")

    pd.DataFrame(log).to_csv(DOCS / "cleaning_log.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
