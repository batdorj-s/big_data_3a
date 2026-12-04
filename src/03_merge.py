"""Merge cleaned tables on (aimag, year), verify row counts / unmatched keys, derive new variables."""
import numpy as np
import pandas as pd

from config import DOCS, PROCESSED, REGION


def load(name):
    return pd.read_csv(PROCESSED / f"clean_{name}.csv", encoding="utf-8-sig")


def merge_checked(left, right, name, report):
    keys = ["aimag", "year"]
    lk = set(map(tuple, left[keys].values))
    rk = set(map(tuple, right[keys].values))
    only_l, only_r = sorted(lk - rk), sorted(rk - lk)
    out = left.merge(right, on=keys, how="inner", validate="one_to_one")
    report.append({
        "step": f"+ {name}",
        "rows_left": len(left), "rows_right": len(right), "rows_after": len(out),
        "unmatched_left": len(only_l), "unmatched_right": len(only_r),
        "unmatched_examples": "; ".join(f"{a}-{y}" for a, y in (only_l + only_r)[:5]) or "байхгүй",
    })
    return out


def main():
    report = []
    df = load("population")
    for name in ["migration", "unemployment", "wage"]:
        df = merge_checked(df, load(name), name, report)
    pd.DataFrame(report).to_csv(DOCS / "merge_report.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(report).to_string())

    nat = pd.read_csv(PROCESSED / "national_wage.csv")
    df = df.merge(nat, on="year", how="left", validate="many_to_one")

    df["region"] = df["aimag"].map(REGION)
    df = df.sort_values(["aimag", "year"]).reset_index(drop=True)
    g = df.groupby("aimag")

    df["population_th"] = df["population"] / 1000
    df["pop_growth_pct"] = g["population"].pct_change() * 100
    df["net_migration"] = df["in_migrants"] - df["out_migrants"]
    df["net_mig_rate"] = df["net_migration"] / df["population"] * 1000
    df["in_mig_rate"] = df["in_migrants"] / df["population"] * 1000
    df["out_mig_rate"] = df["out_migrants"] / df["population"] * 1000
    df["wage_rel"] = df["avg_wage"] / df["national_wage"]
    df["wage_growth_pct"] = g["avg_wage"].pct_change() * 100
    df["log_wage"] = np.log(df["avg_wage"])
    df["unemp_change"] = g["unemployment_rate"].diff()
    for c in ["unemployment_rate", "wage_rel", "net_mig_rate", "pop_growth_pct"]:
        df[f"{c}_lag1"] = g[c].shift(1)

    df = df.drop(columns="national_wage")

    yearly_abs = df.groupby("year")["net_mig_rate"].apply(lambda s: s.abs().median())
    low = yearly_abs[yearly_abs < yearly_abs.median() * 0.35]
    log = pd.read_csv(DOCS / "cleaning_log.csv", encoding="utf-8-sig")
    log = pd.concat([log, pd.DataFrame([{
        "table": "migration", "step": "structural anomaly",
        "detail": "Аймгуудын |цэвэр шилжилт|-ийн медиан хэт бага он: "
                  + ", ".join(f"{y} ({v:.1f}‰)" for y, v in low.items())
                  + f"; бусад оны медиан {yearly_abs.median():.1f}‰ (бүртгэлийн аргачлалын өөрчлөлт байж болзошгүй)",
        "action": "Устгаагүй; регрессэд он-ы тогтмол нөлөө (year FE) оруулж, хязгаарлалтад тэмдэглэсэн",
    }])])
    log.to_csv(DOCS / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    df.to_csv(PROCESSED / "panel_aimag_year.csv", index=False, encoding="utf-8-sig")
    print("panel:", df.shape, "| numeric vars:", df.select_dtypes("number").shape[1] - 1)

    dictionary = [
        ("aimag", "Аймаг / нийслэлийн стандартчилсан нэр", "текст", "бүх хүснэгт"),
        ("region", "Бүс (Баруун, Хангайн, Төвийн, Зүүн, Улаанбаатар)", "текст", "тооцсон"),
        ("year", "Он (YYYY)", "он", "бүх хүснэгт"),
        ("population", "Жилийн дундаж хүн амын тоо", "хүн", "DT_NSO_0300_002V1"),
        ("population_th", "Жилийн дундаж хүн ам", "мянган хүн", "тооцсон"),
        ("in_migrants", "Шилжин ирсэн хүний тоо", "хүн", "DT_NSO_0300_040V1"),
        ("out_migrants", "Шилжин явсан хүний тоо", "хүн", "DT_NSO_0300_040V1"),
        ("unemployment_rate", "Ажилгүйдлийн түвшин (АХС), бүх нас, хоёр хүйс", "хувь", "DT_NSO_0400_020V2_10"),
        ("avg_wage", "Ажиллагчдын сарын дундаж нэрлэсэн цалин", "мянган төгрөг", "DT_NSO_0400_021V1"),
        ("pop_growth_pct", "Хүн амын жилийн өсөлт", "хувь", "тооцсон: Δpop/pop(t-1)·100"),
        ("net_migration", "Цэвэр шилжилт = ирсэн − явсан", "хүн", "тооцсон"),
        ("net_mig_rate", "1000 хүнд ногдох цэвэр шилжилт", "‰", "тооцсон: net/pop·1000"),
        ("in_mig_rate", "1000 хүнд ногдох шилжин ирэгсэд", "‰", "тооцсон"),
        ("out_mig_rate", "1000 хүнд ногдох шилжин явагсад", "‰", "тооцсон"),
        ("wage_rel", "Харьцангуй цалин = аймгийн цалин / улсын дундаж (инфляцийн нөлөөгүй)", "харьцаа", "тооцсон"),
        ("wage_growth_pct", "Нэрлэсэн цалингийн жилийн өсөлт", "хувь", "тооцсон"),
        ("log_wage", "Цалингийн натурал логарифм", "ln(мянган ₮)", "тооцсон"),
        ("unemp_change", "Ажилгүйдлийн түвшний жилийн өөрчлөлт", "хувийн пункт", "тооцсон"),
        ("*_lag1", "Өмнөх оны утга (unemployment_rate, wage_rel, net_mig_rate, pop_growth_pct)", "тухайн хувьсагчийн нэгж", "тооцсон"),
    ]
    pd.DataFrame(dictionary, columns=["variable", "description", "unit", "source"]).to_csv(
        DOCS / "data_dictionary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
