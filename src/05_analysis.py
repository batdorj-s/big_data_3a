"""Descriptive stats, correlation tests, regional group comparison, trend analysis, panel regression (H1, H2)."""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import PROCESSED, TAB

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
res = {}

# 1. Descriptive statistics
num = ["population_th", "in_migrants", "out_migrants", "net_mig_rate", "pop_growth_pct",
       "unemployment_rate", "avg_wage", "wage_rel", "wage_growth_pct"]
desc = df[num].describe().T
desc["missing_%"] = df[num].isna().mean() * 100
desc.round(2).to_csv(TAB / "t1_descriptive_stats.csv", encoding="utf-8-sig")

# 2. Correlations with p-values (pooled panel and between-aimag means)
rows = []
means = df.groupby("aimag")[["net_mig_rate", "wage_rel", "unemployment_rate", "log_wage"]].mean()
for x in ["wage_rel", "unemployment_rate", "log_wage"]:
    d = df[["net_mig_rate", x]].dropna()
    pr, pp = stats.pearsonr(d[x], d["net_mig_rate"])
    sr, sp = stats.spearmanr(d[x], d["net_mig_rate"])
    br, bp = stats.pearsonr(means[x], means["net_mig_rate"])
    rows.append({"x": x, "y": "net_mig_rate", "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr,
                 "spearman_p": sp, "n": len(d), "between_aimag_r": br, "between_aimag_p": bp, "n_aimag": len(means)})
corr = pd.DataFrame(rows).round(4)
corr.to_csv(TAB / "t2_correlation_tests.csv", index=False, encoding="utf-8-sig")
res["correlations"] = corr.to_dict("records")

# 3. Regional group comparison (ANOVA + Kruskal–Wallis)
grp = []
for col in ["net_mig_rate", "unemployment_rate", "wage_rel"]:
    groups = [g[col].dropna().values for _, g in df.groupby("region")]
    f, fp = stats.f_oneway(*groups)
    h, hp = stats.kruskal(*groups)
    grp.append({"variable": col, "anova_F": f, "anova_p": fp, "kruskal_H": h, "kruskal_p": hp})
grp = pd.DataFrame(grp).round(5)
grp.to_csv(TAB / "t3_group_comparison_region.csv", index=False, encoding="utf-8-sig")
reg_means = df.groupby("region")[["net_mig_rate", "unemployment_rate", "wage_rel", "pop_growth_pct"]].mean().round(2)
reg_means.to_csv(TAB / "t3b_region_means.csv", encoding="utf-8-sig")
res["group_comparison"] = grp.to_dict("records")

# 4. Trend analysis: change 2010 -> 2024 and linear slope per aimag
first, last = df[df.year == 2010].set_index("aimag"), df[df.year == 2024].set_index("aimag")
trend = pd.DataFrame({
    "pop_2010": first["population"], "pop_2024": last["population"],
    "pop_change_pct": (last["population"] / first["population"] - 1) * 100,
    "wage_2010": first["avg_wage"], "wage_2024": last["avg_wage"],
    "wage_change_pct": (last["avg_wage"] / first["avg_wage"] - 1) * 100,
    "unemp_2010": first["unemployment_rate"], "unemp_2024": last["unemployment_rate"],
})
trend["net_mig_slope_per_year"] = df.groupby("aimag").apply(
    lambda g: np.polyfit(g["year"], g["net_mig_rate"], 1)[0], include_groups=False)
trend["cum_net_migration"] = df.groupby("aimag")["net_migration"].sum()
trend = trend.sort_values("pop_change_pct", ascending=False).round(2)
trend.to_csv(TAB / "t4_trend_by_aimag.csv", encoding="utf-8-sig")
res["trend_top"] = trend.head(3)[["pop_change_pct", "cum_net_migration"]].reset_index().to_dict("records")
res["trend_bottom"] = trend.tail(3)[["pop_change_pct", "cum_net_migration"]].reset_index().to_dict("records")

nat = df.groupby("year").agg(pop=("population", "sum"))
ub = df[df.aimag == "Улаанбаатар"].set_index("year")
res["ub_share_2010"] = float(ub.loc[2010, "population"] / nat.loc[2010, "pop"] * 100)
res["ub_share_2024"] = float(ub.loc[2024, "population"] / nat.loc[2024, "pop"] * 100)
nat_wage = df.groupby("year")["avg_wage"].median()
res["median_wage_growth_pct"] = float((nat_wage[2024] / nat_wage[2010] - 1) * 100)

# 5. Panel regressions with year fixed effects, SE clustered by aimag
groups = pd.factorize(df["aimag"])[0]
specs = {
    "M1: wage_rel + unemp + year FE": "net_mig_rate ~ wage_rel + unemployment_rate + C(year)",
    "M2: lagged predictors + year FE": "net_mig_rate ~ wage_rel_lag1 + unemployment_rate_lag1 + C(year)",
    "M3: M1 without Ulaanbaatar": "net_mig_rate ~ wage_rel + unemployment_rate + C(year)",
    "M4: within-aimag (aimag FE + year FE)": "net_mig_rate ~ wage_rel + unemployment_rate + C(aimag) + C(year)",
}
reg_rows = []
for name, f in specs.items():
    d = df[df.aimag != "Улаанбаатар"] if "without" in name else df
    d = d.dropna(subset=[c for c in ["wage_rel_lag1", "unemployment_rate_lag1"] if c in f])
    g = pd.factorize(d["aimag"])[0]
    m = smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": g})
    for v in [p for p in m.params.index if not p.startswith("C(") and p != "Intercept"]:
        reg_rows.append({"model": name, "term": v, "coef": m.params[v], "se_cluster": m.bse[v],
                         "p_value": m.pvalues[v], "n": int(m.nobs), "r2": m.rsquared})
# Robustness & decomposition
extra = {
    "M5: 2017–2019 гажигтай онгүй": ("net_mig_rate ~ wage_rel + unemployment_rate + C(year)", df[~df.year.between(2017, 2019)]),
    "M6: ирэх шилжилт (in ‰)": ("in_mig_rate ~ wage_rel + unemployment_rate + C(year)", df),
    "M7: явах шилжилт (out ‰)": ("out_mig_rate ~ wage_rel + unemployment_rate + C(year)", df),
}
for name, (f, d) in extra.items():
    g = pd.factorize(d["aimag"])[0]
    m = smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": g})
    for v in ["wage_rel", "unemployment_rate"]:
        reg_rows.append({"model": name, "term": v, "coef": m.params[v], "se_cluster": m.bse[v],
                         "p_value": m.pvalues[v], "n": int(m.nobs), "r2": m.rsquared})
# Between-aimag regression on 15-year means (HC3 robust SE)
bm = df.groupby("aimag")[["net_mig_rate", "wage_rel", "unemployment_rate"]].mean()
for name, d in [("M8: аймгийн дундаж (between)", bm), ("M9: between, нийслэлгүй", bm.drop("Улаанбаатар"))]:
    m = smf.ols("net_mig_rate ~ wage_rel + unemployment_rate", data=d).fit(cov_type="HC3")
    for v in ["wage_rel", "unemployment_rate"]:
        reg_rows.append({"model": name, "term": v, "coef": m.params[v], "se_cluster": m.bse[v],
                         "p_value": m.pvalues[v], "n": int(m.nobs), "r2": m.rsquared})
reg = pd.DataFrame(reg_rows).round(4)
reg.to_csv(TAB / "t5_panel_regression.csv", index=False, encoding="utf-8-sig")
res["regression"] = reg.to_dict("records")

(TAB / "analysis_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
pd.set_option("display.width", 200)
print(corr.to_string()); print(grp.to_string()); print(reg_means.to_string())
print(trend.to_string()); print(reg.to_string())
print({k: res[k] for k in ["ub_share_2010", "ub_share_2024", "median_wage_growth_pct"]})
