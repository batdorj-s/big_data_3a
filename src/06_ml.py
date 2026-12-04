"""A. ML regression: predict next-year net migration rate per aimag. Time-based split, baselines, SHAP, scenario."""
import json

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import PROCESSED, TAB
from style import BLUE, GRAY, INK, INK2, ORANGE, headline, pfmt, plt, save

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
df["is_ub"] = (df.aimag == "Улаанбаатар").astype(int)
df["log_pop"] = np.log(df["population"])
df["aimag_hist_mean"] = df.groupby("aimag")["net_mig_rate"].transform(lambda s: s.shift(1).expanding().mean())

FEATURES = ["wage_rel_lag1", "unemployment_rate_lag1", "net_mig_rate_lag1", "pop_growth_pct_lag1",
            "aimag_hist_mean", "log_pop", "wage_growth_pct", "is_ub"]
NAMES = {"wage_rel_lag1": "Харьц. цалин (t-1)", "unemployment_rate_lag1": "Ажилгүйдэл (t-1)",
         "net_mig_rate_lag1": "Цэвэр шилжилт (t-1)", "pop_growth_pct_lag1": "Хүн амын өсөлт (t-1)",
         "aimag_hist_mean": "Аймгийн түүхэн дундаж", "log_pop": "ln(хүн ам)",
         "wage_growth_pct": "Цалингийн өсөлт %", "is_ub": "Нийслэл эсэх"}
TARGET = "net_mig_rate"

d = df.dropna(subset=FEATURES + [TARGET])
train, test = d[d.year <= 2020], d[d.year >= 2021]
Xtr, ytr, Xte, yte = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]

models = {
    "Baseline: naive (өмнөх оны утга)": None,
    "Baseline: аймгийн түүхэн дундаж": None,
    "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
    "Random Forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                                   subsample=0.8, random_state=42),
}
rows, preds = [], {}
for name, m in models.items():
    if name.startswith("Baseline: naive"):
        p = test["net_mig_rate_lag1"].values
    elif name.startswith("Baseline: аймгийн"):
        p = test["aimag_hist_mean"].values
    else:
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
    preds[name] = p
    rows.append({"model": name, "RMSE": np.sqrt(mean_squared_error(yte, p)), "MAE": mean_absolute_error(yte, p)})
metrics = pd.DataFrame(rows).round(3)
metrics.to_csv(TAB / "t6_ml_metrics.csv", index=False, encoding="utf-8-sig")
print(f"train {train.year.min()}–{train.year.max()} n={len(train)} | test {test.year.min()}–{test.year.max()} n={len(test)}")
print(metrics.to_string())

ml_rows = metrics[~metrics.model.str.startswith("Baseline")]
best_name = ml_rows.sort_values("RMSE").iloc[0]["model"]
best = models[best_name]
best_tree_name = ml_rows[ml_rows.model != "Ridge regression"].sort_values("RMSE").iloc[0]["model"]
tree = models[best_tree_name]

# Fig 8: metric comparison
fig, ax = plt.subplots(figsize=(9, 3.8))
y = np.arange(len(metrics))
ax.barh(y + .2, metrics["RMSE"], height=.38, color=BLUE, label="RMSE")
ax.barh(y - .2, metrics["MAE"], height=.38, color=ORANGE, label="MAE")
for i, (r, a) in enumerate(zip(metrics["RMSE"], metrics["MAE"])):
    ax.text(r + .1, i + .2, f"{r:.2f}", va="center", fontsize=8, color=INK2)
    ax.text(a + .1, i - .2, f"{a:.2f}", va="center", fontsize=8, color=INK2)
ax.set_yticks(y, metrics["model"]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Алдаа, ‰ (бага нь сайн)")
ax.set_title(f"Загваруудын тест алдаа (сургалт {train.year.min()}–{train.year.max()}, тест {test.year.min()}–{test.year.max()})")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
save(fig, "fig8_ml_metrics.png")

# Fig 9: actual vs predicted (best model)
fig, ax = plt.subplots(figsize=(5.5, 5))
p = preds[best_name]
ax.scatter(yte, p, s=24, color=BLUE, edgecolor="white", linewidth=.6, alpha=.85)
lim = [min(yte.min(), p.min()) - 2, max(yte.max(), p.max()) + 2]
ax.plot(lim, lim, color=GRAY, ls="--", lw=1)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Бодит цэвэр шилжилт, ‰"); ax.set_ylabel("Таамагласан, ‰")
ax.set_title(f"{best_name}, тест 2021–2024", fontsize=11)
fig.tight_layout()
headline(fig, "Загвар дунд утгуудыг сайн, хэт сөрөг утгыг дутуу таамагладаг",
         "Тасархай = төгс таамаг; −20‰-оос доош шокуудыг өмнөх оны мэдээллээр урьдчилах боломжгүй")
save(fig, "fig9_ml_actual_vs_pred.png")

# Fig 10: SHAP for best tree model
explainer = shap.TreeExplainer(tree)
sv = explainer.shap_values(Xte)
imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values()
imp.rename(NAMES).round(3).to_csv(TAB / "t7_shap_importance.csv", header=["mean_abs_shap"], encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(8.5, 4))
hyp = {"wage_rel_lag1": BLUE, "wage_growth_pct": BLUE, "unemployment_rate_lag1": ORANGE}
ax.barh([NAMES[i] for i in imp.index], imp.values, color=[hyp.get(i, "#c9c8c2") for i in imp.index], height=.6)
for i, v in enumerate(imp.values):
    ax.text(v + .05, i, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Дундаж |SHAP|, ‰ — таамгийг дунджаар хэдэн промиллоор өөрчилдөг вэ")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="цалингийн хувьсагч (H1)"), Patch(color=ORANGE, label="ажилгүйдэл (H2)"),
                   Patch(color="#c9c8c2", label="бусад")], loc="lower right", fontsize=8)
fig.tight_layout()
top = imp.index[-1]
headline(fig, f"Таамагт «{NAMES[top]}» хамгийн нөлөөтэй; ажилгүйдэл бараг нөлөөгүй",
         f"SHAP, {best_tree_name}, тест 2021–2024 · ажилгүйдлийн нөлөө {imp['unemployment_rate_lag1']:.2f}‰, "
         f"цалингийн өсөлтийнх {imp['wage_growth_pct']:.2f}‰")
save(fig, "fig10_shap_importance.png")

# Scenario: relative wage +10% for every aimag in 2024 -> predicted 2025 net migration rate
last = df[df.year == 2024].copy()
base_X = pd.DataFrame({
    "wage_rel_lag1": last["wage_rel"], "unemployment_rate_lag1": last["unemployment_rate"],
    "net_mig_rate_lag1": last["net_mig_rate"], "pop_growth_pct_lag1": last["pop_growth_pct"],
    "aimag_hist_mean": df.groupby("aimag")["net_mig_rate"].mean().reindex(last.aimag).values,
    "log_pop": last["log_pop"], "wage_growth_pct": last["wage_growth_pct"], "is_ub": last["is_ub"],
})[FEATURES]
scen = pd.DataFrame({"aimag": last["aimag"].values})
scen_models = {"Ridge": models["Ridge regression"], "RandomForest": models["Random Forest"]}
for label, X in [("base", base_X),
                 ("wage+10%", base_X.assign(wage_rel_lag1=base_X.wage_rel_lag1 * 1.10)),
                 ("unemp+10%", base_X.assign(unemployment_rate_lag1=base_X.unemployment_rate_lag1 * 1.10))]:
    for mn, m in scen_models.items():
        scen[f"{mn}:{label}"] = m.predict(X)
for mn in scen_models:
    for sc in ["wage+10%", "unemp+10%"]:
        scen[f"Δ {sc} ({mn})"] = scen[f"{mn}:{sc}"] - scen[f"{mn}:base"]
scen = scen.round(3)
scen.to_csv(TAB / "t8_scenario_wage_plus10.csv", index=False, encoding="utf-8-sig")

reg = pd.read_csv(TAB / "t5_panel_regression.csv", encoding="utf-8-sig")
coef = lambda m, t: reg[(reg.model.str.startswith(m)) & (reg.term.str.startswith(t))].coef.iloc[0]
panel_w = coef("M1", "wage") * last["wage_rel"].mean() * 0.10
panel_u = coef("M1", "unemp") * last["unemployment_rate"].mean() * 0.10
comp = pd.DataFrame({
    "Цалин +10%": [scen["Δ wage+10% (Ridge)"].mean(), scen["Δ wage+10% (RandomForest)"].mean(), panel_w],
    "Ажилгүйдэл +10%": [scen["Δ unemp+10% (Ridge)"].mean(), scen["Δ unemp+10% (RandomForest)"].mean(), panel_u],
}, index=["Ridge (богино хугацаа,\nаймгийн түүх тооцсон)", "Random Forest", "Панел регресс M1\n(аймгуудын хоорондын ялгаа)"])
comp.round(3).to_csv(TAB / "t8b_scenario_method_comparison.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(9.5, 4))
yy = np.arange(len(comp))
ax.barh(yy - .19, comp["Цалин +10%"], height=.36, color=BLUE, label="харьцангуй цалин +10%")
ax.barh(yy + .19, comp["Ажилгүйдэл +10%"], height=.36, color=ORANGE, label="ажилгүйдэл +10%")
for i, (w_, u_) in enumerate(zip(comp["Цалин +10%"], comp["Ажилгүйдэл +10%"])):
    ax.text(max(w_, 0) + .05, i - .19, f"{w_:+.2f}‰", va="center", fontsize=9, color=INK)
    ax.text(max(u_, 0) + .05, i + .19, f"{u_:+.2f}‰", va="center", fontsize=9, color=INK2)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(yy, comp.index); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlim(min(comp.min().min(), 0) - .3, comp.max().max() + .8)
ax.set_xlabel("22 нэгжийн дундаж цэвэр шилжилтийн өөрчлөлт, ‰ (2024 → 2025)")
ax.legend(loc="lower right", fontsize=8.5)
fig.tight_layout()
headline(fig, f"Цалин 10% өсөхөд урт хугацаанд +{panel_w:.1f}‰, богино хугацаанд ердөө +{comp.iloc[0, 0]:.1f}‰",
         "Цалингийн нөлөө аймгуудын хоорондын урт хугацааны ялгаанд байдаг; ажилгүйдлийн сценари бүх аргаар ≈ 0")
save(fig, "fig11_scenario_wage10.png")


# Walk-forward (expanding window) evaluation: for each test year Y, train on years < Y
from scipy.stats import wilcoxon
from sklearn.base import clone
wf_rows, wf_err = [], {k: [] for k in models}
for Y in range(2018, 2025):
    tr, te = d[d.year < Y], d[d.year == Y]
    for name, m in models.items():
        if name.startswith("Baseline: naive"):
            p = te["net_mig_rate_lag1"].values
        elif name.startswith("Baseline: аймгийн"):
            p = te["aimag_hist_mean"].values
        else:
            p = clone(m).fit(tr[FEATURES], tr[TARGET]).predict(te[FEATURES])
        e = te[TARGET].values - p
        wf_err[name].extend(np.abs(e))
        wf_rows.append({"test_year": Y, "model": name, "RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean()})
wf = pd.DataFrame(wf_rows)
wf.round(3).to_csv(TAB / "t6b_ml_walkforward_by_year.csv", index=False, encoding="utf-8-sig")
wf_sum = wf.groupby("model", sort=False).agg(RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                                             MAE_mean=("MAE", "mean")).round(3)
naive_key = "Baseline: naive (өмнөх оны утга)"
wf_sum["wilcoxon_p_vs_naive"] = [np.nan if k == naive_key else
                                 wilcoxon(wf_err[k], wf_err[naive_key], alternative="less").pvalue
                                 for k in wf_sum.index]
wf_sum.round(4).to_csv(TAB / "t6c_ml_walkforward_summary.csv", encoding="utf-8-sig")
print(wf_sum.round(3).to_string())

fig, ax = plt.subplots(figsize=(9.5, 4.2))
sty = {"Baseline: naive (өмнөх оны утга)": (INK2, "--", 2.2, 1), "Baseline: аймгийн түүхэн дундаж": ("#c9c8c2", ":", 1.5, .9),
       "Ridge regression": (ORANGE, "-", 3, 1), "Random Forest": (BLUE, "-", 1.6, .55), "Gradient Boosting": ("#1baf7a", "-", 1.6, .55)}
ax.axvspan(2019.5, 2020.5, color="#f1f0ec", zorder=0)
ax.text(2020, .03, "COVID-19\nхөл хорио", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=INK2)
for name, g in wf.groupby("model", sort=False):
    c, ls, lw, al = sty[name]
    ax.plot(g.test_year, g.RMSE, color=c, ls=ls, lw=lw, alpha=al, marker="o", ms=4,
            label=f"{name} — {wf_sum.loc[name, 'RMSE_mean']:.2f}")
ax.set_xlabel("Тест он (сургалт = өмнөх бүх он)"); ax.set_ylabel("RMSE, ‰ (бага нь сайн)")
ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.18), title="загвар — 7 жилийн дундаж RMSE", title_fontsize=8)
fig.tight_layout()
rd, nv = wf_sum.loc["Ridge regression"], wf_sum.loc[naive_key]
headline(fig, f"Ridge нь naive таамгаас {(1 - rd.RMSE_mean / nv.RMSE_mean) * 100:.1f}%-иар бага алдаатай ({pfmt(rd.wilcoxon_p_vs_naive)})",
         "2018–2024 он бүрийг өмнөх бүх оноор сургаж тестэлсэн; 2020 оны шокийг ямар ч загвар урьдчилж чадаагүй")
save(fig, "fig8b_ml_walkforward.png")

summary = {"best_model": best_name, "best_tree": best_tree_name,
           "metrics": metrics.to_dict("records"),
           "shap_top": imp.sort_values(ascending=False).rename(NAMES).round(3).to_dict(),
           "scenario_mean_delta": {c: float(scen[c].mean()) for c in scen.columns if c.startswith("Δ")},
           "n_train": len(train), "n_test": len(test),
           "walkforward": wf_sum.reset_index().to_dict("records")}
(TAB / "ml_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print(json.dumps(summary, ensure_ascii=False, indent=1))
