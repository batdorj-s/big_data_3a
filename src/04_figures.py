"""Descriptive figures (trend, regional comparison, relationship, heatmap, boxplot, correlation)."""
import numpy as np
import pandas as pd

from config import PROCESSED
from style import (AQUA, BLUE, DIVERGING, GRAY, GROUP_COLOR, INK2, ORANGE, group_of, plt, save)

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
df["group"] = df["aimag"].map(group_of)


def fig1_trend():
    tot = df.groupby("year")["population"].sum()
    ub = df[df.aimag == "Улаанбаатар"].set_index("year")
    rest = df[df.aimag != "Улаанбаатар"].groupby("year")[["population", "net_migration"]].sum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(ub.index, ub["population"] / tot * 100, color=BLUE, marker="o", ms=4)
    ax.set_title("а. Нийслэлийн хүн амын эзлэх хувь")
    ax.set_xlabel("Он"); ax.set_ylabel("Улсын хүн амд эзлэх хувь, %")
    ax.annotate(f"{(ub.population / tot * 100).iloc[-1]:.1f}%", (ub.index[-1], (ub.population / tot * 100).iloc[-1]),
                xytext=(-8, -4), textcoords="offset points", color=INK2, ha="right", va="top")
    ax = axes[1]
    ax.plot(ub.index, ub["net_migration"] / 1000, color=BLUE, marker="o", ms=4, label="Улаанбаатар")
    ax.plot(rest.index, rest["net_migration"] / 1000, color=ORANGE, marker="o", ms=4, label="21 аймаг нийт")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_title("б. Цэвэр шилжилт (ирсэн − явсан)")
    ax.set_xlabel("Он"); ax.set_ylabel("Мянган хүн")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig1_trend_ub_share_migration.png")


def fig2_regional_bar():
    m = df.groupby("aimag")["net_mig_rate"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = [BLUE if v > 0 else ORANGE for v in m.values]
    ax.barh(m.index, m.values, color=colors, height=0.7)
    ax.axvline(0, color=INK2, lw=1)
    for i, v in enumerate(m.values):
        ax.text(v + (0.4 if v > 0 else -0.4), i, f"{v:.1f}", va="center", ha="left" if v > 0 else "right", fontsize=8, color=INK2)
    ax.set_title("Аймгуудын жилийн дундаж цэвэр шилжилтийн түвшин, 2010–2024")
    ax.set_xlabel("1000 хүнд ногдох цэвэр шилжилт, ‰ (− = хүн ам алдаж байна)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(m.min() - 4, m.max() + 4)
    save(fig, "fig2_regional_net_migration.png")


def fig3_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, x, xl, ttl in [
        (axes[0], "wage_rel", "Харьцангуй цалин (аймаг / улсын дундаж)", "а. Цалин ба цэвэр шилжилт"),
        (axes[1], "unemployment_rate", "Ажилгүйдлийн түвшин, %", "б. Ажилгүйдэл ба цэвэр шилжилт"),
    ]:
        for g, c in GROUP_COLOR.items():
            s = df[df.group == g]
            ax.scatter(s[x], s["net_mig_rate"], s=22, color=c, alpha=.75, edgecolor="white", linewidth=.6, label=g)
        b = np.polyfit(df[x], df["net_mig_rate"], 1)
        xs = np.linspace(df[x].min(), df[x].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color="#0b0b0b", lw=1.5, ls="--")
        r = df[[x, "net_mig_rate"]].corr().iloc[0, 1]
        ax.text(.02, .96, f"r = {r:.2f}", transform=ax.transAxes, va="top", color=INK2)
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set_title(ttl); ax.set_xlabel(xl)
    axes[0].set_ylabel("Цэвэр шилжилт, ‰")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig3_scatter_wage_unemp_vs_migration.png")


def fig4_heatmap():
    order = df.groupby("aimag")["net_mig_rate"].mean().sort_values().index
    pv = df.pivot(index="aimag", columns="year", values="net_mig_rate").loc[order]
    lim = np.nanpercentile(np.abs(pv.values), 97)
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(pv.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(pv.index)), pv.index)
    ax.set_xticks(range(len(pv.columns)), pv.columns, rotation=45)
    ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > lim * .6 else "#0b0b0b")
    cb = fig.colorbar(im, ax=ax, shrink=.8)
    cb.set_label("Цэвэр шилжилт, ‰")
    ax.set_title("Цэвэр шилжилтийн түвшин аймаг × он (‰)")
    ax.set_xlabel("Он")
    save(fig, "fig4_heatmap_net_migration.png")


def fig5_box():
    order = ["Баруун бүс", "Хангайн бүс", "Төвийн бүс", "Зүүн бүс", "Улаанбаатар"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, ttl, yl in [
        (axes[0], "unemployment_rate", "а. Ажилгүйдлийн түвшин бүсээр", "Ажилгүйдлийн түвшин, %"),
        (axes[1], "wage_rel", "б. Харьцангуй цалин бүсээр", "Аймгийн цалин / улсын дундаж"),
    ]:
        data = [df.loc[df.region == r, col] for r in order]
        bp = ax.boxplot(data, patch_artist=True, widths=.55, medianprops=dict(color="#0b0b0b"))
        for p in bp["boxes"]:
            p.set_facecolor("#d6e5f7"); p.set_edgecolor(BLUE)
        ax.set_xticks(range(1, 6), [o.replace(" бүс", "") for o in order])
        ax.set_title(ttl); ax.set_ylabel(yl); ax.set_xlabel("Бүс")
    axes[1].axhline(1, color=GRAY, ls="--", lw=1)
    fig.tight_layout()
    save(fig, "fig5_boxplot_region.png")


def fig6_corr():
    cols = {"net_mig_rate": "Цэвэр шилжилт ‰", "in_mig_rate": "Ирсэн ‰", "out_mig_rate": "Явсан ‰",
            "pop_growth_pct": "Хүн амын өсөлт %", "unemployment_rate": "Ажилгүйдэл %",
            "wage_rel": "Харьц. цалин", "wage_growth_pct": "Цалингийн өсөлт %", "population_th": "Хүн ам (мян.)"}
    c = df[list(cols)].rename(columns=cols).corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(c.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(c)), c.index)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c.values[i, j]) > .6 else "#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=.8, label="Пирсоны r")
    ax.set_title("Хувьсагчдын корреляцийн матриц (n = 330)")
    save(fig, "fig6_correlation_matrix.png")


def fig7_wage_trend():
    order = ["Улаанбаатар", "Уул уурхайн аймаг", "Бусад аймаг"]
    w = df.groupby(["year", "group"])["avg_wage"].mean().unstack()[order]
    fig, ax = plt.subplots(figsize=(9, 4))
    for g in order:
        ax.plot(w.index, w[g], color=GROUP_COLOR[g], marker="o", ms=4, label=g)
        ax.text(w.index[-1] + .2, w[g].iloc[-1], f"{w[g].iloc[-1]:,.0f}", va="center", fontsize=8, color=INK2)
    ax.set_title("Сарын дундаж нэрлэсэн цалин, бүлгээр")
    ax.set_xlabel("Он"); ax.set_ylabel("Мянган төгрөг")
    ax.legend(loc="upper left")
    save(fig, "fig7_wage_trend_groups.png")


if __name__ == "__main__":
    for f in [fig1_trend, fig2_regional_bar, fig3_scatter, fig4_heatmap, fig5_box, fig6_corr, fig7_wage_trend]:
        f()
