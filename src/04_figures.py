"""Descriptive figures. Each figure states its finding in the headline; numbers are computed from the data."""
import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED
from style import (BLUE, DIVERGING, GRAY, GROUP_COLOR, INK, INK2, ORANGE, group_of, halo, headline, note, pfmt, plt,
                   save, shade_anomaly)

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
df["group"] = df["aimag"].map(group_of)
means = df.groupby("aimag").agg(net=("net_mig_rate", "mean"), wage=("wage_rel", "mean"),
                                unemp=("unemployment_rate", "mean"), pop=("population_th", "mean"))
means["group"] = means.index.map(group_of)


def fig1_trend():
    tot = df.groupby("year")["population"].sum()
    ub = df[df.aimag == "Улаанбаатар"].set_index("year")
    rest = df[df.aimag != "Улаанбаатар"].groupby("year")[["population", "net_migration"]].sum()
    share = ub["population"] / tot * 100
    slope_a = np.polyfit(share.loc[2010:2018].index, share.loc[2010:2018], 1)[0]
    slope_b = np.polyfit(share.loc[2019:2024].index, share.loc[2019:2024], 1)[0]
    r_mirror = np.corrcoef(ub["net_migration"], rest["net_migration"])[0, 1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(share.index, share, color=BLUE, marker="o", ms=4)
    for yv in (2010, 2024):
        ax.annotate(f"{share[yv]:.1f}%", (yv, share[yv]), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.axvspan(2018.5, 2024.5, color="#eef4fc", zorder=0)
    ax.text(2021.5, .05, f"2019-өөс жилд +{slope_b:.2f} пункт\n(өмнө нь +{slope_a:.2f})", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=8.5, color=BLUE)
    ax.set_title("а. Нийслэлийн хүн амын эзлэх хувь", fontsize=11)
    ax.set_xlabel("Он"); ax.set_ylabel("Улсын хүн амд эзлэх хувь, %")

    ax = axes[1]
    shade_anomaly(ax)
    ax.plot(ub.index, ub["net_migration"] / 1000, color=BLUE, marker="o", ms=4)
    ax.plot(rest.index, rest["net_migration"] / 1000, color=ORANGE, marker="o", ms=4)
    ax.text(2024.3, ub["net_migration"].iloc[-1] / 1000, "Улаанбаатар", color=BLUE, fontsize=9, va="center")
    ax.text(2024.3, rest["net_migration"].iloc[-1] / 1000, "21 аймаг", color=ORANGE, fontsize=9, va="center")
    ax.axhline(0, color=GRAY, lw=1)
    peak = ub["net_migration"].idxmax()
    ax.annotate(f"{peak}: +{ub.loc[peak, 'net_migration'] / 1000:.1f} мян.", (peak, ub.loc[peak, "net_migration"] / 1000),
                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(top=ub["net_migration"].max() / 1000 + 8)
    ax.set_xlim(2009.5, 2026.3)
    ax.set_title(f"б. Цэвэр шилжилт — хоёр цуваа толин тусгал (r = {r_mirror:.2f})", fontsize=11)
    ax.set_xlabel("Он"); ax.set_ylabel("Мянган хүн")
    fig.tight_layout()
    headline(fig, f"Нийслэл улсын хүн амын {share.iloc[-1]:.1f}%-ийг эзэлж, төвлөрөл 2019 оноос хурдассан",
             f"Аймгуудын алдсан хүн ам бараг бүхэлдээ нийслэлд очдог: 15 жилд нийслэл +{ub['net_migration'].sum() / 1000:.0f} мянга, "
             f"21 аймаг {rest['net_migration'].sum() / 1000:.0f} мянга")
    save(fig, "fig1_trend_ub_share_migration.png")


def fig2_regional_bar():
    m = means["net"].sort_values()
    npos, avg = int((m > 0).sum()), df["net_mig_rate"].mean()
    fig, ax = plt.subplots(figsize=(9, 6.6))
    colors = [BLUE if v > 0 else ORANGE for v in m.values]
    ax.barh(m.index, m.values, color=colors, height=0.7)
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(avg, color=INK2, lw=1, ls="--")
    ax.text(avg, len(m) - .3, f" дундаж {avg:.1f}‰", fontsize=8, color=INK2, va="bottom")
    for i, v in enumerate(m.values):
        ax.text(v + (0.4 if v > 0 else -0.4), i, f"{v:+.1f}", va="center", ha="left" if v > 0 else "right", fontsize=8, color=INK2)
    for lab in ax.get_yticklabels():
        if lab.get_text() in m.index[:3].tolist() + m.index[-3:].tolist():
            lab.set_fontweight("bold")
    ax.set_xlabel("1000 хүнд ногдох жилийн дундаж цэвэр шилжилт, ‰ (− = хүн ам алдаж байна)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(m.min() - 4, m.max() + 4)
    fig.tight_layout()
    worst = m.index[:3]
    headline(fig, f"22 нэгжээс зөвхөн {npos} нь хүн ам татдаг",
             f"{', '.join(worst)} жил бүр 1000 хүн тутмаас {abs(m.iloc[:3].mean()):.0f} орчмыг алддаг (2010–2024 дундаж)")
    save(fig, "fig2_regional_net_migration.png")


def fig3_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    show = {"Улаанбаатар", "Өмнөговь", "Орхон", "Завхан", "Говьсүмбэр", "Баян-Өлгий"}
    stats_out = {}
    for ax, x, col, xl, letter in [
        (axes[0], "wage_rel", "wage", "Харьцангуй цалин (аймаг / улсын дундаж)", "а"),
        (axes[1], "unemployment_rate", "unemp", "Ажилгүйдлийн түвшин, %", "б"),
    ]:
        ax.scatter(df[x], df["net_mig_rate"], s=10, color="#c9c8c2", alpha=.6, edgecolor="none", zorder=1)
        for g, c in GROUP_COLOR.items():
            s = means[means.group == g]
            ax.scatter(s[col], s["net"], s=70, color=c, edgecolor="white", linewidth=1, zorder=3, label=g)
        r, p = stats.pearsonr(means[col], means["net"])
        b = np.polyfit(means[col], means["net"], 1)
        xs = np.linspace(means[col].min(), means[col].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color=INK, lw=1.6, ls="--", zorder=2)
        off = ({"Говьсүмбэр": (6, -11), "Баян-Өлгий": (6, -11), "Завхан": (6, -10)} if col == "wage"
               else {"Говьсүмбэр": (-20, 9), "Баян-Өлгий": (6, -11), "Завхан": (6, -10)})
        for a, row in means.iterrows():
            if a in show:
                ax.annotate(a, (row[col], row["net"]), xytext=off.get(a, (6, 4)), textcoords="offset points",
                            fontsize=8, color=INK, path_effects=halo(), zorder=4)
        ax.axhline(0, color=GRAY, lw=.8)
        stats_out[col] = (r, p)
        verdict = "хүчтэй эерэг" if p < 0.05 else "ач холбогдолгүй"
        ax.set_title(f"{letter}. {xl.split(' (')[0].split(',')[0]}: r = {r:.2f}, {pfmt(p)} ({verdict})", fontsize=11)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("Цэвэр шилжилт, ‰")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    rw = stats_out["wage"][0]
    headline(fig, f"Цалин өндөр аймаг хүн ам татдаг (r = {rw:.2f}), ажилгүйдэл шилжилтийг тайлбарлахгүй",
             "Саарал цэг = аймаг × он (n = 330); өнгөт цэг = аймгийн 15 жилийн дундаж (n = 22), тасархай = регрессийн шугам")
    save(fig, "fig3_scatter_wage_unemp_vs_migration.png")


def fig4_heatmap():
    order = df.groupby("aimag")["net_mig_rate"].mean().sort_values().index
    pv = df.pivot(index="aimag", columns="year", values="net_mig_rate").loc[order]
    lim = np.nanpercentile(np.abs(pv.values), 97)
    neg_share = (pv.drop(columns=[2017, 2018, 2019]) < 0).mean().mean() * 100
    worst_year = df[~df.year.between(2017, 2019)].groupby("year")["net_mig_rate"].median().idxmin()
    fig, ax = plt.subplots(figsize=(11, 7.2))
    im = ax.imshow(pv.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(pv.index)), pv.index)
    ax.set_xticks(range(len(pv.columns)), pv.columns, rotation=45)
    ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > lim * .6 else "#0b0b0b")
    j0 = list(pv.columns).index(2017)
    ax.add_patch(plt.Rectangle((j0 - .5, -.5), 3, len(pv), fill=False, ec=INK, lw=1.4, ls="--"))
    ax.text(j0 + 1, -.8, "бүртгэлийн гажиг", ha="center", va="bottom", fontsize=8.5, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=.8)
    cb.set_label("Цэвэр шилжилт, ‰  (улбар шар = алдаж буй)")
    ax.set_xlabel("Он")
    fig.tight_layout()
    headline(fig, f"Аймгуудын {neg_share:.0f}% нь бараг жил бүр хүн ам алддаг; {worst_year} онд алдагдал хамгийн их",
             "Мөр нь 15 жилийн дунджаар эрэмбэлэгдсэн; дээд талын аймгууд хамгийн их, доод талынх хамгийн бага алддаг (2017–2019-ийг тооцоогүй)")
    save(fig, "fig4_heatmap_net_migration.png")


def fig5_box():
    order = ["Баруун бүс", "Хангайн бүс", "Төвийн бүс", "Зүүн бүс", "Улаанбаатар"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    F = {}
    for ax, col, ttl, yl in [
        (axes[0], "unemployment_rate", "а. Ажилгүйдлийн түвшин", "Ажилгүйдлийн түвшин, %"),
        (axes[1], "wage_rel", "б. Харьцангуй цалин", "Аймгийн цалин / улсын дундаж"),
    ]:
        data = [df.loc[df.region == r, col].values for r in order]
        F[col] = stats.f_oneway(*data)
        bp = ax.boxplot(data, patch_artist=True, widths=.55, medianprops=dict(color=INK), showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor("#e3edf9"); p.set_edgecolor(BLUE)
        for i, d in enumerate(data, 1):
            ax.scatter(i + rng.uniform(-.16, .16, len(d)), d, s=6, color=BLUE, alpha=.35, zorder=3)
        ax.set_xticks(range(1, 6), [o.replace(" бүс", "") for o in order])
        ax.set_title(f"{ttl}: F = {F[col].statistic:.1f}, {pfmt(F[col].pvalue)}", fontsize=11)
        ax.set_ylabel(yl); ax.set_xlabel("Бүс")
    axes[1].axhline(1, color=GRAY, ls="--", lw=1)
    axes[1].text(5.45, 1, "улсын\nдундаж", fontsize=8, color=INK2, va="center")
    fig.tight_layout()
    headline(fig, f"Бүсүүдийн ялгаа цалинд их (F = {F['wage_rel'].statistic:.0f}), ажилгүйдэлд бага (F = {F['unemployment_rate'].statistic:.1f})",
             "Нийслэлээс бусад бүсийн цалин улсын дунджаас доогуур; ажилгүйдлийн тархалт бүс бүрт ойролцоо — цэг = аймаг × он")
    save(fig, "fig5_boxplot_region.png")


def fig6_corr():
    cols = {"net_mig_rate": "Цэвэр шилжилт ‰", "in_mig_rate": "Ирсэн ‰", "out_mig_rate": "Явсан ‰",
            "pop_growth_pct": "Хүн амын өсөлт %", "unemployment_rate": "Ажилгүйдэл %",
            "wage_rel": "Харьц. цалин", "wage_growth_pct": "Цалингийн өсөлт %", "population_th": "Хүн ам (мян.)"}
    c = df[list(cols)].rename(columns=cols).corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    mask = np.triu(np.ones_like(c, dtype=bool), 1)
    im = ax.imshow(np.where(mask, np.nan, c.values), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(c)), c.index)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(i + 1):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(c.values[i, j]) > .6 else "#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=.8, label="Пирсоны r")
    fig.tight_layout()
    headline(fig, "Цэвэр шилжилт цалинтай эерэг, ажилгүйдэлтэй бараг хамааралгүй",
             f"r(цалин) = {c.iloc[0, 5]:.2f}, r(ажилгүйдэл) = {c.iloc[0, 4]:.2f}, n = 330")
    save(fig, "fig6_correlation_matrix.png")


def fig7_wage_trend():
    order = ["Улаанбаатар", "Уул уурхайн аймаг", "Бусад аймаг"]
    w = df.groupby(["year", "group"])["avg_wage"].mean().unstack()[order]
    above = (w["Уул уурхайн аймаг"] > w["Улаанбаатар"])
    cross = next(y for y in w.index if above.loc[y:].all())
    gap = (1 - w["Бусад аймаг"].iloc[-1] / w["Улаанбаатар"].iloc[-1]) * 100
    growth = w.iloc[-1] / w.iloc[0]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for g in order:
        ax.plot(w.index, w[g], color=GROUP_COLOR[g], marker="o", ms=4)
        ax.text(w.index[-1] + .25, w[g].iloc[-1], f"{g}\n{w[g].iloc[-1]:,.0f} (×{growth[g]:.1f})", va="center",
                fontsize=8, color=GROUP_COLOR[g] if g != "Бусад аймаг" else INK2)
    note(ax, (cross, w.loc[cross, "Уул уурхайн аймаг"]), f"{cross}: уул уурхай > нийслэл", (-120, 30))
    ax.set_xlim(2009.5, 2027.2)
    ax.set_xlabel("Он"); ax.set_ylabel("Сарын дундаж нэрлэсэн цалин, мянган ₮")
    fig.tight_layout()
    headline(fig, f"Уул уурхайн аймгуудын цалин {cross} оноос нийслэлийнхээс давсан",
             f"Бусад аймгийн цалин нийслэлийнхээс {gap:.0f}%-иар бага (2024); ×N = 2010 оноос хойших өсөлт")
    save(fig, "fig7_wage_trend_groups.png")


if __name__ == "__main__":
    for f in [fig1_trend, fig2_regional_bar, fig3_scatter, fig4_heatmap, fig5_box, fig6_corr, fig7_wage_trend]:
        f()
