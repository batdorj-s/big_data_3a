"""Bonus: geographic choropleth maps of aimag indicators (geoBoundaries ADM1 polygons)."""
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

from config import GEO_PATH, ISO_TO_AIMAG, PROCESSED, TAB
from style import AQUA, BLUE, DIVERGING, INK2, ORANGE, SEQ, headline, plt, save

SMALL = {"Улаанбаатар", "Орхон", "Дархан-Уул", "Говьсүмбэр"}
PROJ = "+proj=lcc +lat_1=44 +lat_2=50 +lat_0=47 +lon_0=104 +datum=WGS84 +units=m"


def load_geo():
    g = gpd.read_file(GEO_PATH)
    g["aimag"] = g["shapeISO"].map(ISO_TO_AIMAG)
    unmatched = g.loc[g["aimag"].isna(), "shapeISO"].tolist()
    assert not unmatched, f"unmatched ISO codes: {unmatched}"
    return g[["aimag", "geometry"]].to_crs(PROJ)


def indicators():
    df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
    recent = df[df.year.between(2020, 2024)].groupby("aimag")
    first, last = df[df.year == 2010].set_index("aimag"), df[df.year == 2024].set_index("aimag")
    ind = pd.DataFrame({
        "net_mig_rate_avg": df.groupby("aimag")["net_mig_rate"].mean(),
        "pop_change_pct": (last["population"] / first["population"] - 1) * 100,
        "wage_rel_recent": recent["wage_rel"].mean(),
        "unemp_recent": recent["unemployment_rate"].mean(),
    })
    cl = pd.read_csv(TAB / "t13_aimag_clusters.csv", encoding="utf-8-sig").set_index("aimag")["cluster"]
    return ind.join(cl).reset_index()


def label(ax, g, col=None, fmt="{:.1f}", size=7):
    for _, r in g.iterrows():
        pt = r.geometry.representative_point()
        txt = r.aimag if col is None else f"{r.aimag}\n{fmt.format(r[col])}"
        if r.aimag in SMALL:
            dx = {"Улаанбаатар": -40e3, "Орхон": -170e3, "Дархан-Уул": 60e3, "Говьсүмбэр": 140e3}[r.aimag]
            dy = {"Улаанбаатар": -150e3, "Орхон": 70e3, "Дархан-Уул": 120e3, "Говьсүмбэр": -40e3}[r.aimag]
            ax.annotate(txt, (pt.x, pt.y), xytext=(pt.x + dx, pt.y + dy), fontsize=size - .5, ha="center",
                        va="center", color="#0b0b0b", arrowprops=dict(arrowstyle="-", color=INK2, lw=.6),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.8))
        else:
            ax.text(pt.x, pt.y, txt, fontsize=size, ha="center", va="center", color="#0b0b0b",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.55))


def style_ax(ax):
    ax.set_axis_off()
    ax.set_aspect("equal")


def fig17_net_migration(g):
    fig, ax = plt.subplots(figsize=(11, 5.4))
    lim = np.ceil(g["net_mig_rate_avg"].abs().max())
    g.plot(column="net_mig_rate_avg", ax=ax, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim),
           edgecolor="white", linewidth=1.2, legend=True,
           legend_kwds={"label": "1000 хүнд ногдох цэвэр шилжилт, ‰", "shrink": .7})
    label(ax, g, "net_mig_rate_avg", "{:+.1f}", 7.5)
    style_ax(ax)
    npos = int((g["net_mig_rate_avg"] > 0).sum())
    fig.tight_layout()
    headline(fig, f"Хүн ам татдаг нь {npos} нэгж — нийслэл ба говийн уул уурхайн бүс; баруун ба хангайн бүс хамгийн их алддаг",
             "Аймгуудын 2010–2024 оны жилийн дундаж цэвэр шилжилт, ‰ · цэнхэр = татдаг, улбар шар = алддаг")
    save(fig, "fig17_map_net_migration.png",
         "Эх сурвалж: ҮСХ DataMart (data.1212.mn); хил: geoBoundaries / OpenStreetMap (ODbL)")


def fig18_small_multiples(g):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4))
    panels = [
        (axes[0, 0], "pop_change_pct", SEQ, "а. Хүн амын өөрчлөлт 2010→2024, %", "{:.0f}%"),
        (axes[0, 1], "wage_rel_recent", SEQ, "б. Харьцангуй цалин, 2020–2024 (улсын дундаж = 1)", "{:.2f}"),
        (axes[1, 0], "unemp_recent", SEQ, "в. Ажилгүйдлийн түвшин, 2020–2024, %", "{:.1f}"),
    ]
    for ax, col, cmap, title, fmt in panels:
        g.plot(column=col, ax=ax, cmap=cmap, edgecolor="white", linewidth=.8, legend=True,
               legend_kwds={"shrink": .65})
        for _, r in g[~g.aimag.isin(SMALL)].iterrows():
            pt = r.geometry.representative_point()
            ax.text(pt.x, pt.y, fmt.format(r[col]), fontsize=7, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.6))
        style_ax(ax)
        ax.set_title(title, fontsize=11)
    ax = axes[1, 1]
    colors = {1: BLUE, 2: ORANGE, 3: AQUA}
    names = {1: "1. Өсөлтийн төв", 2: "2. Уул уурхай, аж үйлдвэр", 3: "3. Хүн ам алдаж буй хөдөө"}
    g.plot(color=g["cluster"].map(colors), ax=ax, edgecolor="white", linewidth=.8)
    ax.legend(handles=[Patch(color=colors[c], label=names[c]) for c in colors], loc="lower left", fontsize=8)
    style_ax(ax)
    ax.set_title("г. Кластер (KMeans, k = 3)", fontsize=11)
    fig.tight_layout()
    headline(fig, "Цалингийн газрын зураг шилжилтийнхтэй давхцдаг, ажилгүйдлийнх давхцдаггүй",
             "Өмнөговь, Дорноговийн өндөр цалин ↔ хүн ам татах; ажилгүйдэл өндөр Баян-Өлгий, Сэлэнгэ шилжилтээрээ дунд зэрэг")
    save(fig, "fig18_map_small_multiples.png",
         "Эх сурвалж: ҮСХ DataMart (data.1212.mn); хил: geoBoundaries / OpenStreetMap (ODbL). "
         "Жижиг нэгжүүдийн (УБ, Орхон, Дархан-Уул, Говьсүмбэр) утгыг тайлангийн Хүснэгт 8, Зураг 2-оос үзнэ үү.")


if __name__ == "__main__":
    geo = load_geo()
    ind = indicators()
    g = geo.merge(ind, on="aimag", how="left", validate="one_to_one")
    assert g.drop(columns="geometry").notna().all().all(), "map join has gaps"
    print(f"map join: {len(geo)} polygons, {len(ind)} aimag rows, matched {g['net_mig_rate_avg'].notna().sum()}")
    fig17_net_migration(g)
    fig18_small_multiples(g)
