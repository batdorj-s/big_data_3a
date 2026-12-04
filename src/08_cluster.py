"""C. Cluster aimags by socio-economic & migration profile (2020–2024 means): KMeans + hierarchical, elbow & silhouette."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config import PROCESSED, TAB
from style import AQUA, BLUE, GRAY, INK, INK2, ORANGE, halo, headline, plt, save

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
FEAT = {"net_mig_rate": "Цэвэр шилжилт ‰", "in_mig_rate": "Ирсэн ‰", "out_mig_rate": "Явсан ‰",
        "pop_growth_pct": "Хүн амын өсөлт %", "unemployment_rate": "Ажилгүйдэл %",
        "wage_rel": "Харьц. цалин", "log_pop": "ln(хүн ам)"}
df["log_pop"] = np.log(df["population"])
prof = df[df.year.between(2020, 2024)].groupby("aimag")[list(FEAT)].mean()
X = StandardScaler().fit_transform(prof)

ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
sel = pd.DataFrame({"k": list(ks), "inertia": inertia, "silhouette": sil}).round(4)
sel.to_csv(TAB / "t11_cluster_k_selection.csv", index=False, encoding="utf-8-sig")
# k: highest silhouette among k>=3 (k=2 just splits off the capital), print both
k_best = int(sel[sel.k >= 3].sort_values("silhouette", ascending=False).iloc[0]["k"])
print(sel.to_string(), "\nchosen k =", k_best)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(sel.k, sel.inertia, color=BLUE, marker="o"); axes[0].set_title("а. Elbow (inertia)")
axes[0].set_xlabel("Кластерын тоо k"); axes[0].set_ylabel("Inertia (стандартчилсан)")
axes[1].plot(sel.k, sel.silhouette, color=ORANGE, marker="o"); axes[1].set_title("б. Silhouette оноо")
axes[1].set_xlabel("Кластерын тоо k"); axes[1].set_ylabel("Silhouette")
for ax in axes:
    ax.axvline(k_best, color=GRAY, ls="--", lw=1)
fig.tight_layout()
s3 = sel.set_index("k").silhouette
headline(fig, f"k = {k_best}: elbow-ийн тохой, k ≥ 4-т silhouette {s3[k_best]:.2f} → {s3[4]:.2f} болж огцом буурна",
         f"k = 2 хамгийн өндөр ({s3[2]:.2f}) боловч зөвхөн нийслэлийг салгадаг тул тайлбарлах утгагүй")
save(fig, "fig13_cluster_k_selection.png")

km = KMeans(n_clusters=k_best, n_init=50, random_state=42).fit(X)
Z = linkage(X, method="ward")
hc = fcluster(Z, k_best, criterion="maxclust")
ari = adjusted_rand_score(km.labels_, hc)

prof["cluster_raw"] = km.labels_
order = prof.groupby("cluster_raw")["net_mig_rate"].mean().sort_values(ascending=False).index
remap = {c: i + 1 for i, c in enumerate(order)}
prof["cluster"] = prof["cluster_raw"].map(remap)
prof["hier_cluster"] = hc
cp = prof.groupby("cluster")[list(FEAT)].mean()
cp["n"] = prof.groupby("cluster").size()
cp["members"] = prof.groupby("cluster").apply(lambda g: ", ".join(g.index), include_groups=False)
cp.round(2).rename(columns=FEAT).to_csv(TAB / "t12_cluster_profiles.csv", encoding="utf-8-sig")
prof.drop(columns="cluster_raw").round(3).to_csv(TAB / "t13_aimag_clusters.csv", encoding="utf-8-sig")
print(cp.round(2).to_string()); print("ARI(KMeans vs Ward) =", round(ari, 3))

colors = [BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]
pca = PCA(2).fit(X)
P = pca.transform(X)
CNAME = {1: "Өсөлтийн төв", 2: "Уул уурхай, аж үйлдвэр", 3: "Хүн ам алдаж буй хөдөө"}
fig, ax = plt.subplots(figsize=(9, 6.2))
for c in sorted(prof.cluster.unique()):
    m = prof.cluster.values == c
    ax.scatter(P[m, 0], P[m, 1], s=80, color=colors[c - 1], edgecolor="white", linewidth=1, zorder=3,
               label=f"{c}. {CNAME.get(c, '')} (n={m.sum()})")
for (x, y), name in zip(P, prof.index):
    dy = -11 if name in ("Говь-Алтай", "Булган", "Хэнтий", "Баянхонгор") else 3
    ax.annotate(name, (x, y), xytext=(5, dy), textcoords="offset points", fontsize=8, color=INK2, path_effects=halo(), zorder=4)
load = pca.components_.T * np.sqrt(pca.explained_variance_) * 2.6
for (lx, ly), lab in zip(load, FEAT.values()):
    ax.annotate("", (lx, ly), (0, 0), arrowprops=dict(arrowstyle="->", color="#9a9993", lw=1.1), zorder=2)
    ax.text(lx * 1.13, ly * 1.13, lab, fontsize=8, style="italic", color="#3d3c39", ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc="#f6f5f1", ec="#d9d8d2", lw=.6))
allx, ally = np.r_[P[:, 0], load[:, 0] * 1.3], np.r_[P[:, 1], load[:, 1] * 1.3]
ax.set_xlim(allx.min() - .5, allx.max() + .6); ax.set_ylim(ally.min() - .4, ally.max() + .4)
ev = pca.explained_variance_ratio_ * 100
ax.set_xlabel(f"PC1 ({ev[0]:.0f}% вариац) — том хүн ам, өсөлт, цэвэр шилжилт →"); ax.set_ylabel(f"PC2 ({ev[1]:.0f}% вариац)")
ax.axhline(0, color="#e4e3de", lw=.8, zorder=1); ax.axvline(0, color="#e4e3de", lw=.8, zorder=1)
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
headline(fig, "Аймгууд 3 бүлэгт хуваагдана: өсөлтийн төв, уул уурхайн, хүн ам алдаж буй хөдөө",
         f"PCA biplot: сум = хувьсагчийн чиглэл · PC1 + PC2 = {ev.sum():.0f}% вариац · KMeans ба Ward-ын тохирол ARI = {ari:.2f}")
save(fig, "fig14_clusters_pca.png")

fig, ax = plt.subplots(figsize=(10, 4.2))
dendrogram(Z, labels=prof.index.tolist(), leaf_rotation=60, color_threshold=Z[-k_best + 1, 2], ax=ax,
           above_threshold_color=GRAY)
ax.set_ylabel("Зай (Ward)")
ax.grid(False)
fig.tight_layout()
headline(fig, f"Ward шаталсан кластерчлал KMeans-тэй бараг ижил бүлэглэдэг (ARI = {ari:.2f})",
         "Өнгө = 3 кластерт таслах түвшин")
save(fig, "fig15_dendrogram.png")

z = pd.DataFrame(X, index=prof.index, columns=list(FEAT)).groupby(prof.cluster).mean()
fig, ax = plt.subplots(figsize=(9, 2.2 + .5 * k_best))
from style import DIVERGING
im = ax.imshow(z.values, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(FEAT)), FEAT.values(), rotation=25, ha="right")
ax.set_yticks(range(len(z)), [f"{c}. {CNAME.get(c, '')} (n={int(cp.loc[c, 'n'])})" for c in z.index])
ax.grid(False)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f"{z.values[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(z.values[i, j]) > 1.3 else "#0b0b0b")
fig.colorbar(im, ax=ax, label="z-оноо")
fig.tight_layout()
headline(fig, "Уул уурхайн аймгууд цалин өндөр ч хүн ам алдсаар; хөдөөгийн 16 аймаг хамгийн их алддаг",
         "Стандартчилсан дундаж (z), 2020–2024 · цэнхэр = дунджаас дээш, улбар шар = доош")
save(fig, "fig16_cluster_profiles.png")

(TAB / "cluster_summary.json").write_text(json.dumps({
    "k": k_best, "silhouette": float(sel.set_index("k").loc[k_best, "silhouette"]),
    "ari_kmeans_vs_ward": float(ari), "pca_explained_%": ev.round(1).tolist(),
    "profiles": cp.round(2).reset_index().to_dict("records")}, ensure_ascii=False, indent=1))
