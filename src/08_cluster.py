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
from style import AQUA, BLUE, GRAY, INK2, ORANGE, plt, save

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
fig, ax = plt.subplots(figsize=(8.5, 6))
for c in sorted(prof.cluster.unique()):
    m = prof.cluster.values == c
    ax.scatter(P[m, 0], P[m, 1], s=70, color=colors[c - 1], edgecolor="white", linewidth=1, label=f"Кластер {c}")
for (x, y), name in zip(P, prof.index):
    dy = -11 if name in ("Говь-Алтай", "Булган") else 3
    ax.annotate(name, (x, y), xytext=(5, dy), textcoords="offset points", fontsize=8, color=INK2)
ev = pca.explained_variance_ratio_ * 100
ax.set_xlabel(f"PC1 ({ev[0]:.0f}% вариац)"); ax.set_ylabel(f"PC2 ({ev[1]:.0f}% вариац)")
ax.set_title(f"Аймгуудын кластер (KMeans, k={k_best}), PCA орон зай")
ax.legend(loc="best", fontsize=8)
save(fig, "fig14_clusters_pca.png")

fig, ax = plt.subplots(figsize=(10, 4.2))
dendrogram(Z, labels=prof.index.tolist(), leaf_rotation=60, color_threshold=Z[-k_best + 1, 2], ax=ax,
           above_threshold_color=GRAY)
ax.set_title("Шаталсан кластерчлал (Ward) — дендрограм"); ax.set_ylabel("Зай (Ward)")
ax.grid(False)
save(fig, "fig15_dendrogram.png")

z = pd.DataFrame(X, index=prof.index, columns=list(FEAT)).groupby(prof.cluster).mean()
fig, ax = plt.subplots(figsize=(9, 2.2 + .5 * k_best))
from style import DIVERGING
im = ax.imshow(z.values, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(FEAT)), FEAT.values(), rotation=25, ha="right")
ax.set_yticks(range(len(z)), [f"Кластер {c} (n={int(cp.loc[c, 'n'])})" for c in z.index])
ax.grid(False)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f"{z.values[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(z.values[i, j]) > 1.3 else "#0b0b0b")
fig.colorbar(im, ax=ax, label="z-оноо")
ax.set_title("Кластерын профайл (стандартчилсан дундаж, 2020–2024)")
save(fig, "fig16_cluster_profiles.png")

(TAB / "cluster_summary.json").write_text(json.dumps({
    "k": k_best, "silhouette": float(sel.set_index("k").loc[k_best, "silhouette"]),
    "ari_kmeans_vs_ward": float(ari), "pca_explained_%": ev.round(1).tolist(),
    "profiles": cp.round(2).reset_index().to_dict("records")}, ensure_ascii=False, indent=1))
