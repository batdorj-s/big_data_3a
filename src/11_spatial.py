"""Spatial autocorrelation: global Moran's I and local Moran (LISA) with queen-contiguity weights, permutation tests."""
import json

import numpy as np
import pandas as pd

from config import GEO_PATH, ISO_TO_AIMAG, PROCESSED, TAB
from style import BLUE, GRAY, INK2, ORANGE, headline, plt, save

import geopandas as gpd

PROJ = "+proj=lcc +lat_1=44 +lat_2=50 +lat_0=47 +lon_0=104 +datum=WGS84 +units=m"
N_PERM = 9999
rng = np.random.default_rng(42)

geo = gpd.read_file(GEO_PATH)
geo["aimag"] = geo["shapeISO"].map(ISO_TO_AIMAG)
geo = geo.to_crs(PROJ).sort_values("aimag").reset_index(drop=True)

# Queen contiguity; 2 km buffer closes slivers left by polygon simplification
buf = geo.geometry.buffer(2000)
n = len(geo)
A = np.array([[i != j and buf[i].intersects(buf[j]) for j in range(n)] for i in range(n)], dtype=float)
assert (A.sum(1) > 0).all(), "island without neighbours"
W = A / A.sum(1, keepdims=True)

df = pd.read_csv(PROCESSED / "panel_aimag_year.csv", encoding="utf-8-sig")
means = df.groupby("aimag")[["net_mig_rate", "in_mig_rate", "out_mig_rate", "wage_rel", "unemployment_rate"]].mean()
means = means.loc[geo["aimag"]]


def moran(x):
    z = x - x.mean()
    return n / W.sum() * (z @ W @ z) / (z @ z)


def global_test(x):
    I = moran(x)
    perm = np.array([moran(rng.permutation(x)) for _ in range(N_PERM)])
    p = (np.sum(np.abs(perm - perm.mean()) >= abs(I - perm.mean())) + 1) / (N_PERM + 1)
    return I, -1 / (n - 1), p


labels = {"net_mig_rate": "Цэвэр шилжилт ‰", "in_mig_rate": "Ирэх шилжилт ‰", "out_mig_rate": "Явах шилжилт ‰",
          "wage_rel": "Харьцангуй цалин", "unemployment_rate": "Ажилгүйдэл %"}
rows = []
for col, lab in labels.items():
    I, EI, p = global_test(means[col].values)
    rows.append({"variable": col, "label": lab, "moran_I": I, "expected_I": EI, "p_perm": p})
glob = pd.DataFrame(rows).round(4)
glob.to_csv(TAB / "t14_moran_global.csv", index=False, encoding="utf-8-sig")
print(glob.to_string())

# Local Moran (LISA) for net migration, conditional permutation
x = means["net_mig_rate"].values
z = (x - x.mean()) / x.std()
lag = W @ z
Ii = z * lag
p_loc = np.empty(n)
for i in range(n):
    others = np.delete(np.arange(n), i)
    k = int(A[i].sum())
    sims = np.array([z[i] * z[rng.choice(others, k, replace=False)].mean() for _ in range(N_PERM)])
    p_loc[i] = (np.sum(np.abs(sims) >= abs(Ii[i])) + 1) / (N_PERM + 1)
quad = np.where(z > 0, np.where(lag > 0, "HH", "HL"), np.where(lag > 0, "LH", "LL"))
lisa = pd.DataFrame({"aimag": geo["aimag"], "net_mig_rate": x.round(2), "z": z.round(2), "spatial_lag_z": lag.round(2),
                     "local_I": Ii.round(3), "p_perm": p_loc.round(4), "quadrant": quad,
                     "n_neighbours": A.sum(1).astype(int)})
order = np.argsort(p_loc)
bh = np.minimum.accumulate((p_loc[order] * n / np.arange(1, n + 1))[::-1])[::-1]
lisa["p_fdr"] = np.empty(n)
lisa.loc[order, "p_fdr"] = np.minimum(bh, 1).round(4)
lisa["significant_05"] = lisa["p_fdr"] < 0.05
lisa.to_csv(TAB / "t15_lisa_net_migration.csv", index=False, encoding="utf-8-sig")
print(lisa.sort_values("p_perm").to_string(index=False))

# Distance from Ulaanbaatar vs net migration (is loss larger further from the capital?)
from scipy.stats import spearmanr
cent = geo.geometry.centroid
ub = cent[geo.aimag == "Улаанбаатар"].iloc[0]
dist_km = cent.distance(ub).values / 1000
mask = geo.aimag.values != "Улаанбаатар"
rho, p_rho = spearmanr(dist_km[mask], x[mask])
print(f"distance to UB vs net migration (21 aimags): Spearman rho={rho:.3f}, p={p_rho:.3f}")

# Moran scatterplot
fig, ax = plt.subplots(figsize=(6.5, 5))
col = {"HH": BLUE, "LL": ORANGE, "HL": GRAY, "LH": GRAY}
for q in col:
    m = quad == q
    ax.scatter(z[m], lag[m], s=50, color=col[q], edgecolor="white", linewidth=.8, zorder=3)
b = np.polyfit(z, lag, 1)
xs = np.linspace(z.min(), z.max(), 20)
ax.plot(xs, np.polyval(b, xs), color="#0b0b0b", ls="--", lw=1.3)
ax.axhline(0, color=GRAY, lw=.8); ax.axvline(0, color=GRAY, lw=.8)
for i, a in enumerate(geo["aimag"]):
    if a in ("Улаанбаатар", "Өмнөговь", "Говьсүмбэр", "Завхан", "Говь-Алтай", "Дундговь"):
        ax.annotate(a, (z[i], lag[i]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK2)
I_net = glob.loc[glob.variable == "net_mig_rate"].iloc[0]
ax.text(.98, .04, f"Moran's I = {I_net.moran_I:.2f}, p = {I_net.p_perm:.2f}", transform=ax.transAxes, ha="right", va="bottom", color=INK2)
ax.set_xlabel("Цэвэр шилжилт (z-оноо)")
ax.set_ylabel("Хөрш аймгуудын дундаж (spatial lag)")
fig.tight_layout()
headline(fig, "Цэвэр шилжилт орон зайн хувьд кластергүй: нийслэл, Өмнөговь бол «арлууд»",
         "Moran scatterplot · баруун доод = өөрөө өндөр, хөршүүд нь бага (HL)")
save(fig, "fig19_moran_scatter.png")

(TAB / "spatial_summary.json").write_text(json.dumps({
    "weights": "queen contiguity (2 km buffer), row-standardised", "n": n, "permutations": N_PERM,
    "global": glob.to_dict("records"),
    "lisa_significant_fdr": lisa[lisa.significant_05][["aimag", "quadrant", "p_perm", "p_fdr"]].to_dict("records"),
    "lisa_min_p_raw": float(lisa.p_perm.min()),
    "distance_to_ub_spearman": {"rho": float(rho), "p": float(p_rho), "n": int(mask.sum())},
}, ensure_ascii=False, indent=1))
