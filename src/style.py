import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from config import FIG, SOURCE_NOTE

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
INK, INK2 = "#0b0b0b", "#52514e"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#c2410c", "#eb6834", "#f3f2ee", "#2a78d6", "#1d4f91"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#2a78d6", "#123a6b"])

MINING = ["Өмнөговь", "Орхон", "Говьсүмбэр"]


def group_of(aimag):
    if aimag == "Улаанбаатар":
        return "Улаанбаатар"
    return "Уул уурхайн аймаг" if aimag in MINING else "Бусад аймаг"


GROUP_COLOR = {"Улаанбаатар": BLUE, "Уул уурхайн аймаг": ORANGE, "Бусад аймаг": GRAY}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ebeae5",
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def headline(fig, title, sub=None):
    """Insight title (the finding) + subtitle above the panels; call after tight_layout."""
    from matplotlib.transforms import offset_copy
    fig.text(0.0, 1.0, title, transform=offset_copy(fig.transFigure, fig=fig, y=36 if sub else 16, units="points"),
             fontsize=14, fontweight="bold", color=INK, ha="left", va="bottom")
    if sub:
        fig.text(0.0, 1.0, sub, transform=offset_copy(fig.transFigure, fig=fig, y=16, units="points"),
                 fontsize=10.5, color=INK2, ha="left", va="bottom")


def shade_anomaly(ax, label=True, y=0.97):
    """Mark the 2017–2019 registration anomaly in migration series."""
    ax.axvspan(2016.5, 2019.5, color="#f1f0ec", zorder=0)
    if label:
        ax.text(2018, y, "бүртгэлийн\nгажиг", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, color=INK2)


def note(ax, xy, text, xytext, **kw):
    ax.annotate(text, xy, xytext=xytext, textcoords="offset points", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=.7), **kw)


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def halo(lw=2.5):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw, foreground="white")]


def save(fig, name, source=SOURCE_NOTE):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    y = bb.y0 / fig.get_figheight() - 0.01
    x = bb.x0 / fig.get_figwidth()
    fig.text(x, y, source, fontsize=8, color=INK2, ha="left", va="top")
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("figure ->", name)
