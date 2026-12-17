"""Dose-response figure (dose2.pdf). Run from the repo root: python figures/make_dose_fig2.py

Left, 2x2 panels: shift D-bar against realised node-level c2, main run (100 instances,
out/confirm100/report_values_c100.json)
and replication (20 instances, out/report_extra.json). Right: SEPT/FIFO flow-time shift against the
FIFO median flow time
under A0 (out/confirm100/queueing.csv, queueing_fit.json). Writes figures/dose2.pdf.
"""

import json, csv, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "mathtext.default": "regular",
    }
)
_re = json.load(open("out/report_extra.json"))["figure_data"]
_c = json.load(open("out/confirm100/report_values_c100.json"))["figure_data"]
fd = {"tier0": _c, "tier0_rep": _re["tier0_rep"], "delta": _c["delta"]}
LV = ["A3_mild", "A3_med", "A3_star", "A3_stress"]
MARGIN = 0.095
NAMES = {"A3_mild": "mild", "A3_med": "median", "A3_star": "high", "A3_stress": "stress"}
rows = ["SEPT/FIFO", "SERPT/RR-10"]
cols = ["AF", "AS"]
col = "#1f5f99"
sty = {
    "tier0": dict(marker="o", ls="-", mfc=col, c=col, lw=1, off=0.96, label="main run (100)"),
    "tier0_rep": dict(
        marker="s", ls="--", mfc="white", c="#7fa6cc", lw=0.7, off=1.04, label="replication (20)"
    ),
}
fig = plt.figure(figsize=(6.27, 2.6))
gs = fig.add_gridspec(
    2,
    3,
    width_ratios=[1, 1, 1.25],
    wspace=0.42,
    hspace=0.3,
    left=0.09,
    right=0.99,
    top=0.945,
    bottom=0.2,
)
axs = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])], [None, None]], dtype=object)
axs[1, 0] = fig.add_subplot(gs[1, 0], sharex=axs[0, 0])
axs[1, 1] = fig.add_subplot(gs[1, 1], sharex=axs[0, 1])
for a in axs[0]:
    plt.setp(a.get_xticklabels(), visible=False)
for i, pair in enumerate(rows):
    for j, m in enumerate(cols):
        ax = axs[i, j]
        k = f"{pair}|{m}"
        dl = fd["delta"][k]
        ax.axhspan(-dl, dl, color="0.85", lw=0, zorder=0)
        ax.axhline(0, color="0.4", lw=0.6, zorder=1)
        for sg in (-1, 1):
            ax.axhline(
                sg * MARGIN,
                color="#b03a2e",
                lw=0.7,
                ls=":",
                zorder=1,
                label=r"$\pm0.095$ margin" if sg == 1 else None,
            )  # relevance margin
        tops = {}
        for t, s in sty.items():
            x = np.array([fd[t]["x_c2hat_realised"][c] for c in LV]) * s["off"]
            d = [fd[t]["combos"][k][c] for c in LV]
            mu = np.array([v["Dbar"] for v in d])
            lo = np.array([v["ci95"][0] for v in d])
            hi = np.array([v["ci95"][1] for v in d])
            ax.errorbar(
                x,
                mu,
                yerr=[mu - lo, hi - mu],
                color=s["c"],
                marker=s["marker"],
                mfc=s["mfc"],
                ms=3.2,
                lw=s["lw"],
                elinewidth=s["lw"],
                ls=s["ls"],
                capsize=2,
                label=s["label"],
                zorder=2,
            )
            tops[t] = hi
        yhs = max(
            max(tops["tier0"][q], tops["tier0_rep"][q]) for q in (2, 3)
        )  # keep "high"/"stress" labels above the error bars
        for q, c in enumerate(LV):  # direct labels on the four A3 levels
            ha, dx = {"A3_star": ("right", -4), "A3_stress": ("left", 3)}.get(c, ("center", 0))
            yl = (
                yhs
                if c in ("A3_star", "A3_stress")
                else max(tops["tier0"][q], tops["tier0_rep"][q])
            )
            ax.annotate(
                NAMES[c],
                (sty["tier0"]["off"] * fd["tier0"]["x_c2hat_realised"][c], yl),
                xytext=(dx, 3),
                textcoords="offset points",
                ha=ha,
                va="bottom",
                fontsize=5.8,
                color="0.15",
            )
        ax.margins(y=0.16)
        ax.set_xscale("log")
        ax.set_xlim(0.035, 80)
        ax.set_title(f"{pair}, {'flow time' if m=='AF' else 'stretch'}", pad=2)
        if j == 0:
            ax.set_ylabel(r"$\bar{D}$", labelpad=1)
        if i == 1:
            ax.set_xlabel(r"realised $\hat{c}^2$ at the node", labelpad=1)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(
    h,
    l,
    frameon=False,
    loc="lower left",
    ncol=3,
    bbox_to_anchor=(0.03, 0.0),
    columnspacing=1.0,
    handlelength=1.8,
)
# right panel: SEPT/FIFO flow time only (exploratory)
rows_q = {r["key"]: r for r in csv.DictReader(open("out/confirm100/queueing.csv"))}
fit = json.load(open("out/confirm100/queueing_fit.json"))["combos"]["SEPT/FIFO|AF"]["fit"]
bx = fig.add_subplot(gs[:, 2])
cl, cc, cn = col, "#b5651d", "#2a7f62"


def pt(k):
    r = rows_q[k]
    return (
        float(r["x1_FIFO_AF_median"]) / 1000,
        float(r["SEPT/FIFO|AF|Dbar"]),
        1.96 * float(r["SEPT/FIFO|AF|se"]),
    )


xs = np.logspace(np.log10(0.9), np.log10(45), 50)
bx.plot(
    xs,
    fit["intercept"] + fit["slope_per_decade"] * np.log10(xs * 1000),
    color="0.75",
    lw=0.9,
    zorder=1,
)
bx.axhline(0, color="0.4", lw=0.6, zorder=1)
# label positions (x in s, y, alignment), joined to the markers by thin leader lines
TXT = {
    "load0.70": (1.5, -0.56, "left"),
    "load0.75": (2.2, -0.44, "left"),
    "load0.80": (3.5, -0.34, "left"),
    "load0.825": (2.0, 0.2, "right"),
    "load0.85": (3.6, 0.42, "right"),
    "load0.90": (10, 0.43, "center"),
    "m10": (12.5, 0.10, "left"),
    "m30": (10.5, -0.12, "center"),
    "m40": (6.3, 0.40, "center"),
    "m50": (5.4, -0.22, "center"),
    "nest0.7": (1.0, -0.2, "left"),
    "nest0.8": (1.7, 0.0, "right"),
}
LAB = {
    "load0.70": "0.70",
    "load0.75": "0.75",
    "load0.80": "0.80",
    "load0.825": "0.825",
    "load0.85": "0.85",
    "load0.90": "0.90",
    "m10": "m=10",
    "m30": "m=30",
    "m40": "m=40",
    "m50": "m=50",
    "nest0.7": "0.7",
    "nest0.8": "0.8",
}
groups = [
    (
        ["load0.70", "load0.75", "load0.80", "load0.825", "load0.85", "load0.90"],
        "o",
        cl,
        "same-mix load",
    ),
    (["m10", "m30", "m40", "m50"], "s", cc, "cores (load 0.9)"),
    (["nest0.7", "nest0.8"], "^", cn, "nested load"),
]
for ks, mk, c, lb in groups:
    for q, k in enumerate(ks):
        x, y, e = pt(k)
        bx.errorbar(
            x,
            y,
            yerr=e,
            color=c,
            marker=mk,
            ms=3.6,
            lw=0.9,
            capsize=1.8,
            ls="none",
            label=lb if q == 0 else None,
            zorder=3,
        )
        tx, ty, ha = TXT[k]
        bx.annotate(
            LAB[k],
            (x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=5.8,
            color="0.2",
            arrowprops=dict(arrowstyle="-", lw=0.4, color="0.55", shrinkA=1, shrinkB=2),
        )
x, y, e = pt("nest1.0")
bx.errorbar(
    x,
    y,
    yerr=e,
    color="0.5",
    marker="x",
    ms=4,
    lw=0.9,
    capsize=1.8,
    ls="none",
    label=r"$\chi=1.0$, critical load, excluded",
    zorder=3,
)
bx.annotate(
    r"$\chi=1.0$",
    (x, y + e),
    xytext=(0, 2),
    textcoords="offset points",
    ha="center",
    fontsize=5.8,
    color="0.4",
)
bx.set_xscale("log")
bx.set_xlim(0.9, 45)
bx.set_xticks([1, 3, 10, 30])
bx.set_xticklabels(["1", "3", "10", "30"])
bx.set_ylim(-0.62, 1.0)
bx.set_xlabel("FIFO median flow time, uniform (s)", labelpad=1)
bx.set_ylabel(r"$\bar{D}$", labelpad=1)
bx.set_title("SEPT/FIFO, flow time vs FIFO queue", pad=2)
bx.legend(
    frameon=False,
    loc="upper left",
    fontsize=5.8,
    handletextpad=0.3,
    borderaxespad=0.2,
    labelspacing=0.3,
)
fig.savefig("figures/dose2.pdf")
print("ok")
