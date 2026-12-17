"""Report figures (main.tex). Data: out/confirm100/report_values_c100.json (main100, rq3). Fig 1a: Azure 2021 trace (cached windows).
Run from faas-burst/:  nice python report/figs/make_report_figs.py
Writes report/figs/fig1a_trace2021.pdf, fig1b_intensity.pdf, fig3_rq1_forest.pdf, fig4a_load.pdf, fig4b_cores.pdf
(fig2_shared_vs_perfunction.tex is hand-written TikZ). Fig 1b is an ILLUSTRATION (synthetic), not a result."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "report/figs/"; CACHE = OUT + "trace2021_windows.npz"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "mathtext.default": "regular", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
C = json.load(open("out/confirm100/report_values_c100.json"))
BLUE, LIGHT, RED, GREY = "#1f5f99", "#8fb0d0", "#b03a2e", "0.88"
MARGIN = C["meta"]["margin"]   # log(1.1) = 0.0953
HALF, FULL = 3.1, 6.3
def plab(ax, t): ax.text(-0.13, 1.04, t, transform=ax.transAxes, fontweight="bold", fontsize=8.5, va="bottom", ha="left")

# ---------- Fig 1a: real arrivals, Azure 2021 (same selection as make_trace2021_fig.py; windows cached after first run)
if not os.path.exists(CACHE):
    from faasburst import calibration as Cb
    TRACE = "../data/azure2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt"; FZ = json.load(open("DESIGN_FREEZE.json"))
    series = Cb.load_trace(TRACE); keep = {k: t for k, t in series.items() if not Cb.is_periodic(t)}
    rng = np.random.default_rng(0); keys = list(keep); groups = []
    for _ in range(200):
        sel = [keys[i] for i in rng.choice(len(keys), size=min(20, len(keys)), replace=False)]
        if not (FZ["target_invH"] / 1.5 <= Cb.inv_H(keep, sel) <= FZ["target_invH"] * 1.5): continue
        v = Cb.aggregate_c2(keep, sel, 100)
        if np.isfinite(v): groups.append((v, sel))
    c2s = np.array([g[0] for g in groups]); res = {}
    for nm, target in (("med", FZ["c2_med"]), ("top", FZ["c2_p90"])):
        v, sel = groups[int(np.argmin(np.abs(c2s - target)))]
        t = np.sort(np.concatenate([keep[k] for k in sel])); m = np.floor(t / 60).astype(np.int64); cnt = np.bincount(m)
        ok = np.flatnonzero((cnt[:-2] >= 30) & (cnt[1:-1] >= 30) & (cnt[2:] >= 30)); m0 = int(np.random.default_rng(1).choice(ok))
        w = t[(t >= 60 * m0) & (t < 60 * (m0 + 3))] - 60 * m0
        res[nm + "_h"] = np.bincount(np.floor(w).astype(int), minlength=180)[:180]; res[nm + "_n"] = cnt[m0:m0 + 3]; res[nm + "_c2"] = v
    np.savez(CACHE, **res)
R = np.load(CACHE)
fig, axs = plt.subplots(2, 1, figsize=(HALF, 2.6), sharex=True)
for ax, nm, lab, c in zip(axs, ("med", "top"), ("median group", "most bursty group"), (LIGHT, BLUE)):
    ax.bar(np.arange(180) + 0.5, R[nm + "_h"], width=1.0, color=c, lw=0); ax.set_ylabel("calls / s")
    ax.set_title(f"{lab} (node-level $c^2$ = {float(R[nm + '_c2']):.1f})", loc="left", pad=2)
    for k in range(3):
        ax.text(60 * k + 30, ax.get_ylim()[1] * 0.95, f"{int(R[nm + '_n'][k])} calls", ha="center", va="top", fontsize=7, color="0.3")
        if k: ax.axvline(60 * k, color="0.45", ls="--", lw=0.6)
axs[1].set_xlim(0, 180); axs[1].set_xticks([0, 60, 120, 180]); axs[1].set_xlabel("time (s), three consecutive minutes"); plab(axs[0], "(a)")
fig.tight_layout(h_pad=0.5); fig.savefig(OUT + "fig1a_trace2021.pdf"); plt.close(fig)

# ---------- Fig 1b: ILLUSTRATION, same generator rule as the paper (Dirichlet weights over 60 one-second bins, high level alpha = 0.166)
rng = np.random.default_rng(11); cnt = np.array([180, 300, 240]); T = len(cnt); sec = np.arange(60 * T)
w = np.concatenate([rng.dirichlet(np.full(60, 0.166)) for _ in range(T)])
lam_b = np.repeat(cnt / 60, 60); lam_o = np.repeat(cnt, 60) * w
t_b = np.concatenate([60 * k + 60 * rng.random(n) for k, n in enumerate(cnt)])
t_o = np.concatenate([60 * k + rng.choice(60, n, p=w[60 * k:60 * k + 60]) + rng.random(n) for k, n in enumerate(cnt)])
fig, axs = plt.subplots(3, 1, figsize=(HALF, 2.6), sharex=True, gridspec_kw={"height_ratios": [0.8, 1.0, 1.4]})
ax = axs[0]; ax.bar(60 * np.arange(T) + 30, cnt, width=56, color="0.7")
for k, n in enumerate(cnt): ax.text(60 * k + 30, n * 0.5, f"{n}", ha="center", va="center", fontsize=7.5)
ax.set_title("2019 trace: calls per minute only", loc="left", pad=2); ax.set_yticks([]); ax.set_ylim(0, 340)
top = lam_o.max() * 1.08
for ax, lam, t, c, ttl in ((axs[1], lam_b, t_b, LIGHT, "base paper: Poisson, flat inside the minute"), (axs[2], lam_o, t_o, BLUE, "same counts, with bursts")):
    ax.bar(sec + 0.5, lam, width=1.0, color=c, lw=0); ax.plot(t, np.full(len(t), -0.07 * top), "|", color="0.25", ms=3.5, mew=0.4)
    ax.set_ylim(-0.14 * top, top); ax.set_ylabel("calls / s"); ax.set_title(ttl, loc="left", pad=2)
for ax in axs:
    for k in range(1, T): ax.axvline(60 * k, color="0.45", ls="--", lw=0.6)
plab(axs[0], "(b)"); axs[2].set_xlabel("time (s); ticks = single arrivals"); axs[2].set_xticks([0, 60, 120, 180]); axs[2].set_xlim(0, 180)
fig.tight_layout(h_pad=0.4); fig.savefig(OUT + "fig1b_intensity.pdf"); plt.close(fig)

# ---------- Fig 3: RQ1 forest plot, high level. main run (100, filled) + replication (20, open) + median level of main run (triangle)
keys = ["SEPT/FIFO|AF", "SEPT/FIFO|AS", "SERPT/RR-10|AF", "SERPT/RR-10|AS"]
lab = {"SEPT/FIFO|AF": "SEPT vs FIFO,\nflow time", "SEPT/FIFO|AS": "SEPT vs FIFO,\nstretch", "SERPT/RR-10|AF": "SERPT vs RR-10,\nflow time", "SERPT/RR-10|AS": "SERPT vs RR-10,\nstretch"}
fig, ax = plt.subplots(figsize=(3.9, 2.4)); ys = np.arange(len(keys))[::-1] * 1.0
for y, k in zip(ys, keys):
    d = C["main100"]["combos"][k]["delta_primary"]; ax.fill_between([-d, d], y - 0.42, y + 0.42, color=GREY, lw=0, zorder=0)
    for run, off, mk, mfc, c in (("main100", 0.14, "o", BLUE, BLUE), ("replication", -0.14, "s", "white", "0.35")):
        v = C[run]["combos"][k]; ax.errorbar(v["Dbar"], y + off, xerr=[[v["Dbar"] - v["ci95"][0]], [v["ci95"][1] - v["Dbar"]]], fmt=mk, mfc=mfc, color=c, ms=4.5, capsize=2, lw=1, zorder=3)
    ax.plot(C["main100"]["combos"][k]["med"]["Dbar"], y + 0.14, "^", mfc="white", mec="k", ms=5, mew=0.8, zorder=4)
ax.axvline(0, color="0.35", lw=0.7)
for s in (-1, 1): ax.axvline(s * MARGIN, color="k", ls="--", lw=0.7, zorder=1)
h = [plt.Line2D([], [], marker="o", color=BLUE, ls="-", ms=4.5, lw=1, label="main run (100)"),
     plt.Line2D([], [], marker="s", mfc="white", color="0.35", ls="-", ms=4.5, lw=1, label="replication (20)"),
     plt.Line2D([], [], marker="^", mfc="white", mec="k", color="none", ms=5, label="median level"),
     plt.Rectangle((0, 0), 1, 1, fc=GREY, ec="none", label=r"$\pm\delta$"),
     plt.Line2D([], [], color="k", ls="--", lw=0.8, label=r"$\pm$10% margin")]
ax.set_yticks(ys); ax.set_yticklabels([lab[k] for k in keys]); ax.set_xlabel(r"shift $\bar{D}$, uniform $\rightarrow$ high-level shared bursts"); ax.set_xlim(-0.2, 1.0); ax.set_ylim(-0.6, 3.6)
ax.text(0.01, 1.0, r"$\leftarrow$ advantage grows", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color="0.35")
ax.text(0.99, 1.0, r"shrinks $\rightarrow$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.35")
ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.24), ncol=3, columnspacing=0.7, handletextpad=0.4)
fig.tight_layout(); fig.savefig(OUT + "fig3_rq1_forest.pdf"); plt.close(fig)

# ---------- Fig 4: RQ3 (exploratory, post hoc). shift in flow time of SEPT/FIFO and SPT/FIFO, +-1.96 SE
def series(cells, pair):
    v = [C["rq3"][k][pair] for k in cells]; mu = np.array([q["Dbar"] for q in v]); se = 1.96 * np.array([q["se"] for q in v]); return mu, se
def panel(ax, x, cells, dx):
    for pair, c, mk, lb, o in (("SEPT/FIFO|AF", BLUE, "o", "SEPT/FIFO (estimated sizes)", -dx), ("SPT/FIFO|AF", "0.45", "s", "SPT/FIFO (true sizes)", dx)):
        mu, se = series(cells, pair); ax.errorbar(np.array(x) + o, mu, yerr=se, fmt=mk + "-", color=c, mfc=c if pair.startswith("SEPT") else "white", ms=4, capsize=2, lw=1, label=lb)
    ax.axhline(0, color="0.35", lw=0.7); ax.set_ylabel(r"flow-time shift $\bar{D}$")
loads = [("mixfixed0.70", 0.70), ("mixfixed0.75", 0.75), ("mixfixed0.80", 0.80), ("mixfixed0.825", 0.825), ("mixfixed0.85", 0.85), ("main0.90_m20", 0.90)]
fig, ax = plt.subplots(figsize=(HALF, 2.25)); panel(ax, [l for _, l in loads], [k for k, _ in loads], 0.003)
m, _ = series([k for k, _ in loads], "SEPT/FIFO|AF"); xs = [l for _, l in loads]; i = next(j for j in range(len(m) - 1) if m[j] < 0 <= m[j + 1])
zc = xs[i] + (0 - m[i]) * (xs[i + 1] - xs[i]) / (m[i + 1] - m[i]); print("SEPT/FIFO zero crossing (linear interp.):", round(zc, 3))
ax.axvline(zc, color="k", ls=":", lw=0.8); ax.text(zc + 0.004, -0.72, f"zero crossing\n$\\approx${zc:.2f}", fontsize=7, va="bottom")
plab(ax, "(a)"); ax.set_xlabel("load (20 cores)"); ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90]); ax.set_ylim(-0.8, 0.45); ax.legend(frameon=False, loc="upper left", fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig4a_load.pdf"); plt.close(fig)
cores = [("m10", 10), ("main0.90_m20", 20), ("m30", 30), ("m40", 40), ("m50", 50)]
fig, ax = plt.subplots(figsize=(HALF, 2.25)); panel(ax, [c for _, c in cores], [k for k, _ in cores], 0.8)
plab(ax, "(b)"); ax.set_xlabel("cores (load 0.9)"); ax.set_xticks([10, 20, 30, 40, 50]); ax.set_ylim(-0.3, 0.45); ax.legend(frameon=False, loc="upper right", fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig4b_cores.pdf"); plt.close(fig)
print("ok")
