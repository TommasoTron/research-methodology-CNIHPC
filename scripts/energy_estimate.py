"""Energy (kWh) and CO2e (g) estimate for the project's computation, using the Green Algorithms formula
(Lannelongue et al., Adv. Sci. 2021, eq. 1 and 3):  E = t (n_c P_c u_c + n_m P_m) PUE 1e-3,  C = E CI.

Reads run logs and timings only; writes out/energy/energy_estimate.json and energy_table.md. The raw
timing inputs
(out/logs/*.time, out/rerun_p6/, out/archive_7pct/) were produced on the original machine and are
not part of this repo,
so the script is kept as documentation of the method and the shipped JSON is its result.
Usage: nice -n 19 python scripts/energy_estimate.py [--py-ratio 50]
"""

import argparse, json, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")

# Parameters
TDP_W, N_CORES = 28.0, 8  # AMD Ryzen AI 7 350: default TDP 28 W (configurable 15-54 W), 8 cores
TDP_MAX_W = 54.0  # upper configurable TDP, sensitivity
PM_W_PER_GB = 0.3725  # Green Algorithms
PUE = 1.0  # laptop (Green Algorithms uses PUE=1)
UC = 1.0  # conservative
RAM_GB, RAM_GB_UP = 1.6, 6.0  # max RSS and an upper bound
CI = {"Svezia 2024": 34.91, "Italia 2024": 281.4, "Mondo 2024": 471.08}  # gCO2e/kWh, Ember via OWID
PEREIRA = {"energy": 75.88 / 1.34, "time": 71.90 / 1.56}  # Python/C++, Tab. 4 Pereira 2021
UTIL = 0.0  # filled in below: measured mean utilisation (Tier 0: 381%)


def tsec(s):
    p = [float(x) for x in s.split(":")]
    return sum(v * 60**i for i, v in enumerate(reversed(p)))


def gnu_time(name):
    d = {}
    for l in open(os.path.join(OUT, "logs", name + ".log")):
        l = l.strip()
        if l.startswith("User time"):
            d["user"] = float(l.split(":")[1])
        elif l.startswith("System time"):
            d["sys"] = float(l.split(":")[1])
        elif l.startswith("Elapsed"):
            d["wall"] = tsec(l.split("):")[1].strip())
        elif l.startswith("Maximum resident"):
            d["rss_gb"] = float(l.split(":")[1]) / 1e6
    return d


def bash_time(name):
    d = {}
    for l in open(
        os.path.join(
            OUT,
            "logs",
            name
            + (".time" if os.path.exists(os.path.join(OUT, "logs", name + ".time")) else ".log"),
        )
    ):
        k = l.split()
        if not k:
            continue
        if k[0] in ("real", "user", "sys"):
            m, s = k[1].split("m")
            d[k[0]] = float(m) * 60 + float(s.rstrip("s"))
    return d


OLD = os.path.join(
    OUT, "archive_7pct", "energy", "energy_estimate.json"
)  # earlier estimate (7-percentile model); its raw logs were overwritten by the rerun
L19, L24, L25 = "19-21 nov (7 pct)", "24 nov (6 pct, rerun)", "25 nov (verifiche)"


def read_timings():
    """out/rerun_p6/timings.txt -> {name: [seconds, ...]} (a name can appear twice if the last part
    of the pipeline was rerun)."""
    d = {}
    for l in open(os.path.join(OUT, "rerun_p6", "timings.txt")):
        k = l.split()
        if len(k) > 3 and k[1].startswith("rc=") and k[3] == "s":
            d.setdefault(k[0], []).append(float(k[2]))
    return d


def fifo_wall(d):
    return sum(
        sum(json.load(open(os.path.join(OUT, d, v, "result.json")))["runtime_s"].values())
        for v in os.listdir(os.path.join(OUT, d))
        if os.path.exists(os.path.join(OUT, d, v, "result.json"))
    )


def gnu_time_path(path):
    d = {}
    for l in open(path):
        l = l.strip()
        if l.startswith("User time"):
            d["user"] = float(l.split(":")[1])
        elif l.startswith("System time"):
            d["sys"] = float(l.split(":")[1])
        elif l.startswith("Elapsed"):
            d["wall"] = tsec(l.split("):")[1].strip())
    return d


def engine_cpu(tier):
    return float(pd.read_csv(os.path.join(OUT, tier, "summary.csv"), usecols=["cpu_s"]).cpu_s.sum())


def build():
    """Earlier strata are frozen rows from out/archive_7pct/energy/energy_estimate.json (real times;
    the original
    out/logs/tier*.log were overwritten). Later strata come from timings.txt and the .time files."""
    old = json.load(open(OLD))
    util = old["parametri"]["utilizzo_misurato_tier0"]
    rss = old["parametri"]["rss_max_gb_tier0"]
    S = []  # (stratum, core_s, wall_s, engine_core_s, method, measured, level)

    def add(n, core, wall, eng, how, meas, lev=L24):
        S.append(
            dict(
                strato=n,
                core_s=core,
                wall_s=wall,
                engine_core_s=eng,
                metodo=how,
                misurato=meas,
                livello=lev,
            )
        )

    T = read_timings()
    w = lambda k: sum(T[k])
    u = f"x utilizzo {util:.2f} del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun)"
    cal = int(open(os.path.join(OUT, "rerun_p6", "cal.end")).read()) - int(
        open(os.path.join(OUT, "rerun_p6", "cal.start")).read()
    )
    pil = int(open(os.path.join(OUT, "rerun_p6", "pilot.end")).read()) - int(
        open(os.path.join(OUT, "rerun_p6", "pilot.start")).read()
    )
    add(
        "ricalibrazione (trace 2021, modello 6 pct)",
        float(cal),
        float(cal),
        0.0,
        f"wall {cal} s da cal.start/end x 1 core (IPOTESI 1 core); il controllo legacy non e' "
        "cronometrato (non contato)",
        False,
    )
    add(
        "pilota + delta (24/11)",
        pil * util,
        float(pil),
        engine_cpu("pilot"),
        f"wall {pil} s da pilot.start/end {u}",
        False,
    )
    add(
        "V2 (240 run, 24/11)",
        w("v2") * util,
        w("v2"),
        engine_cpu("v2"),
        f"wall {w('v2'):.0f} s (timings.txt) {u}",
        False,
    )
    add(
        "Tier 0 (24/11)",
        w("tier0") * util,
        w("tier0"),
        engine_cpu("tier0"),
        f"wall {w('tier0'):.0f} s (timings.txt) {u}",
        False,
    )
    add(
        "Tier 0 replica (24/11)",
        w("tier0_rep") * util,
        w("tier0_rep"),
        engine_cpu("tier0_rep"),
        f"wall {w('tier0_rep'):.0f} s {u}",
        False,
    )
    for n, key in (
        ("Tier 1", "tier1"),
        ("Tier 1b", "tier1b"),
        ("Tier 1b' (40 istanze, 1440 run)", "tier1c"),
        ("Tier 2", "tier2"),
        ("Tier 3", "tier3"),
    ):
        add(
            n + " (24/11)",
            w(key) * util,
            w(key),
            engine_cpu(key),
            f"wall {w(key):.0f} s {u}",
            False,
        )
    ev = [
        k
        for k in T
        if k
        not in ("v2", "tier0", "tier0_rep", "tier1", "tier1b", "tier1c", "tier2", "tier3", "tests")
    ]
    wev = sum(w(k) for k in ev)
    add(
        "estrazioni e valutazioni (data_log, *_eval, report_values, report_extra, figura)",
        float(wev),
        float(wev),
        0.0,
        f"somma wall {wev:.0f} s di {len(ev)} passi (timings.txt, report_extra e figura contati "
        "due volte) x 1 core (IPOTESI 1 core)",
        False,
    )
    wt = 81.56 + 83.25 + w("tests")
    add(
        "test pytest 24/11 (165 test x2 + 4 file)",
        wt * 4.0,
        wt,
        0.0,
        f"wall {wt:.0f} s (log pytest) x 4 processi (IPOTESI, come la riga del 19/11)",
        False,
    )
    fw = fifo_wall("fifo_test")
    add(
        "test di sensibilita' FIFO (fifo_test, 3 varianti, alpha vecchio)",
        fw * util,
        fw,
        0.0,
        f"runtime_s di result.json ({fw:.0f} s) {u}",
        False,
    )
    # Tier 1b' (7-percentile model): missing from the earlier table; real run of 67 s, summary.csv
    # in archive_7pct
    ec = float(
        pd.read_csv(
            os.path.join(OUT, "archive_7pct", "tier1c", "summary.csv"), usecols=["cpu_s"]
        ).cpu_s.sum()
    )
    add(
        "Tier 1b' 21/11 (modello 7 pct; omesso il 19/11)",
        67.0 * util,
        67.0,
        ec,
        f"wall 67 s (DECISIONS 44) {u}",
        False,
        L19,
    )
    # sensitivity to the new alpha (GNU time) and verification reruns
    d = os.path.join(OUT, "fifo_test_alpha_new")
    g = [gnu_time_path(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".time")]
    if g:
        add(
            "fifo_test a alpha nuovo (4 varianti, 25/11)",
            sum(x["user"] + x["sys"] for x in g),
            sum(x["wall"] for x in g),
            0.0,
            "user+sys (GNU time, out/fifo_test_alpha_new/*.time)",
            True,
            L25,
        )
    fz = bash_time_path(os.path.join(OUT, "logs", "rr_fuzz.time"))
    at = bash_time_path(os.path.join(OUT, "logs", "all_tests.time"))
    add(
        "riesecuzione fuzz + pytest completo x2 (25/11)",
        (fz["user"] + fz["sys"]) + 2 * (at["user"] + at["sys"]),
        fz["real"] + 2 * at["real"],
        0.0,
        "IPOTESI: stessi user+sys misurati il 19/11 (rr_fuzz.time, all_tests.time); pytest 2 volte "
        "(una per la correzione di test_tier1c)",
        False,
        L25,
    )
    old_rows = [dict(r, livello=L19) for r in old["strati"]]
    return old_rows, S, util, rss


def bash_time_path(path):
    d = {}
    for l in open(path):
        k = l.split()
        if k and k[0] in ("real", "user", "sys"):
            m, s = k[1].split("m")
            d[k[0]] = float(m) * 60 + float(s.rstrip("s"))
    return d


def energy(core_s, wall_s, tdp, ram, ci):
    pc = tdp / N_CORES
    kwh = (core_s * pc * UC + wall_s * ram * PM_W_PER_GB) * PUE / 3.6e6
    return kwh, kwh * ci


def load_ratio(cli):
    p = os.path.join(OUT, "energy", "py_vs_cpp.json")
    if os.path.exists(p):
        j = json.load(open(p))

        def find(o):
            if isinstance(o, dict):
                for k in (
                    "ratio_of_sums_sim",
                    "ratio_py_cpp",
                    "py_vs_cpp",
                    "ratio_median",
                    "median_ratio",
                    "ratio_time",
                    "ratio",
                    "time_ratio",
                ):
                    if isinstance(o.get(k), (int, float)):
                        return float(o[k]), k
                for v in o.values():
                    r = find(v)
                    if r:
                        return r
            return None

        r = find(j)
        if r:
            return r[0], f"out/energy/py_vs_cpp.json (chiave {r[1]})"
        print(
            "WARNING: py_vs_cpp.json has no recognised ratio key; using --py-ratio", file=sys.stderr
        )
    else:
        print(
            f"WARNING: out/energy/py_vs_cpp.json not found: using the placeholder --py-ratio={cli}",
            file=sys.stderr,
        )
    return cli, f"SEGNAPOSTO CLI ({cli})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--py-ratio",
        type=float,
        default=50.0,
        help="Python/C++ engine time ratio, used if py_vs_cpp.json is missing",
    )
    a = ap.parse_args()
    OLDR, S, util, rss = build()
    ratio, rsrc = load_ratio(a.py_ratio)
    ci_main = CI["Svezia 2024"]
    scen = {
        "base": dict(tdp=TDP_W, ram=RAM_GB, mult=1.0),
        "alto (cTDP 54 W, RAM 6 GB)": dict(tdp=TDP_MAX_W, ram=RAM_GB_UP, mult=1.0),
        "motore Python (rapporto misurato)": dict(tdp=TDP_W, ram=RAM_GB, mult=ratio),
        "motore Python (Pereira energia)": dict(tdp=TDP_W, ram=RAM_GB, mult=PEREIRA["energy"]),
        "motore Python (Pereira tempo)": dict(tdp=TDP_W, ram=RAM_GB, mult=PEREIRA["time"]),
    }
    res = {
        "parametri": dict(
            TDP_W=TDP_W,
            N_CORES=N_CORES,
            P_core_W=TDP_W / N_CORES,
            PM_W_per_GB=PM_W_PER_GB,
            PUE=PUE,
            u_c=UC,
            RAM_GB=RAM_GB,
            RAM_GB_alto=RAM_GB_UP,
            CI_gCO2e_kWh=CI,
            utilizzo_misurato_tier0=util,
            py_ratio=ratio,
            py_ratio_fonte=rsrc,
            pereira_py_cpp=PEREIRA,
            rss_max_gb_tier0=rss,
        ),
        "strati": [],
        "totali": {},
    }
    tot = {s: dict(kwh=0.0, core_s=0.0) for s in scen}
    for s in OLDR:  # earlier rows: frozen values (same parameters and formulas)
        row = dict(s)
        for n in scen:
            tot[n]["kwh"] += row[n]["kwh"]
            tot[n]["core_s"] += row[n]["core_s"]
        res["strati"].append(row)
    for s in S:
        row = dict(s)
        row["motore_quota"] = s["engine_core_s"] / s["core_s"] if s["core_s"] else 0.0
        for n, c in scen.items():
            extra = s["engine_core_s"] * (c["mult"] - 1.0)
            core = s["core_s"] + extra
            wall = s["wall_s"] + extra / util
            kwh, _ = energy(core, wall, c["tdp"], c["ram"], ci_main)
            row[n] = dict(
                core_s=core,
                kwh=kwh,
                g_SE=kwh * CI["Svezia 2024"],
                g_IT=kwh * CI["Italia 2024"],
                g_WORLD=kwh * CI["Mondo 2024"],
            )
            tot[n]["kwh"] += kwh
            tot[n]["core_s"] += core
        res["strati"].append(row)
    for n in scen:
        k = tot[n]["kwh"]
        res["totali"][n] = dict(
            core_ore=tot[n]["core_s"] / 3600,
            kWh=k,
            **{"g_" + c.split()[0]: k * v for c, v in CI.items()},
        )
    ALL = res["strati"]
    res["totali"]["quota_misurata_core_s"] = sum(s["core_s"] for s in ALL if s["misurato"]) / sum(
        s["core_s"] for s in ALL
    )
    res["totali"]["quota_motore_core_s"] = sum(s["engine_core_s"] for s in ALL) / sum(
        s["core_s"] for s in ALL
    )
    lev = {}  # totals per level (base scenario) and scenarios per level
    for r in ALL:
        d = lev.setdefault(r["livello"], {n: 0.0 for n in scen} | {"core_s": 0.0})
        d["core_s"] += r["base"]["core_s"] if "base" in r else r["core_s"]
        for n in scen:
            d[n] += r[n]["kwh"]
    res["totali_per_livello"] = {
        k: dict(
            core_ore=v["core_s"] / 3600,
            kWh=v["base"],
            g_Svezia=v["base"] * CI["Svezia 2024"],
            g_Italia=v["base"] * CI["Italia 2024"],
            **{"kWh_" + n: v[n] for n in scen},
        )
        for k, v in lev.items()
    }
    res["nota"] = (
        "Livello 19-21 nov = lavoro realmente speso con il modello a 7 percentili (righe congelate "
        "da out/archive_7pct/energy/energy_estimate.json, piu' Tier 1b' del 21/11 omesso allora). "
        "Livello 24 nov = rerun completo con il modello paper-faithful (tempi da "
        "out/rerun_p6/timings.txt). Livello 25 nov = verifiche e sensibilita' a alpha nuovo. Il "
        "totale somma tutti i livelli."
    )
    os.makedirs(os.path.join(OUT, "energy"), exist_ok=True)
    json.dump(
        res,
        open(os.path.join(OUT, "energy", "energy_estimate.json"), "w"),
        indent=1,
        ensure_ascii=False,
    )

    L = [
        "# Stima energia e CO2e (generata da scripts/energy_estimate.py)",
        "",
        f"Formula Green Algorithms: E = t (n_c P_c u_c + n_m P_m) PUE. P_c = {TDP_W:g} W / "
        f"{N_CORES} core = {TDP_W/N_CORES:.2f} W per core-s di CPU (user+sys), "
        f"u_c = 1, P_m = {PM_W_PER_GB} W/GB su {RAM_GB} GB x tempo di orologio, PUE = 1. CI 2024: "
        f"Svezia {CI['Svezia 2024']}, Italia {CI['Italia 2024']}, mondo {CI['Mondo 2024']} "
        "gCO2e/kWh.",
        "",
        "| livello | strato | core-s | wall s | quota motore C++ | kWh | g CO2e (SE) | g CO2e (IT) "
        "| metodo |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in res["strati"]:
        b = r["base"]
        L.append(
            f"| {r['livello']} | {r['strato']}{'' if r['misurato'] else ' (*)'} | "
            f"{r['core_s']:.0f} | {r['wall_s']:.0f} | {r['motore_quota']*100:.0f}% | "
            f"{b['kwh']:.5f} | {b['g_SE']:.3f} | {b['g_IT']:.3f} | {r['metodo']} |"
        )
    t = res["totali"]["base"]
    L += (
        [
            f"| | **TOTALE** | {t['core_ore']*3600:.0f} | | "
            f"{res['totali']['quota_motore_core_s']*100:.0f}% | {t['kWh']:.5f} | "
            f"{t['g_Svezia']:.3f} | {t['g_Italia']:.3f} | |",
            "",
            "## Totali per livello (scenario base)",
            "",
            "| livello | core-ore | kWh | g CO2e SE | g CO2e IT |",
            "|---|---:|---:|---:|---:|",
        ]
        + [
            f"| {k} | {v['core_ore']:.2f} | {v['kWh']:.5f} | {v['g_Svezia']:.3f} | {v['g_Italia']:.3f} |"
            for k, v in res["totali_per_livello"].items()
        ]
        + [
            "",
            res["nota"],
            "",
            "(*) strato senza misura diretta (ipotesi nella colonna metodo).",
            f"Quota di core-s misurata direttamente: {res['totali']['quota_misurata_core_s']*100:.0f}%.",
            "",
            "## Scenari",
            "",
            "| scenario | core-ore | kWh | g CO2e SE | g CO2e IT | g CO2e mondo |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for n in scen:
        t = res["totali"][n]
        L.append(
            f"| {n} | {t['core_ore']:.2f} | {t['kWh']:.4f} | {t['g_Svezia']:.2f} | "
            f"{t['g_Italia']:.2f} | {t['g_Mondo']:.2f} |"
        )
    L += [
        "",
        f"Rapporto Python/C++ usato per il motore: {ratio:g} ({rsrc}). Letteratura (Pereira et al. "
        "2021, Tab. 4, normalizzato a C): "
        f"energia {PEREIRA['energy']:.1f} (75,88/1,34), tempo {PEREIRA['time']:.1f} (71,90/1,56). "
        "Lo scenario Python moltiplica solo i core-s del motore (cpu_s dei summary.csv) e aggiunge "
        "il tempo di orologio corrispondente (core-s / utilizzo medio).",
    ]
    open(os.path.join(OUT, "energy", "energy_table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
