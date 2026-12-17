"""100-instance confirmation: correct task lists, instance IDs and seeds disjoint from those already used, defaults of existing flags unchanged."""
import json, subprocess, sys
from faasburst import ROOT, run as R

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))
USED_INST = set(range(1, 21)) | set(FR["confirm_replica"]["instances"]) | set(range(1001, 1006)) | set(R.T1C_INSTANCES) | {9001, 9002}
USED_SEEDS = set(range(1, 21)) | set(FR["confirm_replica"]["seeds"]) | set(R.T1C_SEEDS)


def test_ranges_disjoint():
    assert R.C100_PILOT_INSTANCES == tuple(range(4001, 4021)) and R.C100_INSTANCES == tuple(range(5001, 5101)) and R.C100_SEEDS == (31, 32) and R.C100_PILOT_SEEDS == (30,)
    assert not (set(R.C100_PILOT_INSTANCES) | set(R.C100_INSTANCES)) & USED_INST and not set(R.C100_PILOT_INSTANCES) & set(R.C100_INSTANCES)
    assert not (set(R.C100_SEEDS) | set(R.C100_PILOT_SEEDS)) & USED_SEEDS


def test_pilot_tasks():
    ts = R.confirm100_pilot_tasks(FR)
    assert len(ts) == 20 * 1 * 10 and {t["instance"] for t in ts} == set(R.C100_PILOT_INSTANCES) and {t["seed"] for t in ts} == {30}
    assert {t["tier"] for t in ts} == {"C100p"}


def test_main_tasks():
    ts = R.confirm100_main_tasks(FR)
    assert len(ts) == 100 * 2 * 5 and {t["instance"] for t in ts} == set(R.C100_INSTANCES) and {t["seed"] for t in ts} == {31, 32}
    assert {t["label"] for t in ts} == {"A0", "A3_mild", "A3_med", "A3_star", "A3_stress"} and all(t["chi"] == 0.9 and t.get("m", 20) == 20 and t["tier"] == "C100" for t in ts)
    assert {t["alpha"] for t in ts if t["label"] == "A3_star"} == {FR["alpha_star"]} and {t["alpha"] for t in ts if t["label"] == "A3_mild"} == {16.0}


def test_ls_tasks():
    ts = R.confirm100_ls_tasks(FR)
    assert len(ts) == 100 * 2 * 2 * 2 and {t["scale_to"] for t in ts} == {0.80, 0.85} and {t["chi"] for t in ts} == {0.9}
    assert {t["label"] for t in ts} == {"A0", "A3_star"} and {t["tier"] for t in ts} == {"C100ls"} and {t["instance"] for t in ts} == set(R.C100_INSTANCES)


def test_m50_tasks():
    ts = R.confirm100_m50_tasks(FR)
    assert len(ts) == 100 * 2 * 2 and {t["m"] for t in ts} == {50} and {t["chi"] for t in ts} == {0.9} and {t["tier"] for t in ts} == {"C100m50"}
    assert {t["seed"] for t in ts} == {31, 32} and all(t["policies"] == R.POL6 for t in ts)


def test_existing_defaults_unchanged():
    assert len(R.tier2ls_tasks(FR)) == 20 * 2 * 2 * 3 and R.LS_LOADS == (0.75, 0.80, 0.85) and len(R.tier3_tasks(FR)) == 20 * 2 * 2 * 2
    assert R.tier2ls_tasks(FR)[0]["tier"] == "T2ls" and R.tier3_tasks(FR)[0]["tier"] == "T3"


def test_cli_flags_present():
    out = subprocess.run([sys.executable, "-m", "faasburst.run", "--help"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "--confirm100-pilot" in out and "--confirm100 " in out


# ---- remaining load / core-count cells ----
def test_ext_parts_tasks():
    exp = {"nested07": (400, {(0.7, 20, 0.7)}), "nested08": (400, {(0.8, 20, 0.8)}), "mf07": (400, {(0.9, 20, 0.7)}), "ls075": (400, {(0.9, 20, 0.75)}), "ls0825": (400, {(0.9, 20, 0.825)}),
           "chi10": (400, {(1.0, 20, 1.0)}), "m10": (400, {(0.9, 10, 0.9)}), "m3040": (800, {(0.9, 30, 0.9), (0.9, 40, 0.9)})}
    assert set(exp) == set(R.C100_EXT_PARTS)
    for part, (n, cells) in exp.items():
        ts = R.confirm100_tasks(FR, part)
        assert len(ts) == n and {(t["chi"], t.get("m", 20), t["chi_target"]) for t in ts} == cells, part
        assert {t["instance"] for t in ts} == set(R.C100_INSTANCES) and {t["seed"] for t in ts} == {31, 32} and {t["tier"] for t in ts} == {"C100" + part}
        assert {t["label"] for t in ts} == {"A0", "A3_star"} and all(t["policies"] == R.POL6 for t in ts)
        assert not {t["instance"] for t in ts} & USED_INST and not {t["seed"] for t in ts} & USED_SEEDS
    assert all(t.get("scale_to") is not None for p in ("mf07", "ls075", "ls0825") for t in R.confirm100_tasks(FR, p))
    assert all(t.get("scale_to") is None for p in ("nested07", "chi10", "m10") for t in R.confirm100_tasks(FR, p))


def test_ext_defaults_unchanged():
    import inspect
    assert 'default="main,ls,m50"' in inspect.getsource(R.main) and not set(R.C100_EXT_PARTS) & set(R.C100_PARTS)
    assert all("chi_target" not in t for t in R.confirm100_ls_tasks(FR) + R.confirm100_main_tasks(FR) + R.tier2ls_tasks(FR))
