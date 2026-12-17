"""Minimal tests for scripts/report_extra.py (pure functions)."""
import importlib.util, numpy as np
from faasburst import ROOT
sp = importlib.util.spec_from_file_location("report_extra", ROOT / "scripts/report_extra.py")
RE = importlib.util.module_from_spec(sp)
sp.loader.exec_module(RE)


def test_classify():
    s = 0.1
    assert RE.classify(0.2, 0.5, s) == "oltre +s" and RE.classify(-0.5, -0.2, s) == "oltre -s"
    assert RE.classify(-0.05, 0.05, s) == "equivalente" and RE.classify(-0.2, 0.05, s) == "indeterminato"


def test_boot_ci_reproducible_and_covers_mean():
    x = np.linspace(-1, 1, 20) + 0.5
    a = RE.boot_ci(x)
    assert a == RE.boot_ci(x) and a[0] < x.mean() < a[1]


def test_verdict():
    d = {k: 0.1 for k in ("a", "b")}
    assert RE.verdict({"a": -0.5, "b": -0.5}, d)[0].startswith("supportata") and RE.verdict({"a": 0.5, "b": -0.5}, d)[0].startswith("respinta")
    assert RE.verdict({"a": 0.05, "b": -0.05}, d)[0].startswith("respinta") and RE.verdict({"a": -0.5, "b": 0.0}, d)[0] == "parziale/mista"
