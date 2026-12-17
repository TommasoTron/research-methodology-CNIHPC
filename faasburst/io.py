"""Binary I/O for the engine (FBIN1 / FBOU1 formats) and a wrapper around the faassim CLI."""
import os, subprocess, tempfile
import numpy as np
import pandas as pd
from . import ENGINE

POLICIES = ["FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT", "SEPTM", "SEPTME"]


def write_input(path, r, f, p, m):
    r = np.ascontiguousarray(r, dtype="<f8")
    f = np.ascontiguousarray(f, dtype="<i4")
    p = np.ascontiguousarray(p, dtype="<f8")
    assert len(r) == len(f) == len(p)
    if len(r) > 1 and np.any(np.diff(r) < 0):
        raise ValueError("r must be sorted")
    with open(path, "wb") as fh:
        fh.write(b"FBIN1")
        fh.write(np.uint64(len(r)).tobytes())
        fh.write(np.int32(m).tobytes())
        fh.write(r.tobytes())
        fh.write(f.tobytes())
        fh.write(p.tobytes())


def read_input(path):
    with open(path, "rb") as fh:
        assert fh.read(5) == b"FBIN1"
        n = int(np.frombuffer(fh.read(8), "<u8")[0])
        m = int(np.frombuffer(fh.read(4), "<i4")[0])
        r = np.frombuffer(fh.read(8 * n), "<f8")
        f = np.frombuffer(fh.read(4 * n), "<i4")
        p = np.frombuffer(fh.read(8 * n), "<f8")
    return r, f, p, m


def read_output(path):
    with open(path, "rb") as fh:
        assert fh.read(5) == b"FBOU1"
        n = int(np.frombuffer(fh.read(8), "<u8")[0])
        cols = [np.frombuffer(fh.read(8 * n), "<f8") for _ in range(5)]
    return dict(zip(["r", "p", "c", "F", "S"], cols))


def run_engine(in_path, policy, cores=None, quantum=10, window=1000, pmin=1.0, out_inv=None, brute=False, timeout=None,
               fmean=None):
    """Run faassim; returns (summary dict, per-invocation dict or None)."""
    with tempfile.TemporaryDirectory() as td:
        summ = os.path.join(td, "s.csv")
        cmd = [str(ENGINE), "--in", str(in_path), "--policy", policy, "--quantum", str(quantum),
               "--window", str(window), "--pmin", str(pmin), "--out-summary", summ]
        if cores:
            cmd += ["--cores", str(cores)]
        inv = out_inv
        if inv:
            cmd += ["--out-inv", inv]
        if brute:
            cmd += ["--brute"]
        if fmean is not None:  # per-function analytic mean (float64), required by SEPTM
            fp = os.path.join(td, "fmean.bin")
            np.ascontiguousarray(fmean, dtype="<f8").tofile(fp)
            cmd += ["--fmean", fp]
        subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
        s = pd.read_csv(summ, float_precision="round_trip").iloc[0].to_dict()
        out = read_output(inv) if inv else None
    return s, out


def simulate_arrays(r, f, p, m, policy, tmpdir=None, want_inv=True, **kw):
    """Convenience for tests: write the input to a temp dir, return (summary, per-invocation)."""
    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        ip = os.path.join(td, "in.bin"); op = os.path.join(td, "out.bin")
        write_input(ip, r, f, p, m)
        s, out = run_engine(ip, policy, out_inv=op if want_inv else None, **kw)
        if want_inv:
            out = {k: np.array(v) for k, v in read_output(op).items()}
    return s, out


def pct99(x):
    """Nearest-rank p99, as in the engine: sorted[ceil(0.99 n) - 1] with integer arithmetic."""
    x = np.sort(np.asarray(x))
    n = len(x)
    k = (99 * n + 99) // 100
    return x[k - 1]
