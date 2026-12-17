"""Direct pure-Python port of engine/src/sim.cpp: FIFO, SEPT, SPT, RR-q, SERPT-W, SRPT.

Same semantics as the C++ engine: tie order at equal time (completions -> arrivals -> decision), key
(pos, r, i), SEPT estimator (TPT/NOC) and exact SERPT (Fenwick tree over compressed coordinates, window W
per function), grouped queues (GroupQueue) using heapq with lazy deletion in place of std::set.
Used only for the Python vs C++ CPU/energy comparison. numpy is used only for I/O and the final
metrics (`summary`), not inside the simulation.
"""
import heapq
import math
from bisect import bisect_left
from collections import deque

INF = math.inf


# ---------------------------------------------------------------- estimators
class NullEst:
    def update(self, i):
        pass


class SeptEst:
    """SEPT (Alg. 2): unbounded history; per-function mean -> global mean -> 0."""
    def __init__(self, f, p, nf):
        self.f, self.p = f, p
        self.tpt = [0.0] * nf
        self.noc = [0] * nf
        self.gtpt = 0.0
        self.gnoc = 0

    def update(self, i):
        j = self.f[i]
        pi = self.p[i]
        self.tpt[j] += pi
        self.noc[j] += 1
        self.gtpt += pi
        self.gnoc += 1

    def own(self, j, e):
        return self.tpt[j] / self.noc[j] if self.noc[j] > 0 else None

    def global_pos(self, e):
        return self.gtpt / self.gnoc if self.gnoc > 0 else 0.0

    def pos(self, j, e):
        x = self.own(j, e)
        return x if x is not None else self.global_pos(e)


class SeptMeanEst:
    """SEPTM (exploratory, oracle): priority = ANALYTIC mean of the function's duration distribution (fmean).

    SEPTME (sensitivity): priority = empirical mean of p over all invocations of the function in the instance.
    """
    def __init__(self, f, p, nf, fmean=None):
        if fmean is not None:  # SEPTM: analytic mean passed by the caller
            self.mean = [float(x) for x in fmean[:nf]]
            return
        s = [0.0] * nf
        c = [0] * nf
        for i in range(len(f)):
            s[f[i]] += p[i]
            c[f[i]] += 1
        self.mean = [s[j] / c[j] if c[j] > 0 else 0.0 for j in range(nf)]  # SEPTME: empirical mean

    def update(self, i):
        pass

    def own(self, j, e):
        return self.mean[j]

    def global_pos(self, e):
        return 0.0

    def pos(self, j, e):
        return self.mean[j]


class _Fen:
    __slots__ = ("s", "c", "n")

    def __init__(self, n):
        self.s = [0.0] * (n + 1)
        self.c = [0] * (n + 1)
        self.n = n + 1

    def add(self, k, v, d):
        s, c, n = self.s, self.c, self.n
        k += 1
        while k < n:
            s[k] += v
            c[k] += d
            k += k & -k

    def prefix(self, k):
        s, c = self.s, self.c
        sm = 0.0
        ct = 0
        while k > 0:
            sm += s[k]
            ct += c[k]
            k -= k & -k
        return sm, ct


class SerptEst:
    """SERPT-RE-LIM (Alg. 3): window W per function, global fallback = union of the windows.

    Exact: Fenwick trees over compressed coordinates.
    """
    def __init__(self, f, p, nf, W):
        self.f, self.p, self.W = f, p, W
        n = len(p)
        fv = [[] for _ in range(nf)]
        for i in range(n):
            fv[f[i]].append(p[i])
        self.fvals = [sorted(set(v)) for v in fv]
        self.fen = [_Fen(len(v)) for v in self.fvals]
        self.gvals = sorted(set(p))
        self.gfen = _Fen(len(self.gvals))
        self.coord = [bisect_left(self.fvals[f[i]], p[i]) for i in range(n)]
        self.gcoord = [bisect_left(self.gvals, p[i]) for i in range(n)]
        self.q = [deque() for _ in range(nf)]
        self.tsum = [0.0] * nf
        self.tcnt = [0] * nf
        self.gsum = 0.0
        self.gcnt = 0

    def _add(self, i, d):
        j = self.f[i]
        v = d * self.p[i]
        self.fen[j].add(self.coord[i], v, d)
        self.tsum[j] += v
        self.tcnt[j] += d
        self.gfen.add(self.gcoord[i], v, d)
        self.gsum += v
        self.gcnt += d

    def update(self, i):
        j = self.f[i]
        self._add(i, 1)
        q = self.q[j]
        q.append(i)
        if len(q) > self.W:
            self._add(q.popleft(), -1)

    def own(self, j, e):
        sm = self.tsum[j]
        ct = self.tcnt[j]
        if e > 0:
            ps, pc = self.fen[j].prefix(bisect_left(self.fvals[j], e))
            sm -= ps
            ct -= pc
        return (sm - e * ct) / ct if ct > 0 else None

    def global_pos(self, e):
        sm = self.gsum
        ct = self.gcnt
        if e > 0:
            ps, pc = self.gfen.prefix(bisect_left(self.gvals, e))
            sm -= ps
            ct -= pc
        return (sm - e * ct) / ct if ct > 0 else 0.0

    def pos(self, j, e):
        x = self.own(j, e)
        return x if x is not None else self.global_pos(e)


# ---------------------------------------------------------------- queues
class FifoQueue:
    def __init__(self, r, f, p, nf):
        self.r = r
        self.q = deque()

    def add_new(self, i):
        self.q.append(i)

    def refresh_func(self, j):
        pass

    def begin_decision(self):
        pass

    def peek(self):
        if not self.q:
            return None
        i = self.q[0]
        return (self.r[i], self.r[i], i)

    def pop(self):
        return self.q.popleft()

    def __len__(self):
        return len(self.q)


class SptQueue:
    """Key p (SPT) or p - e (SRPT); a heap, no arbitrary removal."""
    def __init__(self, r, f, p, nf):
        self.r, self.p = r, p
        self.h = []

    def add_new(self, i):
        heapq.heappush(self.h, (self.p[i], self.r[i], i))

    def add_pre(self, i, e):
        heapq.heappush(self.h, (self.p[i] - e, self.r[i], i))

    def refresh_func(self, j):
        pass

    def begin_decision(self):
        pass

    def peek(self):
        return self.h[0] if self.h else None

    def pop(self):
        return heapq.heappop(self.h)[2]

    def __len__(self):
        return len(self.h)


class GroupQueue:
    """Per function: FIFO queue of never-run jobs (same position, only the head counts) plus individual
    preempted jobs; the fallback class (position = global estimate) is handled lazily.
    Heaps with lazy deletion (per-job version) replace std::set.
    """
    def __init__(self, r, f, p, nf, est):
        n = len(p)
        self.r, self.f, self.p, self.est = r, f, p, est
        self.cnt = 0
        self.fifo = [deque() for _ in range(nf)]
        self.own = []
        self.own_ver = [0] * n      # entries (pos, r, i, ver); valid if own_ver[i] == ver (0 = absent)
        self.fbn = []
        self.fbn_ver = [0] * n      # entries (r, i, ver)
        self.hstate = [0] * nf
        self.head = [-1] * nf
        self.prelist = [[] for _ in range(nf)]
        self.prepos = [-1] * n
        self.fbidx = [-1] * n
        self.pstate = [0] * n
        self.pe = [0.0] * n
        self.fbpre = []
        self.fbsorted = []
        self.fbp = 0
        self.ver = 0

    def __len__(self):
        return self.cnt

    def _own_ins(self, pos, i):
        self.ver += 1
        self.own_ver[i] = self.ver
        heapq.heappush(self.own, (pos, self.r[i], i, self.ver))

    def _clear_head(self, j):
        h = self.hstate[j]
        if h == 1:
            self.own_ver[self.head[j]] = 0
        elif h == 2:
            self.fbn_ver[self.head[j]] = 0
        self.hstate[j] = 0

    def _set_head(self, j):
        self._clear_head(j)
        fq = self.fifo[j]
        if not fq:
            return
        i = fq[0]
        pos = self.est.own(j, 0.0)
        self.head[j] = i
        if pos is not None:
            self._own_ins(pos, i)
            self.hstate[j] = 1
        else:
            self.ver += 1
            self.fbn_ver[i] = self.ver
            heapq.heappush(self.fbn, (self.r[i], i, self.ver))
            self.hstate[j] = 2

    def add_new(self, i):
        j = self.f[i]
        was = not self.fifo[j]
        self.fifo[j].append(i)
        if was:
            self._set_head(j)
        self.cnt += 1

    def _classify(self, i):
        pos = self.est.own(self.f[i], self.pe[i])
        if pos is not None:
            self._own_ins(pos, i)
            self.pstate[i] = 1
        else:
            self.pstate[i] = 2
            self.fbidx[i] = len(self.fbpre)
            self.fbpre.append(i)

    def _unclassify(self, i):
        if self.pstate[i] == 1:
            self.own_ver[i] = 0
        elif self.pstate[i] == 2:
            k = self.fbidx[i]
            last = self.fbpre[-1]
            self.fbpre[k] = last
            self.fbidx[last] = k
            self.fbpre.pop()
        self.pstate[i] = 0

    def add_pre(self, i, e):
        j = self.f[i]
        self.pe[i] = e
        self.prepos[i] = len(self.prelist[j])
        self.prelist[j].append(i)
        self._classify(i)
        self.cnt += 1

    def _drop_pre(self, i):
        j = self.f[i]
        self._unclassify(i)
        pl = self.prelist[j]
        k = self.prepos[i]
        last = pl[-1]
        pl[k] = last
        self.prepos[last] = k
        pl.pop()
        self.prepos[i] = -1

    def refresh_func(self, j):
        self._set_head(j)
        for i in self.prelist[j]:
            self._unclassify(i)
            self._classify(i)

    def begin_decision(self):
        est, r, pe = self.est, self.r, self.pe
        self.fbsorted = sorted((est.global_pos(pe[i]), r[i], i) for i in self.fbpre)
        self.fbp = 0

    def _best(self):
        """Returns (key, source) with source 0 = own, 1 = fbn, 2 = fbsorted; None if empty."""
        h = self.own
        ov = self.own_ver
        while h and ov[h[0][2]] != h[0][3]:
            heapq.heappop(h)
        best = None
        if h:
            best = ((h[0][0], h[0][1], h[0][2]), 0)
        h = self.fbn
        fv = self.fbn_ver
        while h and fv[h[0][1]] != h[0][2]:
            heapq.heappop(h)
        if h:
            c = (self.est.global_pos(0.0), h[0][0], h[0][1])
            if best is None or c < best[0]:
                best = (c, 1)
        if self.fbp < len(self.fbsorted):
            c = self.fbsorted[self.fbp]
            if best is None or c < best[0]:
                best = (c, 2)
        return best

    def peek(self):
        b = self._best()
        return b[0] if b else None

    def pop(self):
        (pos, r, i), w = self._best()
        self.cnt -= 1
        if w == 2:
            self.fbp += 1
        if self.prepos[i] >= 0:
            self._drop_pre(i)
            return i
        j = self.f[i]
        self.fifo[j].popleft()
        self._set_head(j)
        return i


# ---------------------------------------------------------------- simulators
def _sim_nonpre(r, f, p, m, wq, est):
    n = len(r)
    c = [0.0] * n
    run = []
    a = 0
    events = 0
    maxw = 0
    while True:
        nA = r[a] if a < n else INF
        nF = min((x[0] for x in run), default=INF)
        T = min(nA, nF)
        if T == INF:
            break
        events += 1
        done = []
        if nF <= T:
            keep = []
            for x in run:
                if x[0] <= T:
                    done.append(x[1])
                    c[x[1]] = x[0]
                else:
                    keep.append(x)
            run = keep
            done.sort()
        for i in done:
            est.update(i)
            wq.refresh_func(f[i])
        while a < n and r[a] <= T:
            wq.add_new(a)
            a += 1
        if len(wq) > maxw:
            maxw = len(wq)
        while len(run) < m and len(wq) > 0:
            wq.begin_decision()
            i = wq.pop()
            run.append((T + p[i], i))
    return c, events, maxw


def _sim_pre(r, f, p, m, wq, est, runpos):
    n = len(r)
    c = [0.0] * n
    run = []  # entries [i, start, exec0, finish]
    exec_ = [0.0] * n
    a = 0
    events = 0
    maxw = 0
    while True:
        nA = r[a] if a < n else INF
        nF = min((x[3] for x in run), default=INF)
        T = min(nA, nF)
        if T == INF:
            break
        events += 1
        done = []
        if nF <= T:
            keep = []
            for x in run:
                if x[3] <= T:
                    done.append(x[0])
                    c[x[0]] = x[3]
                else:
                    keep.append(x)
            run = keep
            done.sort()
        for i in done:
            est.update(i)
            wq.refresh_func(f[i])
        while a < n and r[a] <= T:
            wq.add_new(a)
            a += 1
        if len(wq) > maxw:
            maxw = len(wq)
        if len(wq) == 0:
            continue
        wq.begin_decision()
        rc = []
        for x in run:
            i = x[0]
            e = x[2] + (T - x[1])
            rc.append(((runpos(i, e), r[i], i), x, e))
        rc.sort(key=lambda t: t[0])
        nrun = []
        ri = 0
        nrc = len(rc)
        while len(nrun) < m:
            wk = wq.peek()
            hw = wk is not None
            hr = ri < nrc
            if not hw and not hr:
                break
            if hr and (not hw or rc[ri][0] < wk):
                nrun.append(rc[ri][1])
                ri += 1
            else:
                i = wq.pop()
                e = exec_[i]
                nrun.append([i, T, e, T + (p[i] - e)])
        for k in range(ri, nrc):
            x = rc[k][1]
            exec_[x[0]] = rc[k][2]
            wq.add_pre(x[0], rc[k][2])
        run = nrun
    return c, events, maxw


def _sim_rr(r, f, p, m, q):
    n = len(r)
    c = [0.0] * n
    rem = list(p)
    a = 0
    events = 0
    maxw = 0
    busy = [False] * m
    job = [-1] * m
    start = [0.0] * m
    rem0 = [0.0] * m
    finish = [INF] * m
    kq = [1] * m
    queue = deque()
    while True:
        nA = r[a] if a < n else INF
        nE = INF
        qe = bool(queue)
        for k in range(m):
            if busy[k]:
                if finish[k] < nE:
                    nE = finish[k]
                if qe:
                    t = start[k] + kq[k] * q
                    if t < nE:
                        nE = t
        T = min(nA, nE)
        if T == INF:
            break
        events += 1
        for k in range(m):
            if busy[k] and finish[k] <= T:
                c[job[k]] = finish[k]
                busy[k] = False
        while a < n and r[a] <= T:
            queue.append(a)
            a += 1
        if len(queue) > maxw:
            maxw = len(queue)
        if queue:
            due = []
            for k in range(m):
                if busy[k]:
                    kk = max(1, math.ceil((T - start[k]) / q))
                    while start[k] + kk * q < T:
                        kk += 1
                    while kk > 1 and start[k] + (kk - 1) * q >= T:
                        kk -= 1
                    kq[k] = kk
                    if start[k] + kk * q <= T:
                        due.append(k)
            due.sort(key=lambda k: (r[job[k]], job[k]))
            for k in due:
                if queue:
                    rem[job[k]] = rem0[k] - kq[k] * q
                    queue.append(job[k])
                    busy[k] = False
                else:
                    kq[k] += 1
        for k in range(m):
            if not busy[k] and queue:
                i = queue.popleft()
                busy[k] = True
                job[k] = i
                start[k] = T
                rem0[k] = rem[i]
                finish[k] = T + rem[i]
                kq[k] = 1
    return c, events, maxw


def simulate(r, f, p, m, policy, quantum=10.0, window=1000, fmean=None):
    """r (sorted), f (function id, 0..nf-1), p: Python sequences. Returns (c, events, max_waiting), c a list of floats."""
    r = list(map(float, r))
    f = list(map(int, f))
    p = list(map(float, p))
    nf = (max(f) + 1) if f else 0
    if policy == "RR":
        return _sim_rr(r, f, p, int(m), float(quantum))
    if policy == "FIFO":
        return _sim_nonpre(r, f, p, m, FifoQueue(r, f, p, nf), NullEst())
    if policy == "SPT":
        return _sim_nonpre(r, f, p, m, SptQueue(r, f, p, nf), NullEst())
    if policy == "SEPT":
        e = SeptEst(f, p, nf)
        return _sim_nonpre(r, f, p, m, GroupQueue(r, f, p, nf, e), e)
    if policy in ("SEPTM", "SEPTME"):
        if policy == "SEPTM" and fmean is None:
            raise ValueError("SEPTM needs fmean")
        e = SeptMeanEst(f, p, nf, fmean if policy == "SEPTM" else None)
        return _sim_nonpre(r, f, p, m, GroupQueue(r, f, p, nf, e), e)
    if policy == "SRPT":
        return _sim_pre(r, f, p, m, SptQueue(r, f, p, nf), NullEst(), lambda i, ex: p[i] - ex)
    if policy == "SERPT":
        e = SerptEst(f, p, nf, int(window))
        return _sim_pre(r, f, p, m, GroupQueue(r, f, p, nf, e), e, lambda i, ex: e.pos(f[i], ex))
    raise ValueError(policy)


# ---------------------------------------------------------------- metrics (numpy, as in engine/src/metrics.cpp)
def summary(r, f, p, c, pmin=1.0):
    import numpy as np
    r = np.asarray(r, float)
    f = np.asarray(f, np.int64)
    p = np.asarray(p, float)
    c = np.asarray(c, float)
    n = len(r)
    LD = np.longdouble
    F = c - r
    pp = np.where(p > pmin, p, pmin)
    S = F / pp
    out = dict(n=n, AF=float(F.astype(LD).sum() / n), AS=float(S.astype(LD).sum() / n), makespan=float(c.max()))
    nf = int(f.max()) + 1
    cnt = np.bincount(f, minlength=nf)
    fsum = np.bincount(f, weights=F, minlength=nf)
    psum = np.bincount(f, weights=pp, minlength=nf)
    praw = np.bincount(f, weights=p, minlength=nf)
    act = cnt > 0
    out["FF"] = float((fsum[act] / cnt[act]).mean())
    out["FS"] = float((fsum[act] / psum[act]).mean())

    def p99(v):
        v = np.sort(v)
        k = (99 * len(v) + 99) // 100  # nearest rank
        return float(v[k - 1]) if len(v) else 0.0

    out["F99"] = p99(F)
    out["S99"] = p99(S)
    out["medS"] = float(np.sort(S)[(n + 1) // 2 - 1])
    ids = np.nonzero(act)[0]
    order = sorted(ids, key=lambda j: (-(praw[j] / cnt[j]), j))
    kt = (len(ids) + 9) // 10  # top decile of functions by mean p
    top = np.zeros(nf, bool)
    top[order[:kt]] = True
    Ft = F[top[f]]
    out["AF_top"] = float(Ft.astype(LD).sum() / len(Ft)) if len(Ft) else 0.0
    out["F99_top"] = p99(Ft)
    return out
