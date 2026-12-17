"""Minimal slow Python reference (FIFO and RR-q only), used to catch translation errors in the C++ engine.

RR is eager: every quantum generates an event. Tie-breaking at equal time: completions, then arrivals,
then quantum expirations (ordered by (r, index)), then assignment from the head of the queue.
"""
from collections import deque
import numpy as np


def fifo(r, p, m):
    r = list(map(float, r))
    p = list(map(float, p))
    n = len(r)
    free = [0.0] * m
    c = [0.0] * n
    for i in range(n):  # r is sorted: job i starts on the core that frees up first
        k = min(range(m), key=lambda x: free[x])
        s = max(r[i], free[k])
        c[i] = s + p[i]
        free[k] = c[i]
    return np.array(c)


def rr(r, p, m, q):
    r = list(map(float, r))
    n = len(r)
    rem = list(map(float, p))
    c = [0.0] * n
    core = [None] * m  # (job, start, remaining at start)
    queue = deque()
    a = 0
    INF = float("inf")

    def ev(k):
        j, s, r0 = core[k]
        return (s + r0, True) if r0 <= q else (s + q, False)

    while True:
        times = [ev(k)[0] for k in range(m) if core[k]]
        T = min(r[a] if a < n else INF, min(times) if times else INF)
        if T == INF:
            break
        for k in range(m):
            if core[k] and ev(k)[1] and ev(k)[0] <= T:
                c[core[k][0]] = ev(k)[0]
                core[k] = None
        while a < n and r[a] <= T:
            queue.append(a)
            a += 1
        due = sorted([k for k in range(m) if core[k] and not ev(k)[1] and ev(k)[0] <= T],
                     key=lambda k: (r[core[k][0]], core[k][0]))
        for k in due:
            j, s, r0 = core[k]
            if queue:
                rem[j] = r0 - q
                queue.append(j)
                core[k] = None
            else:
                core[k] = (j, T, r0 - q)
        for k in range(m):
            if core[k] is None and queue:
                j = queue.popleft()
                core[k] = (j, T, rem[j])
    return np.array(c)
