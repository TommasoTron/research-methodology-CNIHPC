#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include "common.hpp"
#include "estimators.hpp"
#include "waitqueue.hpp"
namespace fb {
// Event order at equal time: completions, then arrivals, then the scheduling decision.
// Key tie-breaking: (position, release time, job index).
namespace {
struct RunNP { int i; double finish; };
template <class WQ, class Est>
SimResult sim_nonpre(const Instance& I, WQ& wq, Est& est) {
  size_t n = I.n; int m = I.m; SimResult R; R.c.assign(n, 0); std::vector<RunNP> run; std::vector<int> done; size_t a = 0;
  for (;;) {
    double nA = a < n ? I.r[a] : INF, nF = INF; for (auto& x : run) nF = std::min(nF, x.finish);
    double T = std::min(nA, nF); if (T == INF) break; R.events++;
    done.clear();
    for (size_t k = 0; k < run.size();) {
      if (run[k].finish <= T) { done.push_back(run[k].i); R.c[run[k].i] = run[k].finish; run[k] = run.back(); run.pop_back(); } else k++;
    }
    std::sort(done.begin(), done.end());  // UPDATE in order of job index (deterministic for simultaneous completions)
    for (int i : done) { est.update(i); wq.refresh_func(I.f[i]); }
    while (a < n && I.r[a] <= T) { wq.add_new((int)a); a++; }
    R.max_waiting = std::max<uint64_t>(R.max_waiting, wq.size());
    while ((int)run.size() < m && wq.size() > 0) { wq.begin_decision(); int i = wq.pop(); run.push_back({i, T + I.p[i]}); }
  }
  return R;
}
struct RunP { int i; double start, exec0, finish; };
template <class WQ, class Est, class RP>
SimResult sim_pre(const Instance& I, WQ& wq, Est& est, RP runpos) {
  size_t n = I.n; int m = I.m; SimResult R; R.c.assign(n, 0); std::vector<RunP> run, nrun; std::vector<int> done; std::vector<double> exec(n, 0.0); size_t a = 0;
  struct RC { Key key; RunP rec; double e; }; std::vector<RC> rc;
  for (;;) {
    double nA = a < n ? I.r[a] : INF, nF = INF; for (auto& x : run) nF = std::min(nF, x.finish);
    double T = std::min(nA, nF); if (T == INF) break; R.events++;
    done.clear();
    for (size_t k = 0; k < run.size();) {
      if (run[k].finish <= T) { done.push_back(run[k].i); R.c[run[k].i] = run[k].finish; run[k] = run.back(); run.pop_back(); } else k++;
    }
    std::sort(done.begin(), done.end());  // UPDATE in order of job index (deterministic for simultaneous completions)
    for (int i : done) { est.update(i); wq.refresh_func(I.f[i]); }
    while (a < n && I.r[a] <= T) { wq.add_new((int)a); a++; }
    R.max_waiting = std::max<uint64_t>(R.max_waiting, wq.size());
    if (wq.size() == 0) continue;
    wq.begin_decision(); rc.clear();
    for (auto& x : run) { double e = x.exec0 + (T - x.start); rc.push_back({Key{runpos(x.i, e), I.r[x.i], x.i}, x, e}); }
    std::sort(rc.begin(), rc.end(), [](const RC& u, const RC& v) { return u.key < v.key; });
    nrun.clear(); size_t ri = 0;
    while ((int)nrun.size() < m) {
      Key wk{}; bool hw = wq.peek(wk), hr = ri < rc.size();
      if (!hw && !hr) break;
      if (hr && (!hw || rc[ri].key < wk)) { nrun.push_back(rc[ri].rec); ri++; }
      else { int i = wq.pop(); double e = exec[i]; nrun.push_back({i, T, e, T + (I.p[i] - e)}); }
    }
    for (size_t k = ri; k < rc.size(); k++) { exec[rc[k].rec.i] = rc[k].e; wq.add_pre(rc[k].rec.i, rc[k].e); }
    run.swap(nrun);
  }
  return R;
}
// Literal Alg. 1 with linear scans (reference for tests)
template <class Est>
SimResult sim_brute(const Instance& I, Policy pol, Est& est) {
  size_t n = I.n; int m = I.m; SimResult R; R.c.assign(n, 0); std::vector<double> exec(n, 0.0);
  std::vector<RunP> run; std::vector<int> wait; size_t a = 0; bool pre = pol == Policy::SRPT || pol == Policy::SERPT;
  auto posf = [&](int i, double e) -> double {
    switch (pol) { case Policy::FIFO: return I.r[i]; case Policy::SPT: return I.p[i]; case Policy::SRPT: return I.p[i] - e;
      default: return est.pos(I.f[i], pol == Policy::SEPT ? 0.0 : e); }
  };
  struct C { Key key; bool wasrun; RunP rec; double e; };
  for (;;) {
    double nA = a < n ? I.r[a] : INF, nF = INF; for (auto& x : run) nF = std::min(nF, x.finish);
    double T = std::min(nA, nF); if (T == INF) break; R.events++;
    std::vector<int> done;
    for (size_t k = 0; k < run.size();) {
      if (run[k].finish <= T) { done.push_back(run[k].i); R.c[run[k].i] = run[k].finish; run.erase(run.begin() + k); } else k++;
    }
    std::sort(done.begin(), done.end());
    for (int i : done) est.update(i);
    while (a < n && I.r[a] <= T) { wait.push_back((int)a); a++; }
    R.max_waiting = std::max<uint64_t>(R.max_waiting, wait.size());
    if (wait.empty()) continue;
    std::vector<C> cand;
    for (int i : wait) { double e = exec[i]; cand.push_back({Key{posf(i, e), I.r[i], i}, false, {i, T, e, T + (I.p[i] - e)}, e}); }
    if (pre) for (auto& x : run) { double e = x.exec0 + (T - x.start); cand.push_back({Key{posf(x.i, e), I.r[x.i], x.i}, true, x, e}); }
    std::sort(cand.begin(), cand.end(), [](const C& u, const C& v) { return u.key < v.key; });
    size_t take = pre ? std::min<size_t>(m, cand.size()) : std::min<size_t>(m - run.size(), cand.size());
    std::vector<RunP> nrun; if (!pre) nrun = run;
    std::vector<int> nwait;
    for (size_t k = 0; k < cand.size(); k++) {
      if (k < take) nrun.push_back(cand[k].rec);
      else if (cand[k].wasrun) { exec[cand[k].rec.i] = cand[k].e; nwait.push_back(cand[k].rec.i); }
      else nwait.push_back(cand[k].rec.i);
    }
    run = nrun; wait = nwait;
  }
  return R;
}
SimResult sim_rr(const Instance& I, double q) {
  size_t n = I.n; int m = I.m; SimResult R; R.c.assign(n, 0);
  struct Core { bool busy = false; int i = -1; double start = 0, rem0 = 0, finish = INF; int64_t k = 1; };
  std::vector<Core> cores(m); std::deque<int> queue; std::vector<double> rem(I.p); size_t a = 0;
  for (;;) {
    double nA = a < n ? I.r[a] : INF, nE = INF;
    for (auto& c : cores) if (c.busy) { nE = std::min(nE, c.finish); if (!queue.empty()) nE = std::min(nE, c.start + (double)c.k * q); }
    double T = std::min(nA, nE); if (T == INF) break; R.events++;
    for (auto& c : cores) if (c.busy && c.finish <= T) { R.c[c.i] = c.finish; c.busy = false; }
    while (a < n && I.r[a] <= T) { queue.push_back((int)a); a++; }
    R.max_waiting = std::max<uint64_t>(R.max_waiting, queue.size());
    if (!queue.empty()) {
      std::vector<Core*> due;
      for (auto& c : cores) if (c.busy) {
        int64_t k = std::max<int64_t>(1, (int64_t)std::ceil((T - c.start) / q));
        while (c.start + (double)k * q < T) k++;
        while (k > 1 && c.start + (double)(k - 1) * q >= T) k--;
        c.k = k; if (c.start + (double)k * q <= T) due.push_back(&c);
      }
      std::sort(due.begin(), due.end(), [&](Core* x, Core* y) { if (I.r[x->i] != I.r[y->i]) return I.r[x->i] < I.r[y->i]; return x->i < y->i; });
      for (Core* c : due) {
        if (!queue.empty()) { rem[c->i] = c->rem0 - (double)c->k * q; queue.push_back(c->i); c->busy = false; }
        else c->k++;
      }
    }
    for (auto& c : cores) if (!c.busy && !queue.empty()) {
      int i = queue.front(); queue.pop_front(); c.busy = true; c.i = i; c.start = T; c.rem0 = rem[i]; c.finish = T + rem[i]; c.k = 1;
    }
  }
  return R;
}
}  // namespace
SimResult simulate(const Instance& I, const SimOptions& o) {
  if (o.policy == Policy::RR) return sim_rr(I, o.quantum);
  if (o.brute) {
    if (o.policy == Policy::SERPT) { SerptBruteEst e(I, o.window); return sim_brute(I, o.policy, e); }
    if (o.policy == Policy::SEPTM || o.policy == Policy::SEPTME) { SeptMeanEst e(I, o.policy == Policy::SEPTME); return sim_brute(I, o.policy, e); }
    SeptEst e(I); return sim_brute(I, o.policy, e);
  }
  switch (o.policy) {
    case Policy::FIFO: { FifoQueue q(I); NullEst e; return sim_nonpre(I, q, e); }
    case Policy::SPT: { SptQueue q(I); NullEst e; return sim_nonpre(I, q, e); }
    case Policy::SEPT: { SeptEst e(I); GroupQueue<SeptEst> q(I, e); return sim_nonpre(I, q, e); }
    case Policy::SEPTM: case Policy::SEPTME: { SeptMeanEst e(I, o.policy == Policy::SEPTME); GroupQueue<SeptMeanEst> q(I, e); return sim_nonpre(I, q, e); }
    case Policy::SRPT: { SptQueue q(I); NullEst e; return sim_pre(I, q, e, [&](int i, double ex) { return I.p[i] - ex; }); }
    case Policy::SERPT: { SerptEst e(I, o.window); GroupQueue<SerptEst> q(I, e); return sim_pre(I, q, e, [&](int i, double ex) { return e.pos(I.f[i], ex); }); }
    default: break;
  }
  throw std::runtime_error("bad policy");
}
}  // namespace fb
