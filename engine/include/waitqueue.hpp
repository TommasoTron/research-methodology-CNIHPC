#pragma once
#include <deque>
#include <set>
#include "common.hpp"
namespace fb {
// Waiting-job containers. Interface: add_new, add_pre, refresh_func, begin_decision, peek, pop, size.
struct FifoQueue {
  const Instance& I; std::deque<int> q;
  explicit FifoQueue(const Instance& I_) : I(I_) {}
  void add_new(int i) { q.push_back(i); }
  void add_pre(int, double) {}
  void refresh_func(int) {}
  void begin_decision() {}
  bool peek(Key& k) { if (q.empty()) return false; k = {I.r[q.front()], I.r[q.front()], q.front()}; return true; }
  int pop() { int i = q.front(); q.pop_front(); return i; }
  size_t size() const { return q.size(); }
};
struct SptQueue {  // key = p (SPT) or p - e (SRPT)
  const Instance& I; std::set<Key> s; std::vector<double> e;
  explicit SptQueue(const Instance& I_) : I(I_), e(I_.n, 0.0) {}
  void add_new(int i) { s.insert({I.p[i], I.r[i], i}); }
  void add_pre(int i, double ex) { e[i] = ex; s.insert({I.p[i] - ex, I.r[i], i}); }
  void refresh_func(int) {}
  void begin_decision() {}
  bool peek(Key& k) { if (s.empty()) return false; k = *s.begin(); return true; }
  int pop() { int i = s.begin()->i; s.erase(s.begin()); return i; }
  size_t size() const { return s.size(); }
};
// Per-function grouping of never-run jobs (all share the same position), individual entries for preempted jobs,
// fallback class (position = global estimate) handled lazily.
template <class Est>
struct GroupQueue {
  const Instance& I; Est& est; size_t cnt = 0;
  std::vector<std::deque<int>> fifo; std::set<Key> own; std::set<std::pair<double, int>> fbn;
  std::vector<char> hstate; std::vector<Key> hkey;
  std::vector<std::vector<int>> prelist; std::vector<int> prepos, fbidx; std::vector<char> pstate; std::vector<double> pe; std::vector<Key> pkey;
  std::vector<int> fbpre; std::vector<Key> fbsorted; size_t fbp = 0;
  GroupQueue(const Instance& I_, Est& e_) : I(I_), est(e_), fifo(I_.nf), hstate(I_.nf, 0), hkey(I_.nf), prelist(I_.nf),
      prepos(I_.n, -1), fbidx(I_.n, -1), pstate(I_.n, 0), pe(I_.n, 0), pkey(I_.n) {}
  size_t size() const { return cnt; }
  void clear_head(int j) {
    if (hstate[j] == 1) own.erase(hkey[j]); else if (hstate[j] == 2) fbn.erase({hkey[j].r, hkey[j].i});
    hstate[j] = 0;
  }
  void set_head(int j) {
    clear_head(j);
    if (fifo[j].empty()) return;
    int i = fifo[j].front(); double pos;
    if (est.own(j, 0.0, pos)) { hkey[j] = {pos, I.r[i], i}; own.insert(hkey[j]); hstate[j] = 1; }
    else { hkey[j] = {0, I.r[i], i}; fbn.insert({I.r[i], i}); hstate[j] = 2; }
  }
  void add_new(int i) { int j = I.f[i]; bool was = fifo[j].empty(); fifo[j].push_back(i); if (was) set_head(j); cnt++; }
  void classify(int i) {
    int j = I.f[i]; double pos;
    if (est.own(j, pe[i], pos)) { pkey[i] = {pos, I.r[i], i}; own.insert(pkey[i]); pstate[i] = 1; }
    else { pstate[i] = 2; fbidx[i] = fbpre.size(); fbpre.push_back(i); }
  }
  void unclassify(int i) {
    if (pstate[i] == 1) own.erase(pkey[i]);
    else if (pstate[i] == 2) { int k = fbidx[i]; int last = fbpre.back(); fbpre[k] = last; fbidx[last] = k; fbpre.pop_back(); }
    pstate[i] = 0;
  }
  void add_pre(int i, double e) {
    int j = I.f[i]; pe[i] = e; prepos[i] = prelist[j].size(); prelist[j].push_back(i); classify(i); cnt++;
  }
  void drop_pre(int i) {
    int j = I.f[i]; unclassify(i); int k = prepos[i]; int last = prelist[j].back(); prelist[j][k] = last; prepos[last] = k; prelist[j].pop_back(); prepos[i] = -1;
  }
  void refresh_func(int j) {
    set_head(j);
    for (int i : prelist[j]) { unclassify(i); classify(i); }
  }
  void begin_decision() {
    fbsorted.clear(); fbp = 0;
    for (int i : fbpre) fbsorted.push_back({est.global_pos(pe[i]), I.r[i], i});
    std::sort(fbsorted.begin(), fbsorted.end());
  }
  // which: 0 own, 1 fbn, 2 fbsorted
  bool best(Key& k, int& which) {
    bool has = false;
    if (!own.empty()) { k = *own.begin(); which = 0; has = true; }
    if (!fbn.empty()) { Key c{est.global_pos(0.0), fbn.begin()->first, fbn.begin()->second}; if (!has || c < k) { k = c; which = 1; has = true; } }
    if (fbp < fbsorted.size()) { Key c = fbsorted[fbp]; if (!has || c < k) { k = c; which = 2; has = true; } }
    return has;
  }
  bool peek(Key& k) { int w = 0; Key kk{}; (void)kk; return best(k, w); }
  int pop() {
    Key k{}; int w = 0; best(k, w); int i = k.i, j = I.f[i]; cnt--;
    if (w == 2) fbp++;
    if (prepos[i] >= 0) { drop_pre(i); return i; }
    fifo[j].pop_front(); set_head(j); return i;
  }
};
}  // namespace fb
