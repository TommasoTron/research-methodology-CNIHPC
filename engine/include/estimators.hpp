#pragma once
#include <algorithm>
#include <deque>
#include <stdexcept>
#include "common.hpp"
namespace fb {
inline double serpt_value(double sum, int64_t cnt, double e) { return (sum - e * (double)cnt) / (double)cnt; }

struct NullEst {
  void update(int) {}
};
// SEPT (Alg. 2): unlimited history; per function mean -> global mean -> 0
struct SeptEst {
  const Instance& I; std::vector<double> tpt; std::vector<int64_t> noc; double gtpt = 0; int64_t gnoc = 0;
  explicit SeptEst(const Instance& I_) : I(I_), tpt(I_.nf, 0), noc(I_.nf, 0) {}
  void update(int i) { int j = I.f[i]; tpt[j] += I.p[i]; noc[j]++; gtpt += I.p[i]; gnoc++; }
  bool own(int j, double, double& pos) const { if (noc[j] > 0) { pos = tpt[j] / (double)noc[j]; return true; } return false; }
  double global_pos(double) const { return gnoc > 0 ? gtpt / (double)gnoc : 0.0; }
  double pos(int j, double e) const { double x; return own(j, e, x) ? x : global_pos(e); }
};
// SEPTM (EXPLORATORY, oracle): priority = ANALYTIC mean of the function's duration distribution (I.fmean, given with --fmean), constant.
// SEPTME (sensitivity): priority = empirical mean of p over ALL invocations of the function in the instance. No history, no global fallback.
struct SeptMeanEst {
  std::vector<double> mean;
  SeptMeanEst(const Instance& I, bool empirical) : mean(I.nf, 0.0) {
    if (!empirical) {
      if ((int)I.fmean.size() < I.nf) throw std::runtime_error("SEPTM needs --fmean with one value per function");
      for (int j = 0; j < I.nf; j++) mean[j] = I.fmean[j];
      return;
    }
    std::vector<int64_t> cnt(I.nf, 0);
    for (uint64_t i = 0; i < I.n; i++) { mean[I.f[i]] += I.p[i]; cnt[I.f[i]]++; }
    for (int j = 0; j < I.nf; j++) if (cnt[j] > 0) mean[j] /= (double)cnt[j];
  }
  void update(int) {}
  bool own(int j, double, double& pos) const { pos = mean[j]; return true; }
  double global_pos(double) const { return 0.0; }
  double pos(int j, double) const { return mean[j]; }
};
struct Fen {
  std::vector<double> s; std::vector<int64_t> c;
  void init(size_t n) { s.assign(n + 1, 0); c.assign(n + 1, 0); }
  void add(size_t k, double v, int64_t d) { for (++k; k < s.size(); k += k & (~k + 1)) { s[k] += v; c[k] += d; } }
  void prefix(size_t k, double& sum, int64_t& cnt) const { sum = 0; cnt = 0; for (; k > 0; k -= k & (~k + 1)) { sum += s[k]; cnt += c[k]; } }
};
// SERPT-RE-LIM (Alg. 3, window W per function; global fallback = union of windows). Exact: Fenwick on compressed coordinates.
struct SerptEst {
  const Instance& I; int W;
  std::vector<std::vector<double>> fvals; std::vector<int32_t> coord, gcoord;
  struct FW { Fen fen; std::deque<int32_t> q; double tsum = 0; int64_t tcnt = 0; };
  std::vector<FW> fw; std::vector<double> gvals; Fen gfen; double gsum = 0; int64_t gcnt = 0;
  SerptEst(const Instance& I_, int W_) : I(I_), W(W_), fvals(I_.nf), coord(I_.n), gcoord(I_.n), fw(I_.nf) {
    for (uint64_t i = 0; i < I.n; i++) fvals[I.f[i]].push_back(I.p[i]);
    for (int j = 0; j < I.nf; j++) { auto& v = fvals[j]; std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); fw[j].fen.init(v.size()); }
    gvals = I.p; std::sort(gvals.begin(), gvals.end()); gvals.erase(std::unique(gvals.begin(), gvals.end()), gvals.end()); gfen.init(gvals.size());
    for (uint64_t i = 0; i < I.n; i++) {
      coord[i] = std::lower_bound(fvals[I.f[i]].begin(), fvals[I.f[i]].end(), I.p[i]) - fvals[I.f[i]].begin();
      gcoord[i] = std::lower_bound(gvals.begin(), gvals.end(), I.p[i]) - gvals.begin();
    }
  }
  void add(int i, int d) {
    FW& w = fw[I.f[i]]; double v = d * I.p[i];
    w.fen.add(coord[i], v, d); w.tsum += v; w.tcnt += d; gfen.add(gcoord[i], v, d); gsum += v; gcnt += d;
  }
  void update(int i) {
    FW& w = fw[I.f[i]]; add(i, +1); w.q.push_back(i);
    if ((int)w.q.size() > W) { int o = w.q.front(); w.q.pop_front(); add(o, -1); }
  }
  bool own(int j, double e, double& pos) const {
    const FW& w = fw[j]; double sum = w.tsum; int64_t cnt = w.tcnt;
    if (e > 0) { size_t k = std::lower_bound(fvals[j].begin(), fvals[j].end(), e) - fvals[j].begin(); double ps; int64_t pc; w.fen.prefix(k, ps, pc); sum -= ps; cnt -= pc; }
    if (cnt > 0) { pos = serpt_value(sum, cnt, e); return true; }
    return false;
  }
  double global_pos(double e) const {
    double sum = gsum; int64_t cnt = gcnt;
    if (e > 0) { size_t k = std::lower_bound(gvals.begin(), gvals.end(), e) - gvals.begin(); double ps; int64_t pc; gfen.prefix(k, ps, pc); sum -= ps; cnt -= pc; }
    return cnt > 0 ? serpt_value(sum, cnt, e) : 0.0;
  }
  double pos(int j, double e) const { double x; return own(j, e, x) ? x : global_pos(e); }
};
// Brute-force reference (literal Alg. 3 with linear scans)
struct SerptBruteEst {
  const Instance& I; int W; std::vector<std::deque<double>> win;
  SerptBruteEst(const Instance& I_, int W_) : I(I_), W(W_), win(I_.nf) {}
  void update(int i) { auto& d = win[I.f[i]]; d.push_back(I.p[i]); if ((int)d.size() > W) d.pop_front(); }
  bool own(int j, double e, double& pos) const {
    double s = 0; int64_t c = 0; for (double v : win[j]) if (v >= e) { s += v; c++; }
    if (c > 0) { pos = serpt_value(s, c, e); return true; } return false;
  }
  double global_pos(double e) const {
    double s = 0; int64_t c = 0; for (auto& d : win) for (double v : d) if (v >= e) { s += v; c++; }
    return c > 0 ? serpt_value(s, c, e) : 0.0;
  }
  double pos(int j, double e) const { double x; return own(j, e, x) ? x : global_pos(e); }
};
}  // namespace fb
