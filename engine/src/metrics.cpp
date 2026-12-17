#include <algorithm>
#include <numeric>
#include "common.hpp"
namespace fb {
double pct99(std::vector<double>& v) {
  uint64_t n = v.size(); if (!n) return 0;
  uint64_t k = (99 * n + 99) / 100;  // ceil(0.99 n)
  std::nth_element(v.begin(), v.begin() + (k - 1), v.end());
  return v[k - 1];
}
Summary compute_summary(const Instance& I, const std::vector<double>& c, double pmin) {
  Summary s{}; uint64_t n = I.n; s.n = n;
  std::vector<double> F(n), S(n);
  long double af = 0, as = 0, sp = 0; double mk = 0;
  std::vector<long double> fsum(I.nf, 0), psum(I.nf, 0); std::vector<uint64_t> cnt(I.nf, 0);
  for (uint64_t i = 0; i < n; i++) {
    double pp = I.p[i] > pmin ? I.p[i] : pmin;
    F[i] = c[i] - I.r[i]; S[i] = F[i] / pp;
    af += F[i]; as += S[i]; sp += I.p[i]; if (c[i] > mk) mk = c[i];
    int j = I.f[i]; fsum[j] += F[i]; psum[j] += pp; cnt[j]++;
  }
  s.sumP = (double)sp; s.makespan = mk;
  if (!n) return s;
  s.AF = (double)(af / n); s.AS = (double)(as / n);
  long double ff = 0, fs = 0; uint64_t nf = 0;
  std::vector<std::pair<double, int>> fm;  // (-mean p, j)
  std::vector<long double> praw(I.nf, 0);
  for (uint64_t i = 0; i < n; i++) praw[I.f[i]] += I.p[i];
  for (int j = 0; j < I.nf; j++) if (cnt[j]) {
    nf++; ff += fsum[j] / cnt[j]; fs += fsum[j] / psum[j];
    fm.push_back({-(double)(praw[j] / cnt[j]), j});
  }
  s.nf = nf; s.FF = (double)(ff / nf); s.FS = (double)(fs / nf);
  std::vector<double> t = F; s.F99 = pct99(t);
  t = S; s.S99 = pct99(t);
  { std::vector<double> u = S; uint64_t k = (n + 1) / 2; std::nth_element(u.begin(), u.begin() + (k - 1), u.end()); s.medS = u[k - 1]; }
  std::sort(fm.begin(), fm.end());
  uint64_t kt = (nf + 9) / 10; std::vector<char> top(I.nf, 0);
  for (uint64_t k = 0; k < kt; k++) top[fm[k].second] = 1;
  std::vector<double> Ft; long double at = 0;
  for (uint64_t i = 0; i < n; i++) if (top[I.f[i]]) { Ft.push_back(F[i]); at += F[i]; }
  s.AF_top = Ft.empty() ? 0 : (double)(at / Ft.size()); s.F99_top = pct99(Ft);
  return s;
}
}  // namespace fb
