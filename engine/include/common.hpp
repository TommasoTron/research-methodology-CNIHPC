#pragma once
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
namespace fb {
constexpr double INF = std::numeric_limits<double>::infinity();
enum class Policy { FIFO, SEPT, SPT, RR, SERPT, SRPT, SEPTM, SEPTME };
struct Instance {
  uint64_t n = 0; int32_t m = 1; int32_t nf = 0;
  std::vector<double> r; std::vector<int32_t> f; std::vector<double> p;
  std::vector<double> fmean;  // optional (--fmean): analytic mean of p per function, used only by SEPTM
};
struct SimResult { std::vector<double> c; uint64_t events = 0, max_waiting = 0; };
struct SimOptions { Policy policy = Policy::FIFO; double quantum = 10; int window = 1000; bool brute = false; };
struct Key {
  double pos, r; int32_t i;
  bool operator<(const Key& o) const {
    if (pos != o.pos) return pos < o.pos;
    if (r != o.r) return r < o.r;
    return i < o.i;
  }
};
struct Summary {
  double AF, AS, F99, S99, FF, FS, medS, AF_top, F99_top, sumP, makespan;
  uint64_t n, nf;
};
Instance read_instance(const std::string& path);
void write_invocations(const std::string& path, const Instance& I, const std::vector<double>& c, double pmin);
Summary compute_summary(const Instance& I, const std::vector<double>& c, double pmin);
SimResult simulate(const Instance& I, const SimOptions& o);
// nearest-rank 99th percentile: sorted[ceil(0.99 n) - 1], integer arithmetic
double pct99(std::vector<double>& v);
}  // namespace fb
