#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "common.hpp"
namespace fb {
Instance read_instance(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("cannot open " + path);
  char magic[5]; uint64_t n; int32_t m;
  if (std::fread(magic, 1, 5, fp) != 5 || std::memcmp(magic, "FBIN1", 5) != 0) throw std::runtime_error("bad magic");
  if (std::fread(&n, 8, 1, fp) != 1 || std::fread(&m, 4, 1, fp) != 1) throw std::runtime_error("bad header");
  Instance I; I.n = n; I.m = m; I.r.resize(n); I.f.resize(n); I.p.resize(n);
  if (n && (std::fread(I.r.data(), 8, n, fp) != n || std::fread(I.f.data(), 4, n, fp) != n || std::fread(I.p.data(), 8, n, fp) != n))
    throw std::runtime_error("truncated input");
  std::fclose(fp);
  int32_t mx = -1;
  for (uint64_t i = 0; i < n; i++) {
    if (i && I.r[i] < I.r[i - 1]) throw std::runtime_error("r not sorted");
    if (I.f[i] < 0) throw std::runtime_error("negative function id");
    if (I.p[i] < 0) throw std::runtime_error("negative p");
    if (I.f[i] > mx) mx = I.f[i];
  }
  I.nf = mx + 1;
  return I;
}
void write_invocations(const std::string& path, const Instance& I, const std::vector<double>& c, double pmin) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) throw std::runtime_error("cannot write " + path);
  uint64_t n = I.n;
  std::fwrite("FBOU1", 1, 5, fp); std::fwrite(&n, 8, 1, fp);
  std::vector<double> F(n), S(n);
  for (uint64_t i = 0; i < n; i++) { F[i] = c[i] - I.r[i]; S[i] = F[i] / (I.p[i] > pmin ? I.p[i] : pmin); }
  std::fwrite(I.r.data(), 8, n, fp); std::fwrite(I.p.data(), 8, n, fp);
  std::fwrite(c.data(), 8, n, fp); std::fwrite(F.data(), 8, n, fp); std::fwrite(S.data(), 8, n, fp);
  std::fclose(fp);
}
}  // namespace fb
