#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include "common.hpp"
using namespace fb;
int main(int argc, char** argv) {
  std::string in, outinv, outsum, fmeanp, pol = "FIFO"; SimOptions o; double pmin = 1; int cores = -1;
  for (int k = 1; k < argc; k++) {
    std::string a = argv[k]; auto nx = [&]() { if (k + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); } return std::string(argv[++k]); };
    if (a == "--in") in = nx(); else if (a == "--policy") pol = nx(); else if (a == "--quantum") o.quantum = std::stod(nx());
    else if (a == "--window") o.window = std::stoi(nx()); else if (a == "--cores") cores = std::stoi(nx());
    else if (a == "--out-inv") outinv = nx(); else if (a == "--out-summary") outsum = nx(); else if (a == "--pmin") pmin = std::stod(nx());
    else if (a == "--fmean") fmeanp = nx(); else if (a == "--brute") o.brute = true; else { std::cerr << "unknown arg " << a << "\n"; return 2; }
  }
  if (in.empty()) { std::cerr << "usage: faassim --in X.bin --policy {FIFO,SEPT,SPT,RR,SERPT,SRPT,SEPTM,SEPTME} [--fmean F.bin (float64 per function; required by SEPTM)] [--quantum 10] [--window 1000] --cores m --out-inv Y.bin --out-summary Z.csv [--pmin 1] [--brute]\n"; return 2; }
  const char* names[] = {"FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT", "SEPTM", "SEPTME"}; int pi = -1;
  for (int k = 0; k < 8; k++) if (pol == names[k]) pi = k;
  if (pi < 0) { std::cerr << "bad policy\n"; return 2; }
  o.policy = (Policy)pi;
  try {
    Instance I = read_instance(in); if (cores > 0) I.m = cores;
    if (!fmeanp.empty()) { FILE* ff = std::fopen(fmeanp.c_str(), "rb"); if (!ff) throw std::runtime_error("cannot open fmean"); I.fmean.resize(I.nf); if (I.nf && std::fread(I.fmean.data(), 8, I.nf, ff) != (size_t)I.nf) { std::fclose(ff); throw std::runtime_error("fmean too short"); } std::fclose(ff); }
    std::clock_t t0 = std::clock();
    SimResult R = simulate(I, o);
    double cpu = double(std::clock() - t0) / CLOCKS_PER_SEC;
    if (!outinv.empty()) write_invocations(outinv, I, R.c, pmin);
    Summary s = compute_summary(I, R.c, pmin);
    FILE* fp = outsum.empty() ? stdout : std::fopen(outsum.c_str(), "w");
    std::fprintf(fp, "policy,quantum,window,m,n,nf,sumP,makespan,AF,AS,F99,S99,FF,FS,medS,AF_top,F99_top,events,max_waiting,cpu_s\n");
    std::fprintf(fp, "%s,%.17g,%d,%d,%llu,%llu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%llu,%llu,%.4f\n",
      pol.c_str(), o.quantum, o.window, I.m, (unsigned long long)s.n, (unsigned long long)s.nf, s.sumP, s.makespan, s.AF, s.AS, s.F99, s.S99,
      s.FF, s.FS, s.medS, s.AF_top, s.F99_top, (unsigned long long)R.events, (unsigned long long)R.max_waiting, cpu);
    if (fp != stdout) std::fclose(fp);
  } catch (std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 1; }
  return 0;
}
