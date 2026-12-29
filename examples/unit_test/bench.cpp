//
// bench.cpp - IQK speed harness (see unit_test.h for the metric contract).
//
// Coverage: full quant registry auto-discovered from ggml_type_size /
// ggml_blck_size (new quants appear with zero bench code). Stages:
// convert (iqk_convert_repack dispatcher), mul / moe / fused (public IQK
// entries, B-type auto-probed), repack (families with harness wrappers).
// Unsupported combos print [SKIP], never abort: every probed entry returns
// bool. quantize/dequantize rows are NOT benched here: most
// quantize_row_* are empty link stubs in this harness, so timing them would
// print fiction (growth path: link real ggml-quants.c, then wire per family).

#include "unit_test.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ggml.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "iqk/iqk_common.h"
#include "iqk/iqk_quantize.h"
#include "iqk/iqk_mul_mat.h"
#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#ifdef TEST_DISPATCH
extern "C" bool iqk_convert_repack_for_test(int typeA, int n, const void * vx, size_t bx,
                                            void * vy, size_t stride_y, int nrc_x);
extern "C" int iqk_dequant_type(int type, int Ny);
#endif

// Test-only repack hooks (real code in iqk_quantize.cpp).
extern "C" void iqk_test_repack_q5_0(int nrows, int n_per_row, const block_q5_0 * x, block_q5_0_r4 * y);
extern "C" void iqk_test_repack_q4_0(int nrows, int n_per_row, const block_q4_0 * x, block_iq4_nl_r8 * y);
extern "C" void iqk_test_repack_mxfp4(int nrows, int n_per_row, const block_mxfp4 * x, block_mxfp4_r8 * y);
extern "C" void iqk_test_repack_iq4_nl(int nrows, int n_per_row, const block_iq4_nl * x, block_iq4_nl_r4 * y);
extern "C" void iqk_test_repack_q6_0(int nrows, int n_per_row, const block_q6_0 * x, block_q6_0_r4 * y);
extern "C" void iqk_test_repack_q8_0(int nrows, int n_per_row, const block_q8_0 * x, block_q8_0_r8 * y);
extern "C" void iqk_test_repack_iq4_xs(int nrows, int n_per_row, const block_iq4_xs * x, block_iq4_xs_r8 * y);
extern "C" void iqk_test_repack_iq4_xs_r16(int nrows, int n_per_row, const block_iq4_xs * x, block_iq4_xs_r16 * y);

namespace bench {

const char * simd_name() {
    // Composite build-config label: base ISA plus every extra ISA flag the
    // build carries, so two builds differing ONLY by one of these flags never
    // share a DB simd label (silent miscomparison across compile paths).
    // Caveat, verified in-tree: no IQK kernel line consumes HAVE_VNNIINT8 /
    // HAVE_NECONVERT / HAVE_IFMA256 yet (the dpbssd aliases in iqk_config.h
    // are unused; only ggml-quants.c keys on __AVXVNNIINT8__ and that TU is
    // not linked here) — so VNNI256-vs-VNNI-INT8 deltas on IQK stages today
    // measure identical machine code plus general codegen effects of the
    // -mavxvnniint8 flag. XADD/CMPCCXADD is a barrier/threadpool property,
    // invisible to this single-thread bench by design (see --bench-pin note
    // for the future multithreaded axis).
    static char buf[64];
    const char * base =
#if defined(HAVE_FANCY_SIMD)
        "FANCY512";
#elif defined(HAVE_VNNIINT8) || defined(__AVXVNNIINT8__)
        "VNNI-INT8";
#elif defined(HAVE_VNNI256)
        "VNNI256";
#else
        "FALLBACK";
#endif
    std::string s = base;
#ifdef HAVE_IFMA256
    s += "+ifma";
#endif
#ifdef HAVE_NECONVERT
    s += "+necv";
#endif
    snprintf(buf, sizeof(buf), "%s", s.c_str());
    return buf;
}

// Build identity baked at configure time (see examples/unit_test/CMakeLists.txt):
// branch@short-hash of the tree this binary was built from. Printed on every
// sheet header, stamped on every [BENCH] row and DB record, so a displayed
// result is always attributable to the binary that produced it. One macro per
// value (not a combined string) so either can degrade independently.
#ifndef NXS_BENCH_BRANCH
#define NXS_BENCH_BRANCH "unknown"
#endif
#ifndef NXS_BENCH_COMMIT
#define NXS_BENCH_COMMIT "nogit"
#endif
const char * build_id() {
    static char buf[128];
    std::string id = std::string(NXS_BENCH_BRANCH) + "@" + std::string(NXS_BENCH_COMMIT);
    for (size_t i = 0; i < id.size(); ++i) if (id[i] == '|') id[i] = '/';
    snprintf(buf, sizeof(buf), "%s", id.c_str());
    return buf;
}

// Per-stage warmup by TIME, not call count: 3 calls cannot lift core turbo
// or the AVX license on modern cores (measured A/A drift without this:
// mean -23% run to run, up to -57% on sub-us stages). Spin until min_ms
// elapses; min_calls keeps coverage for slow callables. Safety cap guards
// pathologically fast callables.
static void warmup_ms(const std::function<void()> & fn, double min_ms = 50.0, int min_calls = 3) {
    int calls = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        fn();
        if (++calls >= min_calls &&
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= min_ms) break;
        if (calls >= 2000000) break;
    }
}

double timed_ms(const std::function<void()> & fn, int & reps_out,
                double target_ms, int cap, double warmup_floor_ms) {
    warmup_ms(fn, warmup_floor_ms);
    int reps = 1;
    double ms = 0.0;
    for (;;) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) fn();
        auto t1 = std::chrono::steady_clock::now();
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        if (ms * reps >= target_ms || reps >= cap) break;
        reps *= 10;
    }
    reps_out = reps;
    return ms;
}

// Deterministic filler: stable bytes across binaries/commits (same policy as
// the per-suite reseeds in the precision path). Content is irrelevant to
// speed (fixed-work kernels), validity of layout is what matters.
static uint64_t xs_state = 0;
static void xs_seed(uint64_t s) { xs_state = s ? s : 0x9E3779B97F4A7C15ull; }
static uint64_t xs_next() {
    xs_state ^= xs_state << 13; xs_state ^= xs_state >> 7; xs_state ^= xs_state << 17;
    return xs_state;
}
static void xs_fill(void * p, size_t n) {
    uint8_t * b = (uint8_t *)p;
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t)(xs_next() >> (8 * (i % 8)));
}

// Valid activations: quantize deterministic floats with the real row
// quantizers (same +/-1 distribution as the precision suites). Random bytes
// interpreted as Q8 blocks are NaN/Inf/denormal poison for the FMA tails and
// unrepresentative of production data. Weights (A) keep xs_fill: generic
// per-quant validity for all 70 registry types is infeasible, kernels are
// fixed-work so content cancels across deterministic-seed comparisons, and
// any residual shows up in the A/A gate. Q8_0 has no real row quantizer
// linked here: keeps xs_fill, and the probe order (Q8_K, Q8_K32 first) means
// it only fires when nothing else prepares.
static void fill_B_valid(int btype, uint8_t * B, size_t rb, int nrc_y, int n, uint64_t seed) {
    if (btype != GGML_TYPE_Q8_K && btype != GGML_TYPE_Q8_K32) {
        xs_seed(seed);
        xs_fill(B, (size_t)nrc_y * rb);
        return;
    }
    xs_seed(seed);
    std::vector<float> f((size_t)n);
    for (int iy = 0; iy < nrc_y; ++iy) {
        for (int k = 0; k < n; ++k) f[(size_t)k] = 0.05f * (float)((int)(xs_next() % 41) - 20);
        if (btype == GGML_TYPE_Q8_K) iqk_quantize_row_q8_K(f.data(), B + (size_t)iy * rb, n);
        else quantize_row_q8_K32(f.data(), B + (size_t)iy * rb, n);
    }
}

static std::string date_now() {
    char buf[32] = "?";
    std::time_t t = std::time(nullptr);
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M", std::localtime(&t));
    return std::string(buf);
}

// Affinity apply: single mask for the calling thread. Workers call it at
// thread entry (Windows does not propagate thread affinity to children).
// Topology comes from --bench-pcores (never hardcoded: hybrid layouts vary).
// quiet suppresses the print: worker entry runs per rep, and per-rep lines
// would flood the log (the assignment is printed once by run() instead).
static void apply_mask(uint64_t bits, bool valid, bool quiet = false) {
    if (!valid) return;
    // Per-rep worker entry must stay silent on success (log flood), but a
    // failing mask must surface once (else silently unpinned forever).
    static bool warned_once = false;
    if (!bits) {
        if (!warned_once) { printf("  [WARN] empty affinity mask, continuing unpinned\n"); warned_once = true; }
        return;
    }
#ifdef _WIN32
    if (!SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)bits)) {
        if (!warned_once) { printf("  [WARN] affinity mask 0x%llx failed, continuing unpinned\n",
               (unsigned long long)bits); warned_once = true; }
    } else if (!quiet) {
        printf("  [BENCH] affinity mask 0x%llx\n", (unsigned long long)bits);
    }
#elif defined(__linux__)
    cpu_set_t set; CPU_ZERO(&set);
    for (int c = 0; c < 64; ++c) if (bits & ((uint64_t)1 << c)) CPU_SET(c, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        if (!warned_once) { printf("  [WARN] affinity mask 0x%llx failed, continuing unpinned\n",
               (unsigned long long)bits); warned_once = true; }
    } else if (!quiet) {
        printf("  [BENCH] affinity mask 0x%llx\n", (unsigned long long)bits);
    }
#else
    (void)bits;
    if (!warned_once) { printf("  [WARN] affinity unsupported on this platform, continuing unpinned\n"); warned_once = true; }
#endif
}

// Hybrid topology auto-detection for --bench-pin-pcore/--bench-pin-ecore.
// Windows: mirrors the fork's P/E affinity selection (common.cpp
// cpu_detect_cores_win / cpu_get_math_cpus / cpu_get_efficiency_cpus,
// e6a48d3): flat order from GetLogicalProcessorInformationEx, highest
// EfficiencyClass = P, primaries (one thread per physical core) before
// SMT siblings, GGML_HYBRID=0 opt-out, group-0 process-affinity filter.
// The standalone bench cannot link common.cpp, so the selection is
// mirrored here; it returns group-0 affinity-mask bits (bench pinning is
// single-mask SetThreadAffinityMask) instead of common's flat ids.
// group>0 LPs are skipped with a warning. One topology line per call.
#ifdef _WIN32
struct BenchFlatCpu { WORD group; int bit; int core; BYTE eff; };
static std::vector<BenchFlatCpu> bench_flat_cpus() {
    std::vector<BenchFlatCpu> cpus;
    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) return cpus;
    }
    if (!len) return cpus;
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX * buf =
        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)malloc(len);
    if (!buf) return cpus;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, buf, &len)) { free(buf); return cpus; }
    int core = 0;
    const char * ptr = (const char *)buf;
    const char * end = (const char *)buf + len;
    while (ptr < end) {
        const auto * info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(ptr);
        if (!info->Size) break;
        if (info->Relationship == RelationProcessorCore) {
            for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                const KAFFINITY mask = (KAFFINITY)info->Processor.GroupMask[g].Mask;
                const WORD grp = info->Processor.GroupMask[g].Group;
                for (int bit = 0; bit < (int)(sizeof(KAFFINITY) * 8); ++bit) {
                    if (!(mask & ((KAFFINITY)1 << bit))) continue;
                    if ((int)cpus.size() >= 64) { free(buf); return cpus; } // single-mask pinning cap
                    // Older mingw-w64 headers lack the EfficiencyClass member
                    // (byte sits at offset 1); read it by offset there.
#if defined(__MINGW32__)
                    const BYTE eff = ((const BYTE *)&info->Processor)[1];
#else
                    const BYTE eff = info->Processor.EfficiencyClass;
#endif
                    BenchFlatCpu c; c.group = grp; c.bit = bit; c.core = core; c.eff = eff;
                    cpus.push_back(c);
                }
            }
            ++core;
        }
        ptr += info->Size;
    }
    free(buf);
    return cpus;
}
#endif

static std::vector<int> bench_detect_kind_cores(int kind) {
    std::vector<int> out;
#ifndef _WIN32
    printf("  [WARN] --bench-pin-%s: P/E auto-detection is Windows-only here; continuing unpinned\n",
           kind == 1 ? "pcore" : "ecore");
    return out;
#else
    const char * hyb = std::getenv("GGML_HYBRID");
    if (hyb && hyb[0] == '0') {
        printf("  [WARN] --bench-pin-%s: disabled by GGML_HYBRID=0 (fork affinity opt-out)\n",
               kind == 1 ? "pcore" : "ecore");
        return out;
    }
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool have_proc_mask =
        GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0;
    std::vector<BenchFlatCpu> flat = bench_flat_cpus();
    if (flat.empty()) {
        printf("  [WARN] --bench-pin-%s: logical-processor enumeration failed; continuing unpinned\n",
               kind == 1 ? "pcore" : "ecore");
        return out;
    }
    BYTE max_eff = 0, min_eff = 255;
    for (size_t i = 0; i < flat.size(); ++i) {
        if (flat[i].eff > max_eff) max_eff = flat[i].eff;
        if (flat[i].eff < min_eff) min_eff = flat[i].eff;
    }
    const bool hybrid = min_eff < max_eff;
    const bool want_p = (kind == 1);
    int p_log = 0, e_log = 0, skipped_groups = 0;
    std::vector<int> p_cores, e_cores;
    std::vector<int> primaries, siblings;
    std::map<int, int> seen_per_core;
    for (size_t i = 0; i < flat.size(); ++i) {
        const BenchFlatCpu & c = flat[i];
        if (c.group != 0) { ++skipped_groups; continue; }
        if (have_proc_mask && !(proc_mask & ((DWORD_PTR)1 << c.bit))) continue; // start /affinity
        const bool is_p = c.eff == max_eff;
        const bool is_e = hybrid && !is_p;
        if (is_p) { ++p_log; if (std::find(p_cores.begin(), p_cores.end(), c.core) == p_cores.end()) p_cores.push_back(c.core); }
        if (is_e) { ++e_log; if (std::find(e_cores.begin(), e_cores.end(), c.core) == e_cores.end()) e_cores.push_back(c.core); }
        const bool want = want_p ? is_p : is_e;
        if (!want) continue;
        int seen = seen_per_core[c.core]++;
        if (seen == 0) primaries.push_back(c.bit);
        else siblings.push_back(c.bit);
    }
    out = primaries;
    out.insert(out.end(), siblings.begin(), siblings.end());
    std::string list;
    for (size_t i = 0; i < out.size() && i < 16; ++i) {
        if (i) list += ",";
        list += std::to_string(out[i]);
    }
    if (out.size() > 16) list += ",...";
    printf("  [BENCH] topology: %d logical (%s), P=%dL/%dC E=%dL/%dC; pin-%s order: %s\n",
           (int)flat.size(), hybrid ? "hybrid" : "uniform",
           p_log, (int)p_cores.size(), e_log, (int)e_cores.size(),
           want_p ? "pcore" : "ecore", list.empty() ? "(none)" : list.c_str());
    if (skipped_groups)
        printf("  [WARN] %d logical procs in groups>0 skipped (bench pinning is group-0 single-mask)\n", skipped_groups);
    if (out.empty())
        printf("  [WARN] --bench-pin-%s: no such cores on this topology; continuing unpinned\n",
               want_p ? "pcore" : "ecore");
    return out;
#endif
}

static bool match_filter(const Options & o, const std::string & op, const std::string & q) {
    if (o.filters.empty()) return true;
    for (size_t i = 0; i < o.filters.size(); ++i) {
        if (op.find(o.filters[i]) != std::string::npos) return true;
        if (q.find(o.filters[i]) != std::string::npos) return true;
    }
    return false;
}

// Progress counters, defined ahead of emit() which stamps them. See the
// plan machinery below for the exactness contract.
static int g_plan_total = 0;
static int g_plan_done = 0;

static void emit(Result r, double flop_per_elem, long long weight_elems,
                 std::vector<Result> & out) {
    // Sub-resolution clocks yield ms==0 -> guard against inf rates.
    r.melem_s = r.ms > 0.0 ? (weight_elems / 1e6) / (r.ms / 1e3) : 0.0;
    r.gflops = r.melem_s * flop_per_elem / 1e3;
    r.build = build_id();
    printf("  [BENCH] [%d/%d] %-7s %-14s %-7s n=%-5d x=%-5d y=%-3d B=%-7s reps=%-6d %9.4g ms/call %9.4g Melem/s %9.4g GFLOPS build=%s%s\n",
           ++g_plan_done, g_plan_total,
           r.op.c_str(), r.quant.c_str(), r.path.c_str(), r.n, r.nrc_x, r.nrc_y,
           r.btype.c_str(), r.reps, r.ms, r.melem_s, r.gflops, r.build.c_str(),
           r.note.empty() ? "" : ("  (" + r.note + ")").c_str());
    out.push_back(r);
}

// Multithreaded invocation for entries with native ith/nth splits
// (mul/moe/fused): T threads each take their slice, joined per call, so the
// timed window covers real threaded throughput incl. work-split/barriers.
// Locking: with an ordered core list, thread t pins to cores[t % n] —
// exclusive 1:1 while T <= n — so workers can neither leave the set nor
// migrate inside it (the E-core lesson). Without a list, falls back to the
// shared mask (--bench-pin alone piles every thread on that one core) or
// unpinned. Convert/repack have no entry split: they stay single-threaded.
// Workers pin quietly (per-rep prints would flood); the assignment prints
// once in run(). Threads spawn per rep: overhead dominates sub-us stages,
// so judge scaling on production shapes.
static void run_mt(int T, const std::vector<int> & cores, uint64_t mask, bool have_mask,
                   const std::function<void(int,int)> & core) {
    if (T <= 1) { core(0, 1); return; }
    std::vector<std::thread> th;
    for (int t = 1; t < T; ++t) {
        th.emplace_back([&, t]() {
            if (!cores.empty()) apply_mask((uint64_t)1 << (unsigned)cores[(size_t)t % cores.size()], true, true);
            else apply_mask(mask, have_mask, true);
            core(t, T);
        });
    }
    if (!cores.empty()) apply_mask((uint64_t)1 << (unsigned)cores[0], true, true);
    else apply_mask(mask, have_mask, true);
    core(0, T);
    for (auto & h : th) h.join();
}

static double run_timed(const Options & o, const std::function<void()> & fn, int & reps) {
    if (o.fixed_reps > 0) {
        warmup_ms(fn, o.warmup_ms);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < o.fixed_reps; ++i) fn();
        auto t1 = std::chrono::steady_clock::now();
        reps = o.fixed_reps;
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    }
    return timed_ms(fn, reps, o.target_ms, 1000000, o.warmup_ms);
}

// Plain (non-quantized) types: no IQK compute to measure.
static bool plain_type(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_I8 ||
           t == GGML_TYPE_I16 || t == GGML_TYPE_I32 || t == GGML_TYPE_I64 ||
           t == GGML_TYPE_F64 || t == GGML_TYPE_BF16;
}

// Activation-type candidates for the GEMM entries, first win. MulMat::prepare
// rejects mismatched (weight,B) combos by returning false, so probing is safe.
static const int kBTypes[] = { GGML_TYPE_Q8_K, GGML_TYPE_Q8_K32, GGML_TYPE_Q8_0 };

// Progress contract (counters live ahead of emit() above): every registry
// iteration below prints exactly one [BENCH]/[SKIP] line (probe failures
// print SKIP at all shapes, never vanish silently), so the precomputed plan
// total is exact. Tags stay parser-stable: "[BENCH]" / "[SKIP]" substrings
// preserved, counter appended as [i/N], build stamped as trailing
// "build=<branch@hash>" (no spaces by git ref rules; parsed by
// parse_bench_line, ignored by the sscanf field counts).

// Repack families: single source shared by run() and planned_lines(), so the
// plan count cannot drift from the executed set. Add a row here and the
// family is covered, counted, and timed (needs its hook in run() below).
struct RepackFam { const char * tag; enum ggml_type st, dt; int n, x; };
static const RepackFam kRepacks[] = {
    { "q5_0", GGML_TYPE_Q5_0, GGML_TYPE_Q5_0_R4, 1024, 64 },
    // q4_0 repacks into the iq4_nl_r8 layout (stub sizes Q4_0_R8 so).
    { "q4_0", GGML_TYPE_Q4_0, GGML_TYPE_Q4_0_R8, 1024, 64 },
    { "mxfp4", GGML_TYPE_MXFP4, GGML_TYPE_MXFP4_R8, 1024, 64 },
    { "iq4_nl", GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL_R4, 1024, 64 },
    { "q6_0", GGML_TYPE_Q6_0, GGML_TYPE_Q6_0_R4, 1024, 64 },
    { "q8_0", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0_R8, 1024, 64 },
    { "iq4_xs", GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS_R8, 1024, 64 },
    { "iq4_xs_r16", GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS_R16, 1024, 64 },
};

// Deterministic plan-line count mirroring run() iteration-for-iteration:
// registry n/a SKIP, convert xi 0..1, 3 ops x 3 shapes honoring the blck
// guard, repack rows honoring the filter. Probe outcomes (converter/B-combo)
// print SKIP lines, so they need no entry here. NOTE: ggml_row_size()==0
// stays a silent continue in run() (unreachable: the registry only admits
// sized types); keep this function in sync when adding loops.
static int planned_lines(const Options & o) {
    int total = 0;
    for (int ti = 0; ti < GGML_TYPE_COUNT; ++ti) {
        enum ggml_type t = (enum ggml_type)ti;
        if (ggml_type_size(t) == 0 || ggml_blck_size(t) == 0) continue;
        if (plain_type(t)) continue;
        const char * nm = ggml_type_name(t);
        std::string qname = (nm && nm[0] && strcmp(nm, "?")) ? nm : ("t" + std::to_string(ti));
        int64_t bs = ggml_blck_size(t);
        // 4096 fallback hosts 16-row repacks (IQ4_XS_R16 blck 16*QK_K).
        int n = 1024 % bs == 0 ? 1024 : (2048 % bs == 0 ? 2048 : (4096 % bs == 0 ? 4096 : 0));
        if (!n) { ++total; continue; }
#ifdef TEST_DISPATCH
        if (match_filter(o, "convert", qname)) total += 2;
#else
        (void)0;
#endif
        for (int stage = 0; stage < 3; ++stage) {
            const char * op = stage == 0 ? "mul" : (stage == 1 ? "moe" : "fused");
            if (!match_filter(o, op, qname)) continue;
            for (int si = 0; si < 3; ++si) {
                int nn = (si == 2) ? 2048 : n;
                if (nn % ggml_blck_size(t) != 0) continue;
                ++total;
            }
        }
    }
    for (size_t i = 0; i < sizeof(kRepacks) / sizeof(kRepacks[0]); ++i) {
        std::string tag = std::string("repack-") + kRepacks[i].tag;
        if (!match_filter(o, tag, ggml_type_name(kRepacks[i].st))) continue;
        ++total;
    }
    return total;
}

int run(const Options & opt, std::vector<Result> & rows_out) {
    int T = opt.threads < 1 ? 1 : opt.threads;
    const char * omp = std::getenv("OMP_NUM_THREADS");
    printf("=== IQK speed bench (simd=%s, threads=%d, OMP_NUM_THREADS=%s) ===\n",
           simd_name(), T, omp ? omp : "<unset>");
    printf("build: %s (stamped on every row below and all DB records)\n", build_id());
    printf("MElem/s is over WEIGHT elements (n*nrc_x) for every op; GFLOPS uses the\n");
    printf("nominal model printed per op (convert/repack 8/elem, gemm 2*n*x*y, fused\n");
    printf("4*n*x*y silu excluded). Compare MElem/s across commits, never GFLOPS\n");
    printf("across op kinds. MIPS omitted: int/float mix varies per kernel.\n");
    printf("global warmup: ~1s IQ4_XS convert burst before stage 1 (turbo/AVX settle)%s.\n",
           opt.no_spin ? ", SKIPPED by --bench-no-spin" : "");
    if (T > 1) printf("note: convert/repack stay single-threaded (no entry split support).\n");
    // Core lock set, ordered: --bench-pcores list first (validated here, not
    // just at mask build: run_mt indexes it per thread), else the single
    // --bench-pin cpu, else auto-detected --bench-pin-pcore/ecore list,
    // else empty (unpinned). Thread t locks to list[t % n).
    std::vector<int> lock_cores;
    for (int c : opt.pcores) {
        if (c < 0 || c >= 64) { printf("  [WARN] lock core %d out of range, dropped\n", c); continue; }
        lock_cores.push_back(c);
    }
    if (lock_cores.empty() && opt.pin_cpu >= 0) {
        if (opt.pin_cpu >= 64) printf("  [WARN] bench-pin %d out of range, continuing unpinned\n", opt.pin_cpu);
        else lock_cores.push_back(opt.pin_cpu);
    }
    if (lock_cores.empty() && opt.pin_kind != 0) {
        lock_cores = bench_detect_kind_cores(opt.pin_kind);
    }
    // One affinity for the whole run: single pin becomes a one-bit mask so
    // both paths share apply_mask. Workers re-apply at thread entry.
    // Scalar runs lock the first list core exclusively (not the whole mask).
    uint64_t amask = 0; bool have_mask = false;
    if (T == 1 && !lock_cores.empty()) { amask = (uint64_t)1 << (unsigned)lock_cores[0]; have_mask = true; }
    else if (opt.use_mask) { amask = opt.pin_mask; have_mask = true; }
    else if (!lock_cores.empty()) {
        for (int c : lock_cores) amask |= (uint64_t)1 << (unsigned)c;
        have_mask = true;
    }
    apply_mask(amask, have_mask);
    if (T > 1 && !lock_cores.empty()) {
        std::string asg;
        for (int t = 0; t < T; ++t) {
            if (t) asg += " ";
            asg += "T" + std::to_string(t) + "->cpu" + std::to_string(lock_cores[(size_t)t % lock_cores.size()]);
        }
        printf("  [BENCH] thread lock: %s\n", asg.c_str());
        if (T > (int)lock_cores.size())
            printf("  [WARN] threads=%d exceed %d locked cores; sharing round-robin\n", T, (int)lock_cores.size());
    }
    g_plan_total = planned_lines(opt);
    g_plan_done = 0;
    printf("=== bench plan: %d lines ([BENCH]/[SKIP], exact) ===\n", g_plan_total);

    // Global warmup: representative IQK compute burst (~1s) so core turbo and
    // the AVX license settle before stage 1. Without this, run N+1 measures a
    // warmer core than run N (measured A/A drift on identical code: mean -23%).
    // IQ4_XS convert is always available (native converter, no FANCY gate) and
    // exercises both the integer VNNI and float-scale tails.
    if (!opt.no_spin) {
#ifdef TEST_DISPATCH
    {
        const int wn = 1024, wx = 64;
        size_t wrow = ggml_row_size(GGML_TYPE_IQ4_XS, wn);
        if (wrow) {
            std::vector<uint8_t> wsrc((size_t)wx * wrow + 64), wdst((size_t)wx * wrow * 16 + 64);
            xs_fill(wsrc.data(), wsrc.size());
            auto t0 = std::chrono::steady_clock::now();
            for (;;) {
                iqk_convert_repack_for_test((int)GGML_TYPE_IQ4_XS, wn, wsrc.data(), wrow, wdst.data(), 0, wx);
                if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= 1000.0) break;
            }
        }
    }
#else
    (void)0;
#endif
    }

    // Registry: every sized non-plain type. n per type honors blck_size
    // (R8/R4 families need ne % blck == 0; stub asserts otherwise).
    struct Entry { enum ggml_type t; std::string name; int n; };
    std::vector<Entry> reg;
    for (int ti = 0; ti < GGML_TYPE_COUNT; ++ti) {
        enum ggml_type t = (enum ggml_type)ti;
        if (ggml_type_size(t) == 0 || ggml_blck_size(t) == 0) continue;
        if (plain_type(t)) continue;
        const char * nm = ggml_type_name(t);
        std::string label = (nm && nm[0] && strcmp(nm, "?")) ? nm : ("t" + std::to_string(ti));
        int64_t bs = ggml_blck_size(t);
        // Keep in sync with planned_lines() above (4096 hosts IQ4_XS_R16).
        int n = 1024 % bs == 0 ? 1024 : (2048 % bs == 0 ? 2048 : (4096 % bs == 0 ? 4096 : 0));
        if (!n) { printf("  [SKIP] [%d/%d] bench n/a for %s\n", ++g_plan_done, g_plan_total, label.c_str()); continue; }
        Entry e; e.t = t; e.name = label; e.n = n;
        reg.push_back(e);
    }

    const int kXs[] = { 16, 64 };   // TG-like, PP-like (max num_rows is 16)
    int n_stages = 0, n_skip = 0;

    for (size_t ri = 0; ri < reg.size(); ++ri) {
        enum ggml_type t = reg[ri].t;
        const std::string & qname = reg[ri].name;
        int n = reg[ri].n;
        size_t rowA = ggml_row_size(t, n);
        if (!rowA) continue;

        // Section header: groups one quant's stages so long bench runs stream
        // readably (one header + its stage lines, then the next quant).
        if (match_filter(opt, "convert", qname) || match_filter(opt, "mul", qname) ||
            match_filter(opt, "moe", qname) || match_filter(opt, "fused", qname))
            printf("--- bench %-14s n=%-5d ---\n", qname.c_str(), n);

        // ---- convert (dispatcher; bool-probed) ----
#ifdef TEST_DISPATCH
        if (match_filter(opt, "convert", qname)) {
            for (int xi = 0; xi < 2; ++xi) {
                int nrc_x = kXs[xi];
                xs_seed((uint64_t)(t + 1) * 100003ull + (uint64_t)nrc_x);
                std::vector<uint8_t> src((size_t)nrc_x * rowA + 64);
                xs_fill(src.data(), src.size());
                std::vector<uint8_t> dst((size_t)nrc_x * rowA * 16 + 64);
                bool ok = iqk_convert_repack_for_test((int)t, n, src.data(), rowA, dst.data(), 0, nrc_x);
                if (!ok) {
                    printf("  [SKIP] [%d/%d] convert %-14s x=%-5d (no converter)\n",
                           ++g_plan_done, g_plan_total, qname.c_str(), nrc_x);
                    ++n_skip;
                    continue;
                }
                int reps = 0;
                auto fn = [&]() {
                    iqk_convert_repack_for_test((int)t, n, src.data(), rowA, dst.data(), 0, nrc_x);
                };
                Result r; r.op = "convert"; r.quant = qname; r.path = "-";
                r.n = n; r.nrc_x = nrc_x; r.nrc_y = -1; r.btype = "-";
                r.ms = run_timed(opt, fn, reps); r.reps = reps;
                emit(r, 8.0, (long long)n * nrc_x, rows_out); ++n_stages;
            }
        }
#else
        (void)0;
#endif

        // ---- mul / moe / fused (public entries, B-type auto-probed) ----
        for (int stage = 0; stage < 3; ++stage) {
            const char * op = stage == 0 ? "mul" : (stage == 1 ? "moe" : "fused");
            if (!match_filter(opt, op, qname)) continue;
            struct PShape { int x, y; };
            PShape shapes[3] = { {16, 1}, {64, 8}, {1792, 64} };
            for (int si = 0; si < 3; ++si) {
                int nrc_x = shapes[si].x, nrc_y = shapes[si].y;
                int nn = (si == 2) ? 2048 : n;
                if (nn % ggml_blck_size(t) != 0) continue;
                size_t rA = ggml_row_size(t, nn);
                xs_seed((uint64_t)(t + 1) * 100003ull + (uint64_t)nrc_x * 17 + (uint64_t)nrc_y);
                std::vector<uint8_t> A((size_t)nrc_x * rA + 64);
                xs_fill(A.data(), A.size());
                std::vector<uint8_t> A2;
                if (stage == 2) { A2.assign(A.size(), 0); xs_fill(A2.data(), A2.size()); }
                std::vector<float> C((size_t)nrc_x * nrc_y + 16, -1.f);
                std::vector<mmid_row_mapping> map((size_t)nrc_y);
                for (int iy = 0; iy < nrc_y; ++iy) { map[(size_t)iy].i1 = iy; map[(size_t)iy].i2 = 0; }

                // Probe B candidates once each; first true wins.
                int btype = -1;
                size_t rB = 0;
                std::vector<uint8_t> B;
                for (size_t bi = 0; bi < sizeof(kBTypes) / sizeof(kBTypes[0]); ++bi) {
                    // Guard first: stub ggml_row_size asserts ne % blck == 0.
                    int64_t bbs = ggml_blck_size((enum ggml_type)kBTypes[bi]);
                    if (!bbs || nn % bbs != 0) continue;
                    size_t rb = ggml_row_size((enum ggml_type)kBTypes[bi], nn);
                    if (!rb) continue;
                    B.assign((size_t)nrc_y * rb + 64, 0);
                    fill_B_valid(kBTypes[bi], B.data(), rb, nrc_y, nn,
                                 (uint64_t)(t + 1) * 100003ull + (uint64_t)nrc_x * 17 + (uint64_t)nrc_y * 131 + bi);
                    bool ok = false;
                    if (stage == 0) ok = iqk_mul_mat(nrc_x, nrc_y, nn, (int)t, A.data(), (long)rA,
                                                    kBTypes[bi], B.data(), (long)rb, C.data(), nrc_x, 0, 1);
                    else if (stage == 1) ok = iqk_mul_mat_moe(nrc_x, nrc_y, nn, nrc_y, (int)t, A.data(), (long)rA,
                                                             kBTypes[bi], B.data(), (long)rb, C.data(),
                                                             (long)nrc_x * (long)sizeof(float), 0, map.data(), 0, 1);
                    else ok = iqk_moe_fused_up_gate(nrc_x, nrc_y, nn, nrc_y, (int)GGML_UNARY_OP_SILU,
                                                   (int)t, A.data(), A2.data(), (long)rA,
                                                   kBTypes[bi], B.data(), (long)rb, nullptr, nullptr, C.data(),
                                                   (long)nrc_x * (long)sizeof(float), 0, map.data(), 0.f, 0.f, 0.f, 0, 1,
                                                   nullptr, nullptr);
                    if (ok) { btype = kBTypes[bi]; rB = rb; break; }
                }
                if (btype < 0) {
                    printf("  [SKIP] [%d/%d] %-7s %-14s n=%-5d x=%-5d y=%-3d (no B-type combo)\n",
                           ++g_plan_done, g_plan_total, op, qname.c_str(), nn, nrc_x, nrc_y);
                    ++n_skip;
                    continue;
                }
                std::function<void(int,int)> core;
                if (stage == 0) core = [&](int ith, int nth) {
                    iqk_mul_mat(nrc_x, nrc_y, nn, (int)t, A.data(), (long)rA,
                                btype, B.data(), (long)rB, C.data(), nrc_x, ith, nth);
                };
                else if (stage == 1) core = [&](int ith, int nth) {
                    iqk_mul_mat_moe(nrc_x, nrc_y, nn, nrc_y, (int)t, A.data(), (long)rA,
                                    btype, B.data(), (long)rB, C.data(),
                                    (long)nrc_x * (long)sizeof(float), 0, map.data(), ith, nth);
                };
                else core = [&](int ith, int nth) {
                    iqk_moe_fused_up_gate(nrc_x, nrc_y, nn, nrc_y, (int)GGML_UNARY_OP_SILU,
                                          (int)t, A.data(), A2.data(), (long)rA,
                                          btype, B.data(), (long)rB, nullptr, nullptr, C.data(),
                                          (long)nrc_x * (long)sizeof(float), 0, map.data(), 0.f, 0.f, 0.f, ith, nth,
                                          nullptr, nullptr);
                };
                std::function<void()> fn = [&]() { run_mt(T, lock_cores, amask, have_mask, core); };
                std::string path = "-";
#ifdef TEST_DISPATCH
                path = iqk_dequant_type((int)t, nrc_y) != (int)t ? "convert" : "direct";
#endif
                int reps = 0;
                Result r; r.op = op; r.quant = qname; r.path = path;
                r.n = nn; r.nrc_x = nrc_x; r.nrc_y = nrc_y;
                r.btype = ggml_type_name((enum ggml_type)btype);
                if (T > 1) r.note = "t" + std::to_string(T) + (!lock_cores.empty() ? ",lock" : "");
                r.ms = run_timed(opt, fn, reps); r.reps = reps;
                // Per-elem model over WEIGHT elements: gemm does nrc_y MACs
                // per weight (2 flop), fused does up+gate (4 flop, silu
                // excluded and noted in the header).
                emit(r, stage == 2 ? 4.0 * nrc_y : 2.0 * nrc_y, (long long)nn * nrc_x, rows_out); ++n_stages;
            }
        }
    }

    // ---- repack (families with harness wrappers only; rest honestly absent) ----
    // Table lives in kRepacks (shared with planned_lines()): add families there.
    {
        bool did_repack = false;
        const RepackFam * rps = kRepacks;
        const size_t n_rps = sizeof(kRepacks) / sizeof(kRepacks[0]);
        for (size_t i = 0; i < n_rps; ++i) {
            std::string tag = std::string("repack-") + rps[i].tag;
            if (!match_filter(opt, tag, ggml_type_name(rps[i].st))) continue;
            did_repack = true;
            size_t bs = ggml_row_size(rps[i].st, rps[i].n);
            size_t bd = ggml_row_size(rps[i].dt, rps[i].n);
            if (!bs || !bd) { printf("  [SKIP] [%d/%d] %-14s (no sizes)\n", ++g_plan_done, g_plan_total, tag.c_str()); ++n_skip; continue; }
            xs_seed(9000 + i);
            std::vector<uint8_t> src((size_t)rps[i].x * bs + 64), dst((size_t)rps[i].x * bd + 64);
            xs_fill(src.data(), src.size());
            // Per-family call through the matching hook (signatures differ by block type).
            std::function<void()> fn;
            if (rps[i].st == GGML_TYPE_Q5_0) fn = [&]() {
                iqk_test_repack_q5_0(rps[i].x, rps[i].n, (const block_q5_0 *)src.data(), (block_q5_0_r4 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_Q4_0) fn = [&]() {
                iqk_test_repack_q4_0(rps[i].x, rps[i].n, (const block_q4_0 *)src.data(), (block_iq4_nl_r8 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_MXFP4) fn = [&]() {
                iqk_test_repack_mxfp4(rps[i].x, rps[i].n, (const block_mxfp4 *)src.data(), (block_mxfp4_r8 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_IQ4_NL) fn = [&]() {
                iqk_test_repack_iq4_nl(rps[i].x, rps[i].n, (const block_iq4_nl *)src.data(), (block_iq4_nl_r4 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_Q8_0) fn = [&]() {
                iqk_test_repack_q8_0(rps[i].x, rps[i].n, (const block_q8_0 *)src.data(), (block_q8_0_r8 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_IQ4_XS && rps[i].dt == GGML_TYPE_IQ4_XS_R8) fn = [&]() {
                iqk_test_repack_iq4_xs(rps[i].x, rps[i].n, (const block_iq4_xs *)src.data(), (block_iq4_xs_r8 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_IQ4_XS && rps[i].dt == GGML_TYPE_IQ4_XS_R16) fn = [&]() {
                iqk_test_repack_iq4_xs_r16(rps[i].x, rps[i].n, (const block_iq4_xs *)src.data(), (block_iq4_xs_r16 *)dst.data());
            };
            else if (rps[i].st == GGML_TYPE_Q6_0) fn = [&]() {
                iqk_test_repack_q6_0(rps[i].x, rps[i].n, (const block_q6_0 *)src.data(), (block_q6_0_r4 *)dst.data());
            };
            else { printf("  [SKIP] [%d/%d] %-14s (no wrapper)\n", ++g_plan_done, g_plan_total, tag.c_str()); ++n_skip; continue; }
            int reps = 0;
            Result r; r.op = tag; r.quant = ggml_type_name(rps[i].st); r.path = "-";
            r.n = rps[i].n; r.nrc_x = rps[i].x; r.nrc_y = -1; r.btype = "-";
            r.note = std::string("-> ") + ggml_type_name(rps[i].dt);
            r.ms = run_timed(opt, fn, reps); r.reps = reps;
            emit(r, 8.0, (long long)rps[i].n * rps[i].x, rows_out); ++n_stages;
        }
        if (did_repack) {
            printf("  [INFO] repack: 8 families wired (no harness wrapper for the rest;\n");
            printf("  [INFO] repack: quantize/dequantize rows not benched (mostly link stubs).\n");
        }
    }

    printf("=== bench done: %d stages, %d skips ===\n", n_stages, n_skip);
    return 0;
}

// ---- convert-vs-direct crossover sweep (--bench-xover) ----
//
// The is_dequant_better thresholds decide at which Ny (tokens per matmul)
// converting weights on the fly beats the direct kernel. fijam's upstream
// issue ikawrakow/ik_llama.cpp#3388 measured on AVX512-VNNI that several
// thresholds are now too high, and asked for cross-machine data first.
// This mode answers the same question per quant type on THIS binary:
// for each type with a conversion target, sweep Ny at fixed (n, Nx) and
// time four rows per Ny (median of xover_runs timed runs):
//   direct     forced-direct kernel (Nx-mismatch trick, see below)
//   convkernel converted kernel only, weights pre-converted (load-time
//              conversion world; decomposition of the row below)
//   convert    tiled convert+mul, production-style 32-row tiles, so the
//              converted tile stays hot (the row the threshold compares)
//   prod       real iqk_mul_mat dispatch (validates gates; regret vs best)
// Crossover Ny* = first sampled Ny where the alternative beats direct by
// more than the 2% significance band at that Ny and every larger sampled
// Ny. Printed per type against the current iqk_dequant_type flip point.
//
// Forced-direct has no public API (iqk_mul_mat converts internally), so:
// primary trick = largest Nx_dir <= Nx with Nx_dir % num_rows(t) == 0 but
// Nx_dir % num_rows(deq) != 0, which defeats both convert gates. Fallback
// for equal-row types (IQ4_XS_R8 -> Q8_K_R8) = iqk_set_direct_repacked,
// which is_dequant_better honors for the listed R4/R8 set only (verified
// by querying under the flag). If neither works, direct rows exist only
// below the current flip point (genuinely direct there).
//
// Threads: honors --bench-threads / --bench-t8421 via run_mt (like the
// mul stages), with --bench-pin/--bench-pcores locking workers 1:1 in
// list order. The crossover is a per-thread-count quantity (split gates
// move with nth, e.g. the small-Nx Ny>=64 blanket), so multi-sweep runs
// save per-T labels and every row note carries t<N>. The manual
// convert+mul row partitions its 32-row tiles across threads (one
// aligned tile buffer per worker), mirroring production per-thread
// x-slices; probing/validation stays single-threaded (prepare outcomes
// do not depend on nth).

// Activation candidates for the xover probes, first win per (path, Ny).
// Wider than kBTypes: converted targets want Q8_1 / Q8_2_X4 / Q8_0_X4,
// the NT family wants Q8_K128.
static const int kXoverBTypes[] = { GGML_TYPE_Q8_K, GGML_TYPE_Q8_K32, GGML_TYPE_Q8_K128,
                                    GGML_TYPE_Q8_1, GGML_TYPE_Q8_2_X4, GGML_TYPE_Q8_0_X4,
                                    GGML_TYPE_Q8_0 };

// Flagship quants first (daily drivers), rest of the registry after, in
// type-id order. Names are ggml_type_name() output, compared lowercase.
static const char * kFlagships[] = {
    "iq4_xs", "mxfp4", "q4_k", "q5_k", "q6_k", "q3_k", "iq3_s",
    "q8_0", "q6_0", "q5_0",
    "iq4_xs_r8", "iq4_xs_r16", "mxfp4_r8", "q4_k_r4", "q5_k_r4", "q6_k_r4",
    "q3_k_r4", "iq3_s_r4", "q8_0_r8", "q6_0_r4", "q5_0_r4",
};

static std::string xover_lower(const std::string & s) {
    std::string r = s;
    for (size_t i = 0; i < r.size(); ++i)
        if (r[i] >= 'A' && r[i] <= 'Z') r[i] = (char)(r[i] - 'A' + 'a');
    return r;
}

static int flagship_rank(const std::string & name) {
    std::string q = xover_lower(name);
    for (size_t i = 0; i < sizeof(kFlagships) / sizeof(kFlagships[0]); ++i)
        if (q == kFlagships[i]) return (int)i;
    return 1000000;
}

static uint8_t * xover_aligned_alloc(size_t bytes) {
    if (!bytes) bytes = 64;
#ifdef _WIN32
    return (uint8_t *)_aligned_malloc(bytes, 64);
#else
    size_t sz = ((bytes + 63) / 64) * 64;
    return (uint8_t *)aligned_alloc(64, sz);
#endif
}

static void xover_aligned_free(uint8_t * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// Median of `runs` adaptive timed runs (fijam protocol: median of three).
static double xover_timed_ms(const Options & o, const std::function<void()> & fn,
                             int runs, int & reps_out) {
    std::vector<std::pair<double, int>> v;
    for (int i = 0; i < runs; ++i) {
        int r = 0;
        double ms = timed_ms(fn, r, o.xover_target_ms, 1000000, o.xover_warmup_ms);
        v.emplace_back(ms, r);
    }
    std::sort(v.begin(), v.end());
    reps_out = v[v.size() / 2].second;
    return v[v.size() / 2].first;
}

// First sampled Ny where alt beats dir by >2% and stays ahead at every
// larger sampled Ny (both measured). -1 = no crossover within the sweep.
static int xover_at(const std::vector<double> & dir, const std::vector<double> & alt,
                    const std::vector<int> & nys) {
    for (size_t i = 0; i < nys.size(); ++i) {
        if (dir[i] <= 0 || alt[i] <= 0 || alt[i] > dir[i] * 0.98) continue;
        bool sustained = true;
        for (size_t j = i + 1; j < nys.size(); ++j) {
            if (dir[j] > 0 && alt[j] > 0 && alt[j] > dir[j] * 0.98) { sustained = false; break; }
        }
        if (sustained) return nys[i];
    }
    return -1;
}

int run_xover(const Options & opt, std::vector<Result> & rows_out) {
#ifndef TEST_DISPATCH
    (void)opt; (void)rows_out;
    printf("  [SKIP] xover: compiled without TEST_DISPATCH\n");
    return 1;
#else
    // Ny sweep: hits every current threshold (16/24/32/64/128) with fine
    // granularity at the low end where crossovers cluster.
    std::vector<int> nys = opt.xover_ny;
    if (nys.empty())
        nys = { 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32,
                36, 40, 48, 56, 64, 80, 96, 112, 128 };
    std::sort(nys.begin(), nys.end());
    nys.erase(std::unique(nys.begin(), nys.end()), nys.end());
    nys.erase(std::remove_if(nys.begin(), nys.end(), [](int y) { return y < 1; }), nys.end());
    if (nys.empty()) { printf("  [SKIP] xover: empty Ny list\n"); return 1; }
    const int max_ny = nys.back();
    const int nx_base = opt.xover_nx > 0 ? opt.xover_nx : 512;
    const int runs = opt.xover_runs > 0 ? opt.xover_runs : 1;
    const int T = opt.threads < 1 ? 1 : opt.threads;
    const std::string thr_note = T > 1 ? (" t" + std::to_string(T)) : std::string("");

    printf("=== IQK convert-vs-direct crossover sweep (simd=%s, threads=%d, OMP_NUM_THREADS=%s) ===\n",
           simd_name(), T,
           std::getenv("OMP_NUM_THREADS") ? std::getenv("OMP_NUM_THREADS") : "<unset>");
    printf("build: %s (stamped on every row below and all DB records)\n", build_id());
    printf("Nx base=%d (rounded per type), Ny x%d values, median of %d runs, window %.4g ms + %.4g ms warmup\n",
           nx_base, (int)nys.size(), runs, opt.xover_target_ms, opt.xover_warmup_ms);
    printf("rows per Ny: direct | convkernel (pre-converted) | convert (tiled convert+mul) | prod (real dispatch)\n");
    if (T > 1)
        printf("note: crossover is per thread count (split gates move with nth); rows carry t%d in the note, multi-sweeps save per-T labels.\n", T);

    // Core lock set, ordered (mirrors run()): --bench-pcores list first,
    // else the single --bench-pin cpu, else auto-detected
    // --bench-pin-pcore/ecore list, else unpinned. Thread t pins to
    // list[t % n) while cores are exclusive.
    std::vector<int> lock_cores;
    for (int c : opt.pcores) {
        if (c < 0 || c >= 64) { printf("  [WARN] lock core %d out of range, dropped\n", c); continue; }
        lock_cores.push_back(c);
    }
    if (lock_cores.empty() && opt.pin_cpu >= 0) {
        if (opt.pin_cpu >= 64) printf("  [WARN] bench-pin %d out of range, continuing unpinned\n", opt.pin_cpu);
        else lock_cores.push_back(opt.pin_cpu);
    }
    if (lock_cores.empty() && opt.pin_kind != 0) {
        lock_cores = bench_detect_kind_cores(opt.pin_kind);
    }
    uint64_t amask = 0; bool have_mask = false;
    if (T == 1 && !lock_cores.empty()) { amask = (uint64_t)1 << (unsigned)lock_cores[0]; have_mask = true; }
    else if (opt.use_mask) { amask = opt.pin_mask; have_mask = true; }
    else if (!lock_cores.empty()) {
        for (int c : lock_cores) amask |= (uint64_t)1 << (unsigned)c;
        have_mask = true;
    }
    apply_mask(amask, have_mask);
    if (T > 1 && !lock_cores.empty()) {
        std::string asg;
        for (int t = 0; t < T; ++t) {
            if (t) asg += " ";
            asg += "T" + std::to_string(t) + "->cpu" + std::to_string(lock_cores[(size_t)t % lock_cores.size()]);
        }
        printf("  [BENCH] thread lock: %s\n", asg.c_str());
        if (T > (int)lock_cores.size())
            printf("  [WARN] threads=%d exceed %d locked cores; sharing round-robin\n", T, (int)lock_cores.size());
    }

    // Registry: same admission as run() (every sized non-plain type).
    struct XReg { enum ggml_type t; std::string name; };
    std::vector<XReg> reg;
    for (int ti = 0; ti < GGML_TYPE_COUNT; ++ti) {
        enum ggml_type t = (enum ggml_type)ti;
        if (ggml_type_size(t) == 0 || ggml_blck_size(t) == 0) continue;
        if (plain_type(t)) continue;
        const char * nm = ggml_type_name(t);
        std::string label = (nm && nm[0] && strcmp(nm, "?")) ? nm : ("t" + std::to_string(ti));
        if (!match_filter(opt, "xover", label)) continue;
        XReg e; e.t = t; e.name = label;
        reg.push_back(e);
    }
    std::stable_sort(reg.begin(), reg.end(), [](const XReg & a, const XReg & b) {
        return flagship_rank(a.name) < flagship_rank(b.name);
    });

    // Worklist: one entry per (type, conversion-target variant). The two
    // r16-path settings are probed separately; distinct targets survive
    // (on VNNI builds only IQ4_XS/IQ4_XS_R8 differ, others collapse to one).
    struct XVar { int deq; bool r16; };
    struct XWork {
        enum ggml_type t;
        std::string name;
        int deq;
        bool r16;
        bool multi;              // type has >1 target variants
        bool first_variant;
        int n, nx, nx_dir;
        bool via_flag;           // direct forced by iqk_set_direct_repacked
        int cur_thr;             // first Ny (1..max_ny) iqk_dequant_type flips, 0 = none
        int nr_t, nr_deq;
        // Per-Ny validation results (probed once, single calls).
        std::vector<int> b_dir, b_conv, b_prod; // -1 = no working B at that Ny
        std::vector<char> ok_prod, ok_conv;   // convert = convkernel ok && converter ok
        // Direct timings live on the first variant (rows emitted once);
        // later variants borrow them for their summary lines.
        std::vector<double> ms_dir_store;
        int bdir_any_store = -1;
    };
    struct XSkip { std::string name; const char * why; };
    std::vector<XWork> works;
    std::vector<XSkip> skips;

    for (size_t ri = 0; ri < reg.size(); ++ri) {
        enum ggml_type t = reg[ri].t;
        const std::string & qname = reg[ri].name;
        // Distinct conversion targets across the r16-path settings.
        std::vector<XVar> vars;
        for (int s = 0; s < 2; ++s) {
            bool r16 = (s == 1);
            iqk_set_r16_path(r16);
            int d = iqk_dequant_type((int)t, max_ny);
            iqk_set_r16_path(false);
            if (d == (int)t) continue;
            bool dup = false;
            for (size_t k = 0; k < vars.size(); ++k) if (vars[k].deq == d) dup = true;
            if (!dup) { XVar v; v.deq = d; v.r16 = r16; vars.push_back(v); }
        }
        if (vars.empty()) { skips.push_back({ qname, "direct-only (no conversion target)" }); continue; }

        const int nr_t = iqk_num_rows((int)t);
        // Direct rows are shared across variants, so the Nx-mismatch
        // trick must defeat EVERY variant's convert gate: x % nr_t == 0
        // (direct kernel validity) and x % nr_deq != 0 for all variants.
        // When a variant has nr_deq == nr_t (IQ4_XS_R8 -> Q8_K_R8) no
        // such x exists and the -rtrd flag below takes over.
        std::vector<int> nr_deqs;
        for (size_t k = 0; k < vars.size(); ++k) nr_deqs.push_back(iqk_num_rows(vars[k].deq));

        // Forced-direct geometry: Nx-mismatch trick, else -rtrd flag.
        int nx_dir = -1;
        bool via_flag = false;
        int nx0 = ((nx_base + 31) / 32) * 32;
        for (int x = nx0; x >= 32; --x) {
            if (nr_t <= 0 || x % nr_t != 0) continue;
            bool blocked = true;
            for (size_t k = 0; k < nr_deqs.size(); ++k)
                if (nr_deqs[k] > 0 && x % nr_deqs[k] == 0) blocked = false;
            if (blocked) { nx_dir = x; break; }
        }
        if (nx_dir < 0) {
            iqk_set_direct_repacked(true);
            bool feasible = iqk_dequant_type((int)t, max_ny) == (int)t;
            iqk_set_direct_repacked(false);
            if (feasible) { via_flag = true; nx_dir = nx0; }
        }

        for (size_t vi = 0; vi < vars.size(); ++vi) {
            int deq = vars[vi].deq;
            const int64_t bs_t = ggml_blck_size(t), bs_d = ggml_blck_size((enum ggml_type)deq);
            if (bs_t <= 0 || bs_d <= 0) { skips.push_back({ qname, "no stub traits for target" }); continue; }
            int n = 0;
            for (int cand : { 1024, 2048, 4096, 8192 }) {
                if (cand % bs_t == 0 && cand % bs_d == 0) { n = cand; break; }
            }
            if (!n) { skips.push_back({ qname, "no n divisible by blck(t) and blck(deq)" }); continue; }
            int nr_deq = iqk_num_rows(deq);
            int nx = nx0;
            int guard = 0;
            while ((nr_t > 0 && nx % nr_t != 0) || (nr_deq > 0 && nx % nr_deq != 0)) {
                nx += 32;
                if (++guard > 64) break;
            }
            if (guard > 64) { skips.push_back({ qname, "Nx cannot satisfy num_rows(t)/num_rows(deq)" }); continue; }
            size_t rowA = ggml_row_size(t, n);
            size_t rowDeq = ggml_row_size((enum ggml_type)deq, n);
            if (!rowA || !rowDeq) { skips.push_back({ qname, "zero row size" }); continue; }

            // Current flip point under this variant's r16 setting.
            iqk_set_r16_path(vars[vi].r16);
            int cur_thr = 0;
            for (int y = 1; y <= max_ny; ++y) {
                if (iqk_dequant_type((int)t, y) != (int)t) { cur_thr = y; break; }
            }
            // Converter probe (full Nx into a scratch target buffer).
            std::vector<uint8_t> A((size_t)nx * rowA + 64);
            xs_seed((uint64_t)(t + 1) * 100003ull + 77);
            xs_fill(A.data(), A.size());
            uint8_t * tmp = xover_aligned_alloc((size_t)nx * rowDeq + 64);
            bool conv_ok = tmp && iqk_convert_repack_for_test((int)t, n, A.data(), rowA, tmp, 0, nx);
            xover_aligned_free(tmp);
            iqk_set_r16_path(false);
            if (!conv_ok) { skips.push_back({ qname, "no converter on this build" }); continue; }

            XWork w;
            w.t = t; w.name = qname; w.deq = deq; w.r16 = vars[vi].r16;
            w.multi = vars.size() > 1; w.first_variant = (vi == 0);
            w.n = n; w.nx = nx; w.nx_dir = nx_dir; w.via_flag = via_flag;
            w.cur_thr = cur_thr; w.nr_t = nr_t; w.nr_deq = nr_deq;
            w.b_dir.assign(nys.size(), -1); w.b_conv.assign(nys.size(), -1);
            w.b_prod.assign(nys.size(), -1);
            w.ok_prod.assign(nys.size(), 0); w.ok_conv.assign(nys.size(), 0);
            works.push_back(std::move(w));
        }
    }

    // Exact plan: 1 SKIP line per skipped type + per work: direct rows
    // (first variant only) + convkernel + convert + prod, per Ny.
    int plan = (int)skips.size();
    for (size_t wi = 0; wi < works.size(); ++wi) {
        // Direct rows (also as SKIP when no forced-direct geometry
        // exists) live on the first variant only: 4 paths there, 3 after.
        int paths = works[wi].first_variant ? 4 : 3;
        plan += paths * (int)nys.size();
    }
    g_plan_total = plan;
    g_plan_done = 0;
    printf("=== xover plan: %d lines (%d works, %d skips, exact) ===\n",
           plan, (int)works.size(), (int)skips.size());
    for (size_t si = 0; si < skips.size(); ++si)
        printf("  [SKIP] [%d/%d] xover %-14s (%s)\n", ++g_plan_done, g_plan_total,
               skips[si].name.c_str(), skips[si].why);

    int n_stages = 0, n_skip = 0;

    for (size_t wi = 0; wi < works.size(); ++wi) {
        XWork & w = works[wi];
        enum ggml_type t = w.t;
        const int n = w.n, nx = w.nx;
        const size_t rowA = ggml_row_size(t, n);
        const size_t rowDeq = ggml_row_size((enum ggml_type)w.deq, n);
        const std::string deq_name = ggml_type_name((enum ggml_type)w.deq);
        printf("--- xover %-14s deq=%-12s n=%-5d nx=%-5d cur=%d ---\n",
               w.name.c_str(), deq_name.c_str(), n, nx, w.cur_thr);

        // Buffers: A (nx rows), A_deq (pre-converted, 64B-aligned),
        // tmp_tiles (one conversion tile per worker), C scratch,
        // per-B activation buffers.
        std::vector<uint8_t> A((size_t)nx * rowA + 64);
        xs_seed((uint64_t)(t + 1) * 100003ull + 77);
        xs_fill(A.data(), A.size());
        uint8_t * A_deq = xover_aligned_alloc((size_t)nx * rowDeq + 64);
        std::vector<uint8_t *> tmp_tiles;
        for (int ti = 0; ti < T; ++ti)
            tmp_tiles.push_back(xover_aligned_alloc((size_t)32 * rowDeq + 64));
        std::vector<float> C((size_t)nx * max_ny + 16, -1.f);
        std::map<int, std::vector<uint8_t>> bbufs;
        std::map<int, size_t> bstride;
        auto getB = [&](int btype) -> const uint8_t * {
            std::map<int, std::vector<uint8_t>>::iterator it = bbufs.find(btype);
            if (it != bbufs.end()) return it->second.data();
            size_t rb = ggml_row_size((enum ggml_type)btype, n);
            if (!rb) return nullptr;
            std::vector<uint8_t> B((size_t)max_ny * rb + 64, 0);
            fill_B_valid(btype, B.data(), rb, max_ny, n,
                         (uint64_t)(t + 1) * 100003ull + (uint64_t)btype * 131 + 7);
            bbufs[btype] = std::move(B);
            bstride[btype] = rb;
            return bbufs[btype].data();
        };

        iqk_set_r16_path(w.r16);
        bool conv_ok = A_deq && iqk_convert_repack_for_test((int)t, n, A.data(), rowA, A_deq, 0, nx);
        iqk_set_direct_repacked(false);

        // Validation pass: one probe call per (path, Ny); the first B
        // candidate whose prepare() succeeds wins, per path and Ny.
        auto probe_mul = [&](int ta, const uint8_t * A_, size_t ra, int nxcall, int ny) -> int {
            for (size_t bi = 0; bi < sizeof(kXoverBTypes) / sizeof(kXoverBTypes[0]); ++bi) {
                int bt = kXoverBTypes[bi];
                int64_t bbs = ggml_blck_size((enum ggml_type)bt);
                if (!bbs || n % bbs != 0) continue;
                const uint8_t * B = getB(bt);
                if (!B) continue;
                if (iqk_mul_mat(nxcall, ny, n, ta, A_, (long)ra, bt, B, (long)bstride[bt],
                                C.data(), nxcall, 0, 1)) return bt;
            }
            return -1;
        };
        for (size_t yi = 0; yi < nys.size(); ++yi) {
            int ny = nys[yi];
            // direct
            if (w.first_variant) {
                if (w.via_flag) {
                    iqk_set_direct_repacked(true);
                    w.b_dir[yi] = probe_mul((int)t, A.data(), rowA, w.nx_dir, ny);
                    iqk_set_direct_repacked(false);
                } else if (w.nx_dir > 0) {
                    w.b_dir[yi] = probe_mul((int)t, A.data(), rowA, w.nx_dir, ny);
                } else if (w.cur_thr > 0 && ny < w.cur_thr) {
                    w.b_dir[yi] = probe_mul((int)t, A.data(), rowA, nx, ny);
                }
            }
            // converted kernel (deq is terminal: never re-converts)
            if (conv_ok) {
                w.b_conv[yi] = probe_mul(w.deq, A_deq, rowDeq, nx, ny);
                w.ok_conv[yi] = w.b_conv[yi] >= 0;
            }
            // Production dispatch: try the converted path's B first (the
            // B a converting call wants), then the direct B, then every
            // candidate. Production supplies one B model-wide, so "first
            // combo that prepares" is the honest prod semantics here.
            {
                int cands[8]; int nc = 0;
                int seed_b[2] = { w.b_conv[yi], w.b_dir[yi] };
                for (int s = 0; s < 2; ++s) {
                    if (seed_b[s] < 0) continue;
                    bool dup = false;
                    for (int k = 0; k < nc; ++k) if (cands[k] == seed_b[s]) dup = true;
                    if (!dup) cands[nc++] = seed_b[s];
                }
                for (size_t bi = 0; bi < sizeof(kXoverBTypes) / sizeof(kXoverBTypes[0]); ++bi) {
                    bool dup = false;
                    for (int k = 0; k < nc; ++k) if (cands[k] == kXoverBTypes[bi]) dup = true;
                    if (!dup) cands[nc++] = kXoverBTypes[bi];
                }
                for (int ci = 0; ci < nc && !w.ok_prod[yi]; ++ci) {
                    int bp = cands[ci];
                    int64_t bbs = ggml_blck_size((enum ggml_type)bp);
                    if (!bbs || n % bbs != 0) continue;
                    const uint8_t * B = getB(bp);
                    if (B && iqk_mul_mat(nx, ny, n, (int)t, A.data(), (long)rowA, bp, B,
                                         (long)bstride[bp], C.data(), nx, 0, 1)) {
                        w.b_prod[yi] = bp;
                        w.ok_prod[yi] = 1;
                    }
                }
            }
        }

        const char * suffix = w.multi ? (w.r16 ? "-r16" : "-r8") : "";
        std::vector<double> ms_dir(nys.size(), 0), ms_kern(nys.size(), 0),
                            ms_conv(nys.size(), 0), ms_prod(nys.size(), 0);
        int bdir_any = -1, bconv_any = -1;

        for (size_t yi = 0; yi < nys.size(); ++yi) {
            int ny = nys[yi];
            // ---- direct (first variant only; identical across variants) ----
            if (w.first_variant) {
                if (w.b_dir[yi] >= 0) {
                    const int bt = w.b_dir[yi], nxc = w.nx_dir > 0 ? w.nx_dir : nx;
                    if (bdir_any < 0) bdir_any = bt;
                    const uint8_t * B = getB(bt);
                    const size_t rb = bstride[bt];
                    auto fn = [&]() {
                        if (w.via_flag) iqk_set_direct_repacked(true);
                        run_mt(T, lock_cores, amask, have_mask, [&](int ith, int nth) {
                            iqk_mul_mat(nxc, ny, n, (int)t, A.data(), (long)rowA, bt, B, (long)rb,
                                        C.data(), nxc, ith, nth);
                        });
                        if (w.via_flag) iqk_set_direct_repacked(false);
                    };
                    int reps = 0;
                    Result r; r.op = "xover"; r.quant = w.name; r.path = "direct";
                    r.n = n; r.nrc_x = nxc; r.nrc_y = ny;
                    r.btype = ggml_type_name((enum ggml_type)bt);
                    r.note = "deq=" + deq_name + " cur=" + std::to_string(w.cur_thr) +
                             " via=" + (w.via_flag ? "flag" : (w.nx_dir > 0 ? "nx-trick" : "ny<thr")) + thr_note;
                    r.ms = xover_timed_ms(opt, fn, runs, reps); r.reps = reps;
                    ms_dir[yi] = r.ms;
                    emit(r, 2.0 * ny, (long long)n * nxc, rows_out); ++n_stages;
                } else {
                    printf("  [SKIP] [%d/%d] xover %-14s direct          n=%-5d x=%-5d y=%-3d (no B combo / no forced-direct)\n",
                           ++g_plan_done, g_plan_total, w.name.c_str(), n, nx, ny);
                    ++n_skip;
                }
            }
            // ---- converted kernel only ----
            {
                char pbuf[32]; snprintf(pbuf, sizeof(pbuf), "convkernel%s", suffix);
                if (w.ok_conv[yi]) {
                    const int bt = w.b_conv[yi];
                    if (bconv_any < 0) bconv_any = bt;
                    const uint8_t * B = getB(bt);
                    const size_t rb = bstride[bt];
                    auto fn = [&]() {
                        run_mt(T, lock_cores, amask, have_mask, [&](int ith, int nth) {
                            iqk_mul_mat(nx, ny, n, w.deq, A_deq, (long)rowDeq, bt, B, (long)rb,
                                        C.data(), nx, ith, nth);
                        });
                    };
                    int reps = 0;
                    Result r; r.op = "xover"; r.quant = w.name; r.path = pbuf;
                    r.n = n; r.nrc_x = nx; r.nrc_y = ny;
                    r.btype = ggml_type_name((enum ggml_type)bt);
                    r.note = "deq=" + deq_name + " cur=" + std::to_string(w.cur_thr) + thr_note;
                    r.ms = xover_timed_ms(opt, fn, runs, reps); r.reps = reps;
                    ms_kern[yi] = r.ms;
                    emit(r, 2.0 * ny, (long long)n * nx, rows_out); ++n_stages;
                } else {
                    printf("  [SKIP] [%d/%d] xover %-14s %-16s n=%-5d x=%-5d y=%-3d (no B combo for converted kernel)\n",
                           ++g_plan_done, g_plan_total, w.name.c_str(), pbuf, n, nx, ny);
                    ++n_skip;
                }
            }
            // ---- tiled convert + mul (production tile shape) ----
            {
                char pbuf[32]; snprintf(pbuf, sizeof(pbuf), "convert%s", suffix);
                if (w.ok_conv[yi]) {
                    const int bt = w.b_conv[yi];
                    const uint8_t * B = getB(bt);
                    const size_t rb = bstride[bt];
                    auto fn = [&]() {
                        // Partition the 32-row tiles across workers (one
                        // aligned tile buffer per worker); each worker
                        // converts its tile then immediately muls it hot,
                        // mirroring production per-thread x-slices.
                        run_mt(T, lock_cores, amask, have_mask, [&](int ith, int nth) {
                            uint8_t * tile = tmp_tiles[(size_t)ith];
                            const int units = nx / 32;
                            const int u0 = units * ith / nth;
                            const int u1 = units * (ith + 1) / nth;
                            for (int u = u0; u < u1; ++u) {
                                const int ix = u * 32;
                                iqk_convert_repack_for_test((int)t, n, A.data() + (size_t)ix * rowA, rowA,
                                                            tile, 0, 32);
                                iqk_mul_mat(32, ny, n, w.deq, tile, (long)rowDeq, bt, B, (long)rb,
                                            C.data() + ix, nx, 0, 1);
                            }
                        });
                    };
                    int reps = 0;
                    Result r; r.op = "xover"; r.quant = w.name; r.path = pbuf;
                    r.n = n; r.nrc_x = nx; r.nrc_y = ny;
                    r.btype = ggml_type_name((enum ggml_type)bt);
                    r.note = "deq=" + deq_name + " cur=" + std::to_string(w.cur_thr) + thr_note;
                    r.ms = xover_timed_ms(opt, fn, runs, reps); r.reps = reps;
                    ms_conv[yi] = r.ms;
                    emit(r, 2.0 * ny, (long long)n * nx, rows_out); ++n_stages;
                } else {
                    printf("  [SKIP] [%d/%d] xover %-14s %-16s n=%-5d x=%-5d y=%-3d (converted kernel n/a)\n",
                           ++g_plan_done, g_plan_total, w.name.c_str(), pbuf, n, nx, ny);
                    ++n_skip;
                }
            }
            // ---- production dispatch ----
            {
                char pbuf[32]; snprintf(pbuf, sizeof(pbuf), "prod%s", suffix);
                if (w.ok_prod[yi]) {
                    const int bt = w.b_prod[yi];
                    const uint8_t * B = getB(bt);
                    const size_t rb = bstride[bt];
                    auto fn = [&]() {
                        run_mt(T, lock_cores, amask, have_mask, [&](int ith, int nth) {
                            iqk_mul_mat(nx, ny, n, (int)t, A.data(), (long)rowA, bt, B, (long)rb,
                                        C.data(), nx, ith, nth);
                        });
                    };
                    int reps = 0;
                    Result r; r.op = "xover"; r.quant = w.name; r.path = pbuf;
                    r.n = n; r.nrc_x = nx; r.nrc_y = ny;
                    r.btype = ggml_type_name((enum ggml_type)bt);
                    r.note = "deq=" + deq_name + " cur=" + std::to_string(w.cur_thr) + thr_note;
                    r.ms = xover_timed_ms(opt, fn, runs, reps); r.reps = reps;
                    ms_prod[yi] = r.ms;
                    emit(r, 2.0 * ny, (long long)n * nx, rows_out); ++n_stages;
                } else {
                    printf("  [SKIP] [%d/%d] xover %-14s %-16s n=%-5d x=%-5d y=%-3d (no B combo for production)\n",
                           ++g_plan_done, g_plan_total, w.name.c_str(), pbuf, n, nx, ny);
                    ++n_skip;
                }
            }
        }

        // Per-type verdict: measured crossovers vs the current flip point,
        // plus production regret at/after the flip when it is significant.
        // Direct rows live on the first variant; borrow them for later ones
        // (same n/Nx by construction: both variants share nx0 geometry).
        if (w.first_variant) {
            w.ms_dir_store = ms_dir;
            w.bdir_any_store = bdir_any;
        } else {
            for (size_t k = 0; k < works.size(); ++k) {
                if (works[k].t == t && works[k].first_variant &&
                    works[k].n == n && works[k].ms_dir_store.size() == nys.size()) {
                    ms_dir = works[k].ms_dir_store;
                    if (works[k].bdir_any_store >= 0) bdir_any = works[k].bdir_any_store;
                    break;
                }
            }
        }
        int x_kern = xover_at(ms_dir, ms_kern, nys);
        int x_conv = xover_at(ms_dir, ms_conv, nys);
        char sk[16], st[16];
        if (x_kern > 0) snprintf(sk, sizeof(sk), "%d", x_kern); else snprintf(sk, sizeof(sk), "none");
        if (x_conv > 0) snprintf(st, sizeof(st), "%d", x_conv); else snprintf(st, sizeof(st), "none");
        const char * bd = bdir_any >= 0 ? ggml_type_name((enum ggml_type)bdir_any) : "-";
        const char * bc = bconv_any >= 0 ? ggml_type_name((enum ggml_type)bconv_any) : "-";
        printf("  [XOVER] %-14s deq=%-12s cur=%-4d kernel=%-6s total=%-6s nx=%d n=%d bdir=%s bconv=%s%s\n",
               w.name.c_str(), deq_name.c_str(), w.cur_thr, sk, st, nx, n, bd, bc,
               w.multi ? (w.r16 ? " [r16p]" : " [r8]") : "");
        if (w.cur_thr > 0) {
            for (size_t yi = 0; yi < nys.size(); ++yi) {
                if (nys[yi] < w.cur_thr) continue;
                if (ms_prod[yi] > 0 && ms_dir[yi] > 0 && ms_conv[yi] > 0) {
                    double best = ms_dir[yi] < ms_conv[yi] ? ms_dir[yi] : ms_conv[yi];
                    if (best > 0 && ms_prod[yi] > best * 1.02)
                        printf("  [XOVER-REGRET] %-14s Ny=%d prod=%.4g ms vs best=%.4g (+%.1f%%)\n",
                               w.name.c_str(), nys[yi], ms_prod[yi], best,
                               100.0 * (ms_prod[yi] - best) / best);
                    break;
                }
            }
        }

        iqk_set_r16_path(false);
        iqk_set_direct_repacked(false);
        xover_aligned_free(A_deq);
        for (size_t ti = 0; ti < tmp_tiles.size(); ++ti) xover_aligned_free(tmp_tiles[ti]);
    }

    iqk_set_r16_path(false);
    iqk_set_direct_repacked(false);
    printf("=== xover done: %d stages, %d skips (plan %d/%d) ===\n",
           n_stages, n_skip, g_plan_done, g_plan_total);
    return 0;
#endif
}

// ---- editable flat-file DB ----
static std::string db_key(const std::string & op, const std::string & quant, const std::string & path,
                          int n, int x, int y, const std::string & btype) {
    char k[256];
    snprintf(k, sizeof(k), "%s|%s|%s|%d|%d|%d|%s", op.c_str(), quant.c_str(), path.c_str(), n, x, y, btype.c_str());
    return std::string(k);
}

int db_append(const std::string & db_path, const std::string & label,
              const std::vector<Result> & rows) {
    FILE * f = fopen(db_path.c_str(), "a");
    if (!f) { fprintf(stderr, "bench: cannot append %s\n", db_path.c_str()); return 1; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) {
        fprintf(f, "# iqk bench db: '|' separated, edit freely. Keep field order.\n");
        fprintf(f, "# date|label|simd|build|op|quant|path|n|nrc_x|nrc_y|btype|reps|ms|melem_s|gflops|note\n");
    }
    std::string dt = date_now(), sm = simd_name();
    for (size_t i = 0; i < rows.size(); ++i) {
        const Result & r = rows[i];
        std::string note = r.note;
        for (size_t p = note.find('|'); p != std::string::npos; p = note.find('|')) note[p] = '/';
        // Build comes from the row (child binary's own id in pingpong mode),
        // falling back to this process when a row predates the stamp.
        std::string bd = r.build.empty() ? build_id() : r.build;
        for (size_t p = bd.find('|'); p != std::string::npos; p = bd.find('|')) bd[p] = '/';
        fprintf(f, "%s|%s|%s|%s|%s|%s|%s|%d|%d|%d|%s|%d|%.6g|%.6g|%.6g|%s\n",
                dt.c_str(), label.c_str(), sm.c_str(), bd.c_str(), r.op.c_str(), r.quant.c_str(),
                r.path.c_str(), r.n, r.nrc_x, r.nrc_y, r.btype.c_str(),
                r.reps, r.ms, r.melem_s, r.gflops, note.c_str());
    }
    fclose(f);
    printf("  [BENCH] saved %d rows as '%s' -> %s\n", (int)rows.size(), label.c_str(), db_path.c_str());
    return 0;
}

struct DbRow {
    std::string date, label, simd, build, op, quant, path, btype, note;
    int n, x, y, reps;
    double ms, melem, gflops;
};

static bool db_load(const std::string & db_path, std::vector<DbRow> & out, std::string & err) {
    FILE * f = fopen(db_path.c_str(), "r");
    if (!f) { err = "cannot open " + db_path; return false; }
    char line[4096];
    int lineno = 0, bad = 0, first_bad = 0;
    while (fgets(line, sizeof(line), f)) {
        ++lineno;
        if (!line[0] || line[0] == '#') continue;
        size_t L = strlen(line);
        while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
        if (!L) continue;
        // Dual layout: current 16-field rows carry build at [3]; legacy
        // 15-field rows (pre-stamp DBs) default build to "?". Discriminator
        // is the '@' in a stamped build id (op names never contain '@'), so
        // hand-edited pipes inside an old note still parse as legacy.
        int nsep = 0;
        for (const char * c = line; *c; ++c) if (*c == '|') ++nsep;
        DbRow r;
        if (nsep >= 15) {
            std::string f15[15];
            const char * p = line;
            int fi = 0;
            for (; fi < 15; ++fi) {
                const char * q = strchr(p, '|');
                if (!q) break;
                f15[fi].assign(p, q);
                p = q + 1;
            }
            if (fi == 15 && f15[3].find('@') != std::string::npos) {
                r.note = p;
                r.date = f15[0];
                r.label = f15[1]; r.simd = f15[2]; r.build = f15[3];
                r.op = f15[4]; r.quant = f15[5]; r.path = f15[6]; r.btype = f15[10];
                r.n = atoi(f15[7].c_str()); r.x = atoi(f15[8].c_str()); r.y = atoi(f15[9].c_str());
                r.reps = atoi(f15[11].c_str());
                r.ms = atof(f15[12].c_str()); r.melem = atof(f15[13].c_str()); r.gflops = atof(f15[14].c_str());
                out.push_back(r);
                continue;
            }
        }
        // Split first 14 '|' fields; remainder is note (may contain '|').
        std::string f14[14];
        const char * p = line;
        int fi = 0;
        for (; fi < 14; ++fi) {
            const char * q = strchr(p, '|');
            if (!q) break;
            f14[fi].assign(p, q);
            p = q + 1;
        }
        if (fi < 14) { if (!bad) first_bad = lineno; ++bad; continue; }
        r.note = p;
        r.date = f14[0];
        r.build = "?";
        r.label = f14[1]; r.simd = f14[2]; r.op = f14[3]; r.quant = f14[4];
        r.path = f14[5]; r.btype = f14[9];
        r.n = atoi(f14[6].c_str()); r.x = atoi(f14[7].c_str()); r.y = atoi(f14[8].c_str());
        r.reps = atoi(f14[10].c_str());
        r.ms = atof(f14[11].c_str()); r.melem = atof(f14[12].c_str()); r.gflops = atof(f14[13].c_str());
        (void)0;
        out.push_back(r);
    }
    fclose(f);
    if (bad) fprintf(stderr, "bench: %d malformed lines skipped in %s (first at line %d)\n",
                     bad, db_path.c_str(), first_bad);
    return true;
}

// First simd recorded under a label (empty DB/label -> "?").
static std::string simd_of(const std::vector<DbRow> & rows, const std::string & label) {
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].label == label) return rows[i].simd;
    }
    return "?";
}

// First build id recorded under a label ("MIXED" when one label spans
// several builds, e.g. reused label after rebuild; "?" when unknown).
static std::string build_of(const std::vector<DbRow> & rows, const std::string & label) {
    std::string first;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].label != label || rows[i].build == "?") continue;
        if (first.empty()) first = rows[i].build;
        else if (first != rows[i].build) return "MIXED";
    }
    return first.empty() ? "?" : first;
}

int print_delta(const std::string & db_path, const std::string & a, const std::string & b) {
    std::vector<DbRow> rows;
    std::string err;
    if (!db_load(db_path, rows, err)) { fprintf(stderr, "bench: %s\n", err.c_str()); return 1; }
    // Index B rows by key (last wins on hand-edited dupes).
    struct KMap { std::string key; size_t idx; };
    std::vector<KMap> idx;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].label != b) continue;
        std::string k = db_key(rows[i].op, rows[i].quant, rows[i].path, rows[i].n, rows[i].x, rows[i].y, rows[i].btype);
        bool found = false;
        for (size_t j = 0; j < idx.size(); ++j) {
            if (idx[j].key == k) { idx[j].idx = i; found = true; break; }
        }
        if (!found) { KMap m; m.key = k; m.idx = i; idx.push_back(m); }
    }
    printf("=== bench delta: A='%s' [%s | %s] -> B='%s' [%s | %s] (ms based, negative = faster) ===\n",
           a.c_str(), build_of(rows, a).c_str(), simd_of(rows, a).c_str(),
           b.c_str(), build_of(rows, b).c_str(), simd_of(rows, b).c_str());
    printf("  # A='%s' B='%s'; columns: op quant | n nrc_x nrc_y | A-ms -> B-ms (pct) | A-Melem -> B-Melem; pct<0 means B faster\n",
           a.c_str(), b.c_str());
    int n_match = 0, n_faster = 0, n_slower = 0, n_only_a = 0;
    double sum_pct = 0.0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].label != a) continue;
        std::string k = db_key(rows[i].op, rows[i].quant, rows[i].path, rows[i].n, rows[i].x, rows[i].y, rows[i].btype);
        size_t hit = (size_t)-1;
        for (size_t j = 0; j < idx.size(); ++j) {
            if (idx[j].key == k) { hit = idx[j].idx; break; }
        }
        if (hit == (size_t)-1) { ++n_only_a; continue; }
        const DbRow & A = rows[i], & B = rows[hit];
        double pct = A.ms > 0 ? 100.0 * (B.ms - A.ms) / A.ms : 0.0;
        sum_pct += pct;
        // 2% significance band: pre-warmup-fix A/A runs jittered +/-1..8% on
        // small stages, so 0.5% flagged pure noise. Re-derive from an A/A run
        // if the harness or machine changes.
        if (pct < -2.0) ++n_faster; else if (pct > 2.0) ++n_slower;
        printf("  [DELTA] %-7s %-14s n=%-5d x=%-5d y=%-3d %8.4g -> %8.4g ms (%+7.2f%%)  Melem %8.4g -> %8.4g\n",
               A.op.c_str(), A.quant.c_str(), A.n, A.x, A.y, A.ms, B.ms, pct, A.melem, B.melem);
        ++n_match;
    }
    // B-only rows (added coverage).
    int n_only_b = 0;
    for (size_t j = 0; j < idx.size(); ++j) {
        bool seen = false;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].label != a) continue;
            std::string k = db_key(rows[i].op, rows[i].quant, rows[i].path, rows[i].n, rows[i].x, rows[i].y, rows[i].btype);
            if (k == idx[j].key) { seen = true; break; }
        }
        if (!seen) ++n_only_b;
    }
    printf("=== delta: %d matched (%d faster, %d slower, mean %+.2f%%), %d only-in-%s, %d only-in-%s ===\n",
           n_match, n_faster, n_slower, n_match ? sum_pct / n_match : 0.0,
           n_only_a, a.c_str(), n_only_b, b.c_str());
    return 0;
}

// ---- dual-branch pingpong (see run_pingpong in unit_test.h) ----
static const int kCooldownSec = 5;

static void sleep_sec(int s) {
    std::this_thread::sleep_for(std::chrono::seconds(s));
}

// Capture a child harness's stdout lines. Same-generation binary required
// (older ones print no [BENCH] lines; warned, skipped, never fatal).
static bool run_child_capture(const std::string & cmd, std::vector<std::string> & lines) {
#ifdef _WIN32
    FILE * p = _popen(cmd.c_str(), "r");
#else
    FILE * p = popen(cmd.c_str(), "r");
#endif
    if (!p) return false;
    char buf[4096];
    while (fgets(buf, sizeof(buf), p)) {
        size_t L = strlen(buf);
        while (L && (buf[L - 1] == '\n' || buf[L - 1] == '\r')) buf[--L] = 0;
        lines.emplace_back(buf);
    }
#ifdef _WIN32
    int rc = _pclose(p);
#else
    int rc = pclose(p);
#endif
    return rc == 0;
}

// Parse one "  [BENCH] ..." child stdout line into a Result. Field layout
// mirrors emit() above; the trailing "(note)" is optional. Accepts both the
// current [i/N]-counter layout and the legacy counter-less layout (older
// binaries), so pingpong stays compatible across harness generations.
static bool parse_bench_line(const std::string & line, Result & r) {
    if (line.find("[BENCH]") == std::string::npos) return false;
    char op[16] = "", q[32] = "", path[16] = "", bt[16] = "";
    int n = 0, x = 0, y = 0, reps = 0, ci = 0, cn = 0;
    double ms = 0, me = 0, gf = 0;
    int k = sscanf(line.c_str(), " [BENCH] [%d/%d] %15s %31s %15s n=%d x=%d y=%d B=%15s reps=%d %lg ms/call %lg Melem/s %lg GFLOPS",
                   &ci, &cn, op, q, path, &n, &x, &y, bt, &reps, &ms, &me, &gf);
    if (k < 14) {
        k = sscanf(line.c_str(), " [BENCH] %15s %31s %15s n=%d x=%d y=%d B=%15s reps=%d %lg ms/call %lg Melem/s %lg GFLOPS",
                   op, q, path, &n, &x, &y, bt, &reps, &ms, &me, &gf);
        if (k < 12) return false;
    }
    r.op = op; r.quant = q; r.path = path;
    r.n = n; r.nrc_x = x; r.nrc_y = y; r.btype = bt;
    r.reps = reps; r.ms = ms; r.melem_s = me; r.gflops = gf;
    // Build token stamped by emit() ("build=<branch@hash>", never contains a
    // space by git ref rules). Absent on pre-stamp binaries -> "?".
    r.build = "?";
    const char * bp = strstr(line.c_str(), " build=");
    if (bp) {
        bp += 7;
        const char * be = strchr(bp, ' ');
        std::string b = be ? std::string(bp, be) : std::string(bp);
        if (!b.empty()) r.build = b;
    }
    const char * np = strstr(line.c_str(), "  (");
    if (np) {
        std::string note = np + 3;
        if (!note.empty() && note.back() == ')') note.pop_back();
        r.note = note;
    } else {
        r.note.clear();
    }
    return true;
}

// Validated family chunks (same partition as the manual alternating protocol:
// full coverage, one chunk per tool call, streamable). Fixed table on purpose:
// ad-hoc filters would silently unbalance the A/B comparison.
struct PingFam { const char * name; const char * f[10]; int nf; };
static const PingFam kPingFams[] = {
    { "iq4xs", { "iq4_xs" }, 1 },
    { "kq",    { "q4_K", "q4_k", "q5_K", "q5_k", "q6_K", "q6_k" }, 6 },
    { "q8leg", { "q8", "q4_0", "q5_0", "q6_0", "q4_1", "q5_1", "iq4_nl", "mxfp4", "q8_1" }, 9 },
    { "small", { "iq2", "iq3", "q2_K", "q2_k", "q3_K", "q3_k", "iq1", "q1_0", "pq2", "ptq1" }, 10 },
};

int run_pingpong(const Options & opt, const std::string & exe_b,
                 const std::string & label_a, const std::string & label_b) {
    if (!opt.filters.empty())
        printf("  [WARN] pingpong ignores %d extra --bench-filter (fixed families)\n", (int)opt.filters.size());
    printf("=== pingpong: self [%s] vs '%s' [%s] (5 s cooldown between runs) ===\n",
           label_a.c_str(), exe_b.c_str(), label_b.c_str());
    int rc = 0;
    for (size_t fi = 0; fi < sizeof(kPingFams) / sizeof(kPingFams[0]) && rc == 0; ++fi) {
        const PingFam & fam = kPingFams[fi];
        printf("--- pingpong family %s ---\n", fam.name);
        // A side: self, in-process.
        Options oA = opt;
        oA.filters.clear();
        for (int k = 0; k < fam.nf; ++k) oA.filters.emplace_back(fam.f[k]);
        std::vector<Result> rowsA;
        rc = run(oA, rowsA);
        if (rc == 0) rc = db_append(opt.db_path, label_a, rowsA);
        sleep_sec(kCooldownSec);
        if (rc != 0) break;
        // B side: child harness with the same measurement flags (never
        // --bench-save: the driver appends parsed rows itself).
        std::string cmd = "\"" + exe_b + "\" --bench";
        for (int k = 0; k < fam.nf; ++k) { cmd += " --bench-filter \""; cmd += fam.f[k]; cmd += "\""; }
        cmd += " --bench-threads " + std::to_string(oA.threads < 1 ? 1 : oA.threads);
        { char tb[128]; snprintf(tb, sizeof(tb), " --bench-target-ms %.4g --bench-warmup-ms %.4g", oA.target_ms, oA.warmup_ms); cmd += tb; }
        if (oA.no_spin) cmd += " --bench-no-spin";
        if (oA.fixed_reps > 0) cmd += " --bench-reps " + std::to_string(oA.fixed_reps);
        if (!oA.pcores.empty()) {
            cmd += " --bench-pcores ";
            for (size_t k = 0; k < oA.pcores.size(); ++k) { if (k) cmd += ","; cmd += std::to_string(oA.pcores[k]); }
        } else if (oA.pin_cpu >= 0) {
            cmd += " --bench-pin " + std::to_string(oA.pin_cpu);
        } else if (oA.pin_kind == 1) {
            cmd += " --bench-pin-pcore";
        } else if (oA.pin_kind == 2) {
            cmd += " --bench-pin-ecore";
        }
        cmd += " --bench-db \"" + opt.db_path + "\"";
        std::vector<std::string> bout;
        if (!run_child_capture(cmd, bout)) {
            fprintf(stderr, "pingpong: child run failed for family %s, continuing\n", fam.name);
            sleep_sec(kCooldownSec);
            continue;
        }
        std::vector<Result> rowsB;
        int nbad = 0;
        for (size_t i = 0; i < bout.size(); ++i) {
            if (bout[i].find("[BENCH]") == std::string::npos) continue;
            Result r;
            if (parse_bench_line(bout[i], r)) rowsB.push_back(r);
            else ++nbad;
        }
        if (nbad) printf("  [WARN] pingpong: %d unparsable BENCH lines from child (harness mismatch?)\n", nbad);
        if (rowsB.empty()) {
            fprintf(stderr, "pingpong: no BENCH rows from child for family %s (same-harness binary required)\n", fam.name);
            sleep_sec(kCooldownSec);
            continue;
        }
        // Child build attribution: rows carry the child binary's own stamp
        // (parsed from its [BENCH] lines), printed once per run for the sheet.
        std::string child_build = "?";
        for (size_t i = 0; i < rowsB.size(); ++i)
            if (rowsB[i].build != "?") { child_build = rowsB[i].build; break; }
        printf("  [BENCH] child build=%s (%zu rows, family %s)\n", child_build.c_str(), rowsB.size(), fam.name);
        if (db_append(opt.db_path, label_b, rowsB)) { rc = 1; break; }
        // Live pair table per family (same key rule as print_delta).
        for (size_t i = 0; i < rowsA.size(); ++i) {
            std::string k = db_key(rowsA[i].op, rowsA[i].quant, rowsA[i].path, rowsA[i].n, rowsA[i].nrc_x, rowsA[i].nrc_y, rowsA[i].btype);
            for (size_t j = 0; j < rowsB.size(); ++j) {
                const Result & B = rowsB[j];
                if (k != db_key(B.op, B.quant, B.path, B.n, B.nrc_x, B.nrc_y, B.btype)) continue;
                const Result & A = rowsA[i];
                double pct = A.ms > 0 ? 100.0 * (B.ms - A.ms) / A.ms : 0.0;
                printf("  [PING %s>%s] %-7s %-14s n=%-5d x=%-5d y=%-3d %8.4g -> %8.4g ms (%+7.2f%%)\n",
                       label_a.c_str(), label_b.c_str(),
                       A.op.c_str(), A.quant.c_str(), A.n, A.nrc_x, A.nrc_y, A.ms, B.ms, pct);
                break;
            }
        }
        sleep_sec(kCooldownSec);
    }
    if (rc == 0) rc = print_delta(opt.db_path, label_a, label_b);
    return rc;
}

int export_csv(const std::string & db_path, const std::string & csv_path,
               const std::string & label) {
    std::vector<DbRow> rows;
    std::string err;
    if (!db_load(db_path, rows, err)) { fprintf(stderr, "bench: %s\n", err.c_str()); return 1; }
    FILE * f = fopen(csv_path.c_str(), "w");
    if (!f) { fprintf(stderr, "bench: cannot write %s\n", csv_path.c_str()); return 1; }
    fprintf(f, "label,date,simd,build,op,quant,path,n,nrc_x,nrc_y,btype,reps,ms,melem_s,gflops,note\n");
    auto csvq = [](const std::string & s, char * out, size_t cap) {
        bool q = s.find_first_of(",\"\n") != std::string::npos;
        size_t o = 0;
        if (q && o < cap) out[o++] = '"';
        for (size_t i = 0; i < s.size() && o + 2 < cap; ++i) {
            if (s[i] == '"' && o + 2 < cap) { out[o++] = '"'; out[o++] = '"'; }
            else out[o++] = s[i];
        }
        if (q && o < cap) out[o++] = '"';
        out[o < cap ? o : cap - 1] = 0;
    };
    int n_out = 0;
    char cell[512];
    for (size_t i = 0; i < rows.size(); ++i) {
        const DbRow & r = rows[i];
        if (!label.empty() && r.label != label) continue;
        csvq(r.label, cell, sizeof(cell)); std::string c0 = cell;
        csvq(r.date, cell, sizeof(cell)); std::string cD = cell;
        csvq(r.simd, cell, sizeof(cell)); std::string c1 = cell;
        csvq(r.build, cell, sizeof(cell)); std::string cB = cell;
        csvq(r.op, cell, sizeof(cell)); std::string c2 = cell;
        csvq(r.quant, cell, sizeof(cell)); std::string c3 = cell;
        csvq(r.path, cell, sizeof(cell)); std::string c4 = cell;
        csvq(r.btype, cell, sizeof(cell)); std::string c5 = cell;
        csvq(r.note, cell, sizeof(cell)); std::string c6 = cell;
        fprintf(f, "%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%s,%d,%.6g,%.6g,%.6g,%s\n",
                c0.c_str(), cD.c_str(), c1.c_str(), cB.c_str(), c2.c_str(), c3.c_str(), c4.c_str(),
                r.n, r.x, r.y, c5.c_str(), r.reps, r.ms, r.melem, r.gflops, c6.c_str());
        ++n_out;
    }
    fclose(f);
    printf("  [BENCH] exported %d rows -> %s\n", n_out, csv_path.c_str());
    return 0;
}

} // namespace bench
