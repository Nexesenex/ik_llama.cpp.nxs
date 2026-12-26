//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#if defined(_MSC_VER)
#define _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING
#endif

#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

#include "common.h"
#ifdef GGML_NUMA_SHARD
#include "ggml-numa.h"
#endif
#include "cpu_power.h"
// Change JSON_ASSERT from assert() to GGML_ASSERT:
#define JSON_ASSERT GGML_ASSERT
#include "ggml.h"
#include "llama-moe-cache-policy.h"
#include "llama-vocab.h"
#include "llama.h"
#include "chat.h"
#include "json-schema-to-grammar.h"
#include "iqk_mul_mat.h"
#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <chrono>
#include <cmath>
#include <codecvt>
#include <cstdlib>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#if defined(LLAMA_USE_CURL)
#include <curl/curl.h>
#include <curl/easy.h>
#include <thread>
#include <future>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

#if (defined(GGML_USE_CUDA) || defined(GGML_USE_SYCL))
#define GGML_USE_CUDA_SYCL
#endif

#if (defined(GGML_USE_CUDA) || defined(GGML_USE_SYCL)) || defined(GGML_USE_VULKAN)
#define GGML_USE_CUDA_SYCL_VULKAN
#endif

#if defined(LLAMA_USE_CURL)
#ifdef __linux__
#include <linux/limits.h>
#elif defined(_WIN32)
#define PATH_MAX MAX_PATH
#else
#include <sys/syslimits.h>
#endif
#define LLAMA_CURL_MAX_URL_LENGTH 2084 // Maximum URL Length in Chrome: 2083
#endif // LLAMA_USE_CURL
#ifdef GGML_USE_RPC
#  include "ggml-rpc.h"
#endif
using json = nlohmann::ordered_json;

// Shark GPU clock elevation callback (Windows only)
// Uses a lightweight GPU poller instead of gpushark
#if defined(_WIN32) && defined(GGML_USE_CUDA)
static std::string g_shark_path = "gpu_poller.exe";
static std::vector<std::string> g_shark_args;
static std::vector<int> g_shark_interval_ms; // per-WDDM-GPU (--shark N[,N,...]); set from --shark
static int g_shark_temp_limit  = 85;
static bool g_shark_temp_ok    = true; // decided once at setup, off the decode path
static HANDLE g_shark_process = nullptr;

static bool check_gpu_temp_ok() {
    // Use NVAPI (in-process) instead of spawning nvidia-smi. Fail-open.
    return llama_nvapi_gpu_temp_ok(g_shark_temp_limit);
}

static void common_shark_callback(bool start, void * user_data) {
    (void)user_data;
    if (start) {
        // Temp guard was decided once at setup (g_shark_temp_ok); nothing
        // to check on the decode thread.
        if (!g_shark_temp_ok) {
            return;
        }
        // Launch lightweight GPU poller
        if (g_shark_process != nullptr) {
            return; // already running
        }
        // Check if file exists
        DWORD attrs = GetFileAttributesA(g_shark_path.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            fprintf(stderr, "shark: GPU poller not found at %s\n", g_shark_path.c_str());
            return;
        }

        // Build command line
        std::string cmd = "\"" + g_shark_path + "\"";
        for (const auto & arg : g_shark_args) {
            cmd += " " + arg;
        }
        // Pass the --shark N interval unless the user already set one via --shark-arg
        bool has_interval = false;
        for (const auto & arg : g_shark_args) {
            if (arg.rfind("--interval", 0) == 0) {
                has_interval = true;
                break;
            }
        }
        if (!has_interval) {
            cmd += " --interval ";
            for (size_t k = 0; k < g_shark_interval_ms.size(); ++k) {
                if (k > 0) cmd += ",";
                cmd += std::to_string(g_shark_interval_ms[k]);
            }
        }

        STARTUPINFOA si = { sizeof(si) };
        PROCESS_INFORMATION pi;
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE; // run hidden

        if (CreateProcessA(
                nullptr,
                (LPSTR)cmd.c_str(),
                nullptr, nullptr, FALSE,
                CREATE_NO_WINDOW | DETACHED_PROCESS,
                nullptr, nullptr, &si, &pi)) {
            g_shark_process = pi.hProcess;
            CloseHandle(pi.hThread);
            fprintf(stderr, "shark: launched GPU poller (pid=%d)\n", pi.dwProcessId);
        } else {
            fprintf(stderr, "shark: failed to launch GPU poller (error=%lu)\n", GetLastError());
        }
    } else {
        // Stop GPU poller
        if (g_shark_process != nullptr) {
            if (TerminateProcess(g_shark_process, 0)) {
                fprintf(stderr, "shark: terminated GPU poller\n");
            }
            CloseHandle(g_shark_process);
            g_shark_process = nullptr;
        }
    }
}
#else
static void common_shark_callback(bool start, void * user_data) {
    (void)start;
    (void)user_data;
}
#endif

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

void common_power_throttle_init(common_power_throttle & throttle, int32_t percent) {
    throttle.percent      = percent > 0 ? std::min<int32_t>(percent, 100) : 100;
    throttle.batch_avg_us = 0.0;
    throttle.token_avg_us = 0.0;
}

bool common_power_throttle_enabled(const common_power_throttle * throttle) {
    return throttle != nullptr && throttle->percent > 0 && throttle->percent < 100;
}

int64_t common_power_sleep_us(double work_us, int32_t percent) {
    if (percent <= 0 || percent >= 100 || work_us <= 0.0 || !std::isfinite(work_us)) {
        return 0;
    }
    const double sleep_us = work_us * (100.0 - percent) / percent;
    return (sleep_us >= 1.0 && std::isfinite(sleep_us)) ? (int64_t) sleep_us : 0;
}

int common_power_decode(llama_context * ctx, llama_batch batch, common_power_throttle * throttle) {
    if (!common_power_throttle_enabled(throttle)) {
        return llama_decode(ctx, batch);
    }

    const int64_t t_start_us = llama_time_us();
    const int ret = llama_decode(ctx, batch);
    if (ret != 0) {
        return ret;
    }

    // Synchronize for accurate timing on async backends.
    llama_synchronize(ctx);

    const double elapsed_us = (double) (llama_time_us() - t_start_us);
    double & avg_us = batch.n_tokens == 1 ? throttle->token_avg_us : throttle->batch_avg_us;

    // EMA to avoid over-sleeping on outliers.
    constexpr double alpha = 0.25;
    avg_us = avg_us > 0.0 ? (1.0 - alpha) * avg_us + alpha * elapsed_us : elapsed_us;

    // Sleep after the batch; the average duty cycle is p%.
    const int64_t sleep_us = common_power_sleep_us(avg_us, throttle->percent);
    if (sleep_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
    }

    return 0;
}

bool common_speculative_type_is_dflash_family(enum common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DFLASH || type == COMMON_SPECULATIVE_TYPE_DSPARK;
}

bool common_speculative_type_uses_target_features(enum common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_MTP || common_speculative_type_is_dflash_family(type);
}

bool common_speculative_type_is_self_spec(enum common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
        case COMMON_SPECULATIVE_TYPE_SUFFIX:
            return true;
        default:
            return false;
    }
}

static int32_t common_speculative_stage_effective_n_max(
        const common_params_speculative & params,
        const common_speculative_stage_params & stage) {
    return stage.has_n_max_override() ? stage.n_max : params.n_max;
}

static int32_t common_speculative_stage_effective_n_min(
        const common_params_speculative & params,
        const common_speculative_stage_params & stage) {
    return stage.has_n_min_override() ? stage.n_min : params.n_min;
}

std::vector<common_speculative_stage_params> common_params_speculative::get_resolved_stages() const {
    if (!stages.empty()) {
        std::vector<common_speculative_stage_params> resolved;
        resolved.reserve(stages.size());

        for (const auto & stage : stages) {
            if (stage.type != COMMON_SPECULATIVE_TYPE_NONE) {
                resolved.push_back(stage);
            }
        }

        return resolved;
    }

    if (type == COMMON_SPECULATIVE_TYPE_NONE) {
        return {};
    }

    return {{ .type = type }};
}

common_params_speculative common_params_speculative::with_stage_overrides(const common_speculative_stage_params & stage) const {
    common_params_speculative result = *this;

    result.type = stage.type;

    if (stage.has_n_max_override()) {
        result.n_max = stage.n_max;
    }
    if (stage.has_n_min_override()) {
        result.n_min = stage.n_min;
    }
    if (stage.has_p_min_override()) {
        result.p_min = stage.p_min;
        result.p_min_auto = stage.p_min_auto;
    }
    if (stage.has_mtp_heads_override()) {
        result.mtp_heads = stage.mtp_heads;
    }
    if (stage.has_ngram_size_n_override()) {
        result.ngram_size_n = stage.ngram_size_n;
        result.ngram_mod.reset();
    }
    if (stage.has_ngram_size_m_override()) {
        result.ngram_size_m = stage.ngram_size_m;
    }
    if (stage.has_ngram_min_hits_override()) {
        result.ngram_min_hits = stage.ngram_min_hits;
    }
    if (stage.has_suffix_min_match_len_override()) {
        result.suffix_min_match_len = stage.suffix_min_match_len;
    }
    if (stage.has_suffix_max_depth_override()) {
        result.suffix_max_depth = stage.suffix_max_depth;
    }
    if (stage.has_suffix_corpus_override()) {
        result.suffix_corpus = stage.suffix_corpus;
    }

    result.n_max = std::max(result.n_max, 0);
    result.n_min = std::max(0, std::min(result.n_min, result.n_max));
    result.mtp_heads = std::max(result.mtp_heads, 0);
    result.stages.clear();

    return result;
}

bool common_params_speculative::has_stage_chain() const {
    return !get_resolved_stages().empty();
}

bool common_params_speculative::has_stage_type(common_speculative_type stage_type) const {
    const auto resolved = get_resolved_stages();
    return std::any_of(resolved.begin(), resolved.end(), [stage_type](const common_speculative_stage_params & stage) {
        return stage.type == stage_type;
    });
}

bool common_params_speculative::has_dflash_family_stage() const {
    const auto resolved = get_resolved_stages();
    return std::any_of(resolved.begin(), resolved.end(), [](const common_speculative_stage_params & stage) {
        return common_speculative_type_is_dflash_family(stage.type);
    });
}

bool common_params_speculative::uses_target_features() const {
    const auto resolved = get_resolved_stages();
    return std::any_of(resolved.begin(), resolved.end(), [](const common_speculative_stage_params & stage) {
        return common_speculative_type_uses_target_features(stage.type);
    });
}

void common_params_speculative::remove_stage_type(common_speculative_type stage_type) {
    stages.erase(std::remove_if(stages.begin(), stages.end(), [stage_type](const common_speculative_stage_params & stage) {
        return stage.type == stage_type;
    }), stages.end());

    if (type == stage_type) {
        const auto resolved = get_resolved_stages();
        type = resolved.empty() ? COMMON_SPECULATIVE_TYPE_NONE : resolved.front().type;
    }
}

bool common_params_speculative::has_composite_stage_chain() const {
    return get_resolved_stages().size() > 1;
}

bool common_params_speculative::needs_dft_model() const {
    return has_stage_type(COMMON_SPECULATIVE_TYPE_DRAFT) ||
        has_dflash_family_stage() ||
        (has_stage_type(COMMON_SPECULATIVE_TYPE_MTP) && has_dft());
}

void common_params_speculative::clear_dft() {
    if (model_dft != nullptr) {
        llama_free_model(model_dft);
        model_dft = nullptr;
    }

    model.clear();
    params.clear();
    mparams_dft.path.clear();
    cparams_dft = llama_context_default_params();
}

int32_t common_params_speculative::get_max_stage_n_max() const {
    const auto resolved = get_resolved_stages();
    if (resolved.empty()) {
        return std::max(n_max, 0);
    }

    int32_t max_n_max = 0;
    for (const auto & stage : resolved) {
        max_n_max = std::max(max_n_max, common_speculative_stage_effective_n_max(*this, stage));
    }

    return std::max(max_n_max, 0);
}

int32_t common_params_speculative::get_min_usable_stage_n_min() const {
    const auto resolved = get_resolved_stages();
    if (resolved.empty()) {
        return std::max(0, std::min(n_min, n_max));
    }

    int32_t min_n_min = INT_MAX;
    for (const auto & stage : resolved) {
        min_n_min = std::min(min_n_min, std::max(0, std::min(common_speculative_stage_effective_n_min(*this, stage), common_speculative_stage_effective_n_max(*this, stage))));
    }

    return min_n_min == INT_MAX ? 0 : min_n_min;
}

bool common_speculative_validate_chain(const common_params_speculative & params, std::string * error) {
    const auto fail = [error](const std::string & msg) {
        if (error != nullptr) {
            *error = msg;
        }
        return false;
    };

    const auto resolved = params.get_resolved_stages();
    if (resolved.empty()) {
        return true;
    }

    if (resolved.size() > 2) {
        return fail("at most two speculative stages are supported in this PR");
    }

    std::unordered_set<int> seen_types;
    for (const auto & stage : resolved) {
        if (stage.type == COMMON_SPECULATIVE_TYPE_NONE && resolved.size() > 1) {
            return fail("the 'none' speculative stage cannot be combined with other stages");
        }

        if (!seen_types.insert((int) stage.type).second) {
            return fail("duplicate speculative stage type in chain: " + common_speculative_type_to_str(stage.type));
        }

        const auto stage_params = params.with_stage_overrides(stage);
        if (stage_params.n_min > stage_params.n_max) {
            return fail("speculative stage has n_min greater than n_max");
        }

        if ((stage.type == COMMON_SPECULATIVE_TYPE_DRAFT || common_speculative_type_is_dflash_family(stage.type)) && !params.has_dft()) {
            return fail(common_speculative_type_to_str(stage.type) + " speculative stage requires a draft model (-md/--model-draft)");
        }

    }

    if (resolved.size() == 2) {
        const auto first = resolved[0].type;
        const auto second = resolved[1].type;

        if (!common_speculative_type_is_self_spec(first)) {
            return fail("two-stage speculative mode currently requires a self-spec stage first");
        }

        if (second != COMMON_SPECULATIVE_TYPE_MTP && second != COMMON_SPECULATIVE_TYPE_DRAFT) {
            return fail("two-stage speculative mode currently supports only MTP or draft-model fallback after self-spec");
        }
    }

    return true;
}

std::string common_speculative_stage_chain_to_str(const common_params_speculative & params) {
    const auto resolved = params.get_resolved_stages();
    if (resolved.empty()) {
        return "none";
    }

    std::ostringstream oss;
    for (size_t i = 0; i < resolved.size(); ++i) {
        if (i > 0) {
            oss << " -> ";
        }
        oss << common_speculative_type_to_str(resolved[i].type);
    }

    return oss.str();
}
//
// Environment variable utils
//

template<typename T>
static typename std::enable_if<std::is_same<T, std::string>::value, void>::type
get_env(std::string name, T & target) {
    char * value = std::getenv(name.c_str());
    target = value ? std::string(value) : target;
}

template<typename T>
static typename std::enable_if<!std::is_same<T, bool>::value && std::is_integral<T>::value, void>::type
get_env(std::string name, T & target) {
    char * value = std::getenv(name.c_str());
    target = value ? std::stoi(value) : target;
}

template<typename T>
static typename std::enable_if<std::is_floating_point<T>::value, void>::type
get_env(std::string name, T & target) {
    char * value = std::getenv(name.c_str());
    target = value ? std::stof(value) : target;
}

template<typename T>
static typename std::enable_if<std::is_same<T, bool>::value, void>::type
get_env(std::string name, T & target) {
    char * value = std::getenv(name.c_str());
    if (value) {
        std::string val(value);
        target = val == "1" || val == "true";
    }
}

//
// OMP env utils (CLI-managed OpenMP controls for bench automation)
//
static void common_set_process_env_var(const char * name, const std::string & value) {
    if (value.empty()) {
        return;
    }
#if defined(_WIN32)
    // _putenv updates the CRT env seen by getenv/OpenMP runtime; mirror to the
    // OS env as well so child processes and dump scripts observe the same value.
    std::string entry = std::string(name) + "=" + value;
    _putenv(entry.c_str());
    SetEnvironmentVariableA(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

static void common_unset_process_env_var(const char * name) {
#if defined(_WIN32)
    _putenv((std::string(name) + "=").c_str()); // empty value removes the var
    SetEnvironmentVariableA(name, nullptr);
#else
    unsetenv(name);
#endif
}

// Tri-state presence flag: 0 = untouched, >0 = set VAR=1, <0 = remove VAR.
static void common_set_process_env_flag(const char * name, int state) {
    if (state > 0) {
        common_set_process_env_var(name, "1");
    } else if (state < 0) {
        common_unset_process_env_var(name);
    }
}

static std::string common_omp_env_get(const char * name) {
    const char * v = std::getenv(name);
    return v ? std::string(v) : std::string("<unset>");
}

std::string common_omp_env_snapshot(void) {
    std::ostringstream os;
    os << "OMP_WAIT_POLICY="    << common_omp_env_get("OMP_WAIT_POLICY")    << " "
       << "OMP_PROC_BIND="      << common_omp_env_get("OMP_PROC_BIND")      << " "
       << "OMP_PLACES="         << common_omp_env_get("OMP_PLACES")         << " "
       << "OMP_DYNAMIC="        << common_omp_env_get("OMP_DYNAMIC")        << " "
       << "OMP_SCHEDULE="       << common_omp_env_get("OMP_SCHEDULE")       << " "
       << "OMP_THREAD_LIMIT="   << common_omp_env_get("OMP_THREAD_LIMIT")   << " "
       << "OMP_MAX_ACTIVE_LEVELS=" << common_omp_env_get("OMP_MAX_ACTIVE_LEVELS") << " "
       << "OMP_STACKSIZE="      << common_omp_env_get("OMP_STACKSIZE")      << " "
       << "KMP_BLOCKTIME="      << common_omp_env_get("KMP_BLOCKTIME")      << " "
       << "KMP_AFFINITY="       << common_omp_env_get("KMP_AFFINITY")        << " "
       << "GOMP_CPU_AFFINITY="  << common_omp_env_get("GOMP_CPU_AFFINITY");
    return os.str();
}

std::string common_openmp_runtime_info(void) {
#if defined(_WIN32)
    // Probe the OpenMP runtime actually loaded by this process, in order:
    // upstream LLVM layout, VS-bundled LLVM naming, Intel classic, MSVC, MinGW.
    // GetModuleHandleA only queries (never loads), so this is safe to call
    // at startup logging time: ggml links the runtime, hence it is already
    // resident once the process starts.
    struct omp_module_candidate {
        const char * module;
        const char * variant; // LLVM (libomp) vs MSVC (vcomp) vs GCC (libgomp)
    };
    static const omp_module_candidate candidates[] = {
        { "libomp.dll",           "LLVM"       },
        { "libomp140.x86_64.dll", "LLVM"       },
        { "libiomp5md.dll",       "LLVM-Intel" },
        { "vcomp140.dll",         "MSVC"       },
        { "vcomp140d.dll",        "MSVC-debug" },
        { "libgomp-1.dll",        "GCC"        },
    };
    for (const auto & cand : candidates) {
        HMODULE h = GetModuleHandleA(cand.module);
        if (!h) {
            continue;
        }
        char path[MAX_PATH];
        const DWORD n = GetModuleFileNameA(h, path, sizeof(path));
        const char * probe = n ? path : cand.module;
        std::string filever = "<no-version-info>";
        DWORD handle = 0;
        const DWORD sz = GetFileVersionInfoSizeA(probe, &handle);
        if (sz) {
            std::vector<BYTE> buf(sz);
            if (GetFileVersionInfoA(probe, handle, sz, buf.data())) {
                VS_FIXEDFILEINFO * fi = nullptr;
                UINT len = 0;
                if (VerQueryValueA(buf.data(), "\\", (void **) &fi, &len) && fi) {
                    char vb[64];
                    snprintf(vb, sizeof(vb), "%u.%u.%u.%u",
                        (unsigned) HIWORD(fi->dwFileVersionMS), (unsigned) LOWORD(fi->dwFileVersionMS),
                        (unsigned) HIWORD(fi->dwFileVersionLS), (unsigned) LOWORD(fi->dwFileVersionLS));
                    filever = vb;
                }
            }
        }
        std::ostringstream os;
        os << cand.variant << " OpenMP " << filever << " [" << (n ? path : cand.module) << "]";
        return os.str();
    }
    return "no OpenMP runtime loaded (OpenMP off or static no-op)";
#else
    // Non-Windows: no module probe implemented; report the compile-time spec.
#ifdef _OPENMP
    return "OpenMP spec " + std::to_string(_OPENMP) + " (runtime probe: Windows-only)";
#else
    return "no OpenMP runtime loaded (OpenMP off or static no-op)";
#endif
#endif
}

void common_apply_omp_env(const gpt_params & params) {
    // Typed flags first, generic --omp VAR=VAL last (generic wins on conflict).
    // Must run BEFORE the first OpenMP parallel region; the OpenMP runtime
    // reads these vars lazily at first parallel entry, so applying right after
    // arg parse (before llama_backend_init / model load) is sufficient.
    // NOTE: ggml pins thread count via `num_threads(n_threads)`, so -t wins
    // over any OMP_NUM_THREADS passed via --omp (warn below instead of failing).
    common_set_process_env_var("OMP_WAIT_POLICY",  params.omp_wait_policy);
    common_set_process_env_var("OMP_PROC_BIND",    params.omp_proc_bind);
    common_set_process_env_var("OMP_PLACES",       params.omp_places);
    common_set_process_env_var("OMP_DYNAMIC",      params.omp_dynamic);
    common_set_process_env_var("OMP_SCHEDULE",     params.omp_schedule);
    common_set_process_env_var("OMP_THREAD_LIMIT", params.omp_thread_limit);
    common_set_process_env_var("OMP_MAX_ACTIVE_LEVELS", params.omp_max_active_levels);
    common_set_process_env_var("OMP_STACKSIZE",    params.omp_stacksize);
    common_set_process_env_var("KMP_BLOCKTIME",    params.omp_blocktime);
    common_set_process_env_var("KMP_AFFINITY",     params.omp_affinity);
    if (params.omp_display_env) {
        common_set_process_env_var("OMP_DISPLAY_ENV",     "TRUE");
        common_set_process_env_var("OMP_DISPLAY_AFFINITY", "TRUE");
    }
    for (const auto & kv : params.omp_env) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
            LOG_WRN("%s: ignoring malformed --omp entry '%s' (expected VAR=VAL)\n", __func__, kv.c_str());
            continue;
        }
        const std::string name  = kv.substr(0, eq);
        const std::string value = kv.substr(eq + 1);
        if (name == "OMP_NUM_THREADS") {
            LOG_WRN("%s: OMP_NUM_THREADS=%s will be overridden by -t/--threads (%d): ggml uses num_threads(n_threads)\n",
                    __func__, value.c_str(), params.n_threads);
        }
#if defined(_WIN32)
        std::string entry = name + "=" + value;
        _putenv(entry.c_str());
        SetEnvironmentVariableA(name.c_str(), value.c_str());
#else
        setenv(name.c_str(), value.c_str(), 1);
#endif
    }
    if (!params.omp_wait_policy.empty()  || !params.omp_proc_bind.empty() ||
        !params.omp_places.empty()       || !params.omp_dynamic.empty()   ||
        !params.omp_schedule.empty()     || !params.omp_thread_limit.empty() ||
        !params.omp_max_active_levels.empty() ||
        !params.omp_stacksize.empty()    || !params.omp_blocktime.empty() ||
        !params.omp_affinity.empty()     || !params.omp_env.empty() ||
        params.omp_display_env) {
        LOG_INF("%s: OMP env applied: %s\n", __func__, common_omp_env_snapshot().c_str());
    }
}

std::string common_ggml_cpu_env_snapshot(void) {
    std::ostringstream os;
    os << "GGML_SCHED_DEBUG="       << common_omp_env_get("GGML_SCHED_DEBUG")       << " "
       << "GGML_MOE_PREFETCH_AHEAD=" << common_omp_env_get("GGML_MOE_PREFETCH_AHEAD") << " "
       << "GGML_MOE_PREFETCH_DEBUG=" << common_omp_env_get("GGML_MOE_PREFETCH_DEBUG") << " "
       << "GGML_HYBRID="            << common_omp_env_get("GGML_HYBRID");
    return os.str();
}

void common_apply_ggml_cpu_env(const gpt_params & params) {
    // Value vars first, presence flags, then generic --ggml-env[] in order
    // (generic wins on conflict). Must run BEFORE backend init / model load:
    // ggml reads several of these once into statics.
    common_set_process_env_var("GGML_MOE_PREFETCH_AHEAD", params.ggml_moe_prefetch_ahead);
    common_set_process_env_var("GGML_HYBRID",             params.ggml_hybrid);
    common_set_process_env_flag("GGML_SCHED_DEBUG",       params.ggml_sched_debug);
    common_set_process_env_flag("GGML_MOE_PREFETCH_DEBUG", params.ggml_moe_prefetch_debug);
    for (const auto & kv : params.ggml_env) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
            LOG_WRN("%s: ignoring malformed --ggml-env entry '%s' (expected VAR=VAL)\n", __func__, kv.c_str());
            continue;
        }
        const std::string name  = kv.substr(0, eq);
        const std::string value = kv.substr(eq + 1);
#if defined(_WIN32)
        _putenv((name + "=" + value).c_str());
        SetEnvironmentVariableA(name.c_str(), value.c_str());
#else
        setenv(name.c_str(), value.c_str(), 1);
#endif
    }
    if (!params.ggml_moe_prefetch_ahead.empty() || !params.ggml_hybrid.empty() ||
        params.ggml_sched_debug != 0 || params.ggml_moe_prefetch_debug != 0 ||
        !params.ggml_env.empty()) {
        LOG_INF("%s: GGML CPU env applied: %s\n", __func__, common_ggml_cpu_env_snapshot().c_str());
    }
}

std::string common_ggml_cuda_env_snapshot(void) {
    std::ostringstream os;
    os << "CUDA_DEVICE_ORDER="             << common_omp_env_get("CUDA_DEVICE_ORDER")             << " "
       << "CUDA_VISIBLE_DEVICES="          << common_omp_env_get("CUDA_VISIBLE_DEVICES")          << " "
       << "GGML_CUDA_ENABLE_UNIFIED_MEMORY=" << common_omp_env_get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") << " "
       << "GGML_CUDA_NO_PINNED="           << common_omp_env_get("GGML_CUDA_NO_PINNED")           << " "
       << "GGML_CUDA_NO_PINNED_WEIGHTS="   << common_omp_env_get("GGML_CUDA_NO_PINNED_WEIGHTS")   << " "
       << "GGML_CUDA_HOST_MALLOC_THP="     << common_omp_env_get("GGML_CUDA_HOST_MALLOC_THP")     << " "
       << "GGML_CUDA_PINNED_CAP_GIB="      << common_omp_env_get("GGML_CUDA_PINNED_CAP_GIB")      << " "
       << "GGML_CUDA_HOST_CHUNK_GIB="      << common_omp_env_get("GGML_CUDA_HOST_CHUNK_GIB")      << " "
       << "GGML_CUDA_DISABLE_GRAPHS="      << common_omp_env_get("GGML_CUDA_DISABLE_GRAPHS")      << " "
       << "GGML_CUDA_REGISTER_HOST="       << common_omp_env_get("GGML_CUDA_REGISTER_HOST");
    return os.str();
}

void common_apply_ggml_cuda_env(const gpt_params & params) {
    // Value vars first, presence flags, no generic list here: the shared
    // --ggml-env passthrough (CPU commit) already covers any GGML_* var and
    // is applied inside common_apply_ggml_cpu_env(); callers must invoke the
    // CPU applier before this one so generic entries do not clobber typed
    // CUDA values. Must run BEFORE backend init / model load.
    common_set_process_env_var("CUDA_DEVICE_ORDER",        params.cuda_device_order);
    common_set_process_env_var("CUDA_VISIBLE_DEVICES",       params.cuda_visible_devices);
    common_set_process_env_var("GGML_CUDA_PINNED_CAP_GIB", params.cuda_pinned_cap_gib);
    common_set_process_env_var("GGML_CUDA_HOST_CHUNK_GIB", params.cuda_host_chunk_gib);
    common_set_process_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY", params.cuda_enable_unified_memory);
    common_set_process_env_flag("GGML_CUDA_NO_PINNED",             params.cuda_no_pinned);
    common_set_process_env_flag("GGML_CUDA_NO_PINNED_WEIGHTS",     params.cuda_no_pinned_weights);
    common_set_process_env_flag("GGML_CUDA_HOST_MALLOC_THP",       params.cuda_host_malloc_thp);
    common_set_process_env_flag("GGML_CUDA_DISABLE_GRAPHS",        params.cuda_disable_graphs);
    common_set_process_env_flag("GGML_CUDA_REGISTER_HOST",         params.cuda_register_host);
    if (!params.cuda_device_order.empty() || !params.cuda_visible_devices.empty() ||
        !params.cuda_pinned_cap_gib.empty() || !params.cuda_host_chunk_gib.empty() ||
        params.cuda_enable_unified_memory != 0 ||
        params.cuda_no_pinned != 0 || params.cuda_no_pinned_weights != 0 ||
        params.cuda_host_malloc_thp != 0 || params.cuda_disable_graphs != 0 ||
        params.cuda_register_host != 0) {
        LOG_INF("%s: GGML CUDA env applied: %s\n", __func__, common_ggml_cuda_env_snapshot().c_str());
    }
}

//
// CPU utils
//

#ifdef __linux__
static std::string cpu_physical_core_key(int cpu) {
    std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
        + std::to_string(cpu) + "/topology/thread_siblings_list");
    std::string line;
    if (!std::getline(thread_siblings, line)) {
        return {};
    }
    return line;
}
#endif

int32_t cpu_get_num_physical_cores() {
#ifdef __linux__
    // enumerate the set of thread siblings, num entries is num cores
    std::unordered_set<std::string> siblings;
    const long n_cpu_conf = sysconf(_SC_NPROCESSORS_CONF);
    const int  n_cpu      = n_cpu_conf > 0 ? (int) std::min((long) CPU_SETSIZE, n_cpu_conf) : (int) CPU_SETSIZE;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        const std::string key = cpu_physical_core_key(cpu);
        if (!key.empty()) { // skip cpus with no topology (offline / holes)
            siblings.insert(key);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    int32_t num_logical_cores  = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += 1;
            num_logical_cores  += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(reinterpret_cast<char*>(info) + info->Size);
    }

    if (num_physical_cores > 0) {
        return num_physical_cores;
    }
    return default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

int32_t cpu_get_num_logical_cores() {
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (int32_t)n_threads : 1;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

struct cpu_affinity_restore {
    cpu_set_t prev;
    bool      active = false;

    ~cpu_affinity_restore() {
        if (active) {
            pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
        }
    }
};

// cores of one class (P/E): primaries, then SMT siblings
static std::vector<int32_t> cpu_detect_cores(bool with_siblings, bool efficiency) {
    std::vector<int32_t> primaries;
    std::vector<int32_t> extra;

    int n_cpu = sysconf(_SC_NPROCESSORS_CONF); // covers holes from offline cpus
    if (n_cpu < 1 || !is_hybrid_cpu()) {
        return primaries;
    }
    n_cpu = std::min(n_cpu, (int) CPU_SETSIZE);

    cpu_affinity_restore restore;
    if (pthread_getaffinity_np(pthread_self(), sizeof(restore.prev), &restore.prev)) {
        return primaries;
    }
    restore.active = true;

    const cpu_set_t & affinity = restore.prev;

    std::unordered_set<std::string> seen;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (!CPU_ISSET(cpu, &affinity)) { // stay within the affinity we were started with
            continue;
        }
        if (pin_cpu(cpu)) {
            primaries.clear();
            extra.clear();
            break;
        }
        if (is_running_on_efficiency_core() != efficiency) {
            // E-cores harm lockstep threading
            continue;
        }

        const std::string key = cpu_physical_core_key(cpu);
        if (key.empty()) {
            continue; // cannot tell siblings apart, better skip than double count
        }
        if (seen.insert(key).second) {
            primaries.push_back(cpu);
        } else if (with_siblings) {
            extra.push_back(cpu);
        }
    }

    primaries.insert(primaries.end(), extra.begin(), extra.end());
    return primaries;
}

std::vector<int32_t> cpu_get_math_cpus() {
    static const std::vector<int32_t> cpus = cpu_detect_cores(false, false);
    return cpus;
}

std::vector<int32_t> cpu_get_efficiency_cpus() {
    static const std::vector<int32_t> cpus = cpu_detect_cores(false, true);
    return cpus;
}

static std::vector<int32_t> cpu_affinity_auto_cpus() {
    static const std::vector<int32_t> cpus = cpu_detect_cores(true, false);
    return cpus;
}

static std::vector<int32_t> cpu_affinity_auto_cpus_draft() {
    static const std::vector<int32_t> cpus = cpu_detect_cores(true, true);
    return cpus;
}

// drop CPUs outside the process affinity (taskset/cgroup)
static std::vector<int32_t> cpu_affinity_filter(const std::vector<int32_t> & cpus) {
    if (cpus.empty()) {
        return cpus;
    }

    cpu_set_t affinity;
    if (pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
        return cpus;
    }

    std::vector<int32_t> result;
    for (const int32_t cpu : cpus) {
        if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &affinity)) {
            result.push_back(cpu);
        } else {
            fprintf(stderr, "warning: CPU %d is outside the process affinity, ignored\n", cpu);
        }
    }
    return result;
}

#elif defined(_WIN32)
// flat logical CPU id -> owning core, in GetLogicalProcessorInformationEx
// (RelationProcessorCore) order; same mapping as ggml/src/ggml.c pinning
struct win_flat_cpu {
    WORD group;
    int  bit;
    int  core;       // index of the RelationProcessorCore record
    BYTE efficiency; // EfficiencyClass of that core
};

static std::vector<win_flat_cpu> win_flat_cpus() {
    std::vector<win_flat_cpu> cpus;

    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return cpus;
        }
    }
    if (len == 0) {
        return cpus;
    }

    // malloc: suitably aligned for SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX * buf =
        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) malloc(len);
    if (!buf) {
        return cpus;
    }
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, buf, &len)) {
        free(buf);
        return cpus;
    }

    int core = 0;
    const char * ptr = (const char *) buf;
    const char * end = (const char *) buf + len;
    while (ptr < end) {
        const auto * info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(ptr);
        if (info->Size == 0) {
            break;
        }
        if (info->Relationship == RelationProcessorCore) {
            for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                const KAFFINITY mask = (KAFFINITY) info->Processor.GroupMask[g].Mask;
                const WORD      grp  = info->Processor.GroupMask[g].Group;
                // bound by KAFFINITY width: 32 LPs/group on 32-bit, 64 on 64-bit
                for (int bit = 0; bit < (int)(sizeof(KAFFINITY) * 8); ++bit) {
                    if (!(mask & ((KAFFINITY) 1 << bit))) {
                        continue;
                    }
                    // ids past ggml's topology table cannot be pinned:
                    // stop so they are reported as out of topology
                    if ((int) cpus.size() >= GGML_MAX_CPU_AFFINITY) {
                        free(buf);
                        return cpus;
                    }
                    // Older mingw-w64 headers lack the EfficiencyClass member (the byte
                    // sits at offset 1, declared as Reserved[0]); read it by offset there.
#if defined(__MINGW32__)
                    const BYTE efficiency_class = ((const BYTE *) &info->Processor)[1];
#else
                    const BYTE efficiency_class = info->Processor.EfficiencyClass;
#endif
                    cpus.push_back({grp, bit, core, efficiency_class});
                }
            }
            ++core;
        }
        ptr += info->Size;
    }

    free(buf);
    return cpus;
}

// Windows hybrid detection via EfficiencyClass: primaries first, then SMT
// siblings; respects start affinity, GGML_HYBRID=0 disables. Uniform -> empty.
static std::vector<int32_t> cpu_detect_cores_win(bool with_siblings, bool efficiency) {
    std::vector<int32_t> primaries;
    std::vector<int32_t> extra;

    const char * env = getenv("GGML_HYBRID");
    if (env && env[0] == '0') {
        return primaries;
    }

    const std::vector<win_flat_cpu> flat = win_flat_cpus();
    if (flat.empty()) {
        return primaries;
    }

    // EfficiencyClass range; uniform (min == max) means no hybrid
    BYTE max_eff = 0, min_eff = 255;
    for (const win_flat_cpu & cpu : flat) {
        max_eff = std::max(max_eff, cpu.efficiency);
        min_eff = std::min(min_eff, cpu.efficiency);
    }
    if (min_eff >= max_eff) {
        return primaries; // uniform cores, no hybrid
    }

    // process affinity filter for single-group systems
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool have_proc_mask =
        GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0;

    // primaries then SMT siblings, in flat-id order
    int  last_core = -1;
    bool picked    = false;
    for (int id = 0; id < (int) flat.size(); ++id) {
        const win_flat_cpu & cpu = flat[id];
        if (cpu.core != last_core) {
            last_core = cpu.core;
            picked    = false; // one thread per physical core (HT-less OK)
        }
        const bool is_efficiency = cpu.efficiency != max_eff; // higher class = P-core
        if (is_efficiency != efficiency) {
            continue; // other class LP, still counts for flat ids
        }
        // single-group filter: skip LPs outside our start affinity (e.g. start /affinity)
        // multi-group (>64 CPUs): Group != 0 is included (limitation, ggml pin warns on failure)
        if (have_proc_mask && cpu.group == 0 && !(proc_mask & ((DWORD_PTR) 1 << cpu.bit))) {
            continue;
        }
        if (!picked) {
            primaries.push_back(id);
            picked = true;
        } else if (with_siblings) {
            extra.push_back(id); // SMT sibling for n_threads overflow
        }
    }

    primaries.insert(primaries.end(), extra.begin(), extra.end());
    return primaries;
}

std::vector<int32_t> cpu_get_math_cpus() {
    static const std::vector<int32_t> cpus = cpu_detect_cores_win(false, false);
    return cpus;
}

std::vector<int32_t> cpu_get_efficiency_cpus() {
    static const std::vector<int32_t> cpus = cpu_detect_cores_win(false, true);
    return cpus;
}

static std::vector<int32_t> cpu_affinity_auto_cpus() {
    static const std::vector<int32_t> cpus = cpu_detect_cores_win(true, false);
    return cpus;
}

static std::vector<int32_t> cpu_affinity_auto_cpus_draft() {
    static const std::vector<int32_t> cpus = cpu_detect_cores_win(true, true);
    return cpus;
}

// drop CPUs outside the process affinity / available topology (mirrors Linux;
// auto lists are already filtered by detection, this covers explicit -cm/-cr)
static std::vector<int32_t> cpu_affinity_filter(const std::vector<int32_t> & cpus) {
    if (cpus.empty()) {
        return cpus;
    }

    const std::vector<win_flat_cpu> flat = win_flat_cpus();
    if (flat.empty()) {
        return cpus; // cannot validate, pass through (pin warns on failure)
    }

    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool have_proc_mask =
        GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0;

    const int total = (int) flat.size();
    std::vector<int32_t> result;
    for (const int32_t cpu : cpus) {
        if (cpu < 0 || cpu >= total) {
            fprintf(stderr, "warning: CPU %d is outside the available topology (%d LPs), ignored\n", cpu, total);
        } else if (have_proc_mask && flat[cpu].group == 0 &&
                   !(proc_mask & ((DWORD_PTR) 1 << flat[cpu].bit))) {
            fprintf(stderr, "warning: CPU %d is outside the process affinity, ignored\n", cpu);
        } else {
            result.push_back(cpu);
        }
    }
    return result;
}

#else
std::vector<int32_t> cpu_get_math_cpus()       { return {}; }
std::vector<int32_t> cpu_get_efficiency_cpus() { return {}; }
static std::vector<int32_t> cpu_affinity_auto_cpus()       { return {}; }
static std::vector<int32_t> cpu_affinity_auto_cpus_draft() { return {}; }
static std::vector<int32_t> cpu_affinity_filter(const std::vector<int32_t> & cpus) { return cpus; }
#endif // x86_64 Linux / Windows

/**
 * Returns number of CPUs on system that are useful for math.
 */
int32_t cpu_get_num_math() {
    const std::vector<int32_t> cpus = cpu_get_math_cpus();
    if (!cpus.empty()) {
        return (int32_t) cpus.size();
    }
    return cpu_get_num_physical_cores();
}

static std::vector<int32_t> cpu_affinity_resolve_impl(
        const std::vector<int32_t> & cpus, bool auto_detect, const std::vector<int32_t> & auto_cpus) {
    const std::vector<int32_t> resolved = (!cpus.empty() || !auto_detect) ? cpus : auto_cpus;
    return cpu_affinity_filter(resolved);
}

std::vector<int32_t> cpu_affinity_resolve(const std::vector<int32_t> & cpus, bool auto_detect) {
    return cpu_affinity_resolve_impl(cpus, auto_detect, cpu_affinity_auto_cpus());
}

std::vector<int32_t> cpu_affinity_resolve_draft(const std::vector<int32_t> & cpus, bool auto_detect) {
    return cpu_affinity_resolve_impl(cpus, auto_detect, cpu_affinity_auto_cpus_draft());
}

void common_cpu_affinity_resolve(std::vector<int32_t> & cpus, bool auto_detect, int n_threads_batch) {
    cpus = cpu_affinity_resolve(cpus, auto_detect);
    if (cpus.empty() && auto_detect) {
        fprintf(stderr, "warning: auto CPU affinity found no usable CPUs "
                        "(non-hybrid CPU, GGML_HYBRID=0, or start affinity excludes them), "
                        "pinning disabled\n");
        return;
    }
    if (auto_detect && n_threads_batch > (int) cpus.size()) {
        fprintf(stderr, "warning: auto CPU affinity provides only %zu pinned CPUs but n_threads_batch is %d; "
                        "pinning disabled to avoid oversubscription (use -tb %zu to pin prompt processing)\n",
                cpus.size(), n_threads_batch, cpus.size());
        cpus.clear();
    }
}

void common_cpu_affinity_apply(llama_context * ctx, const std::vector<int32_t> & cpus, const char * who) {
    if (ctx == nullptr || cpus.empty()) {
        return;
    }

    std::string list;
    for (size_t i = 0; i < cpus.size(); ++i) {
        list += (i == 0 ? "" : ",") + std::to_string(cpus[i]);
    }

    llama_set_cpu_affinity(ctx, cpus.data(), (int) cpus.size());
    LOG_INF("%s: pinning CPU worker threads to logical CPUs: %s\n", who, list.c_str());
}

// Parse a CPU bitmask ("0x55", "85") into a list of logical CPU ids.
bool cpu_affinity_parse_mask(const std::string & value, std::vector<int32_t> & cpus) {
    if (value.find('-') != std::string::npos) {
        return false; // strtoull would wrap a negative value to ULLONG_MAX
    }

    errno = 0;
    char * end = nullptr;
    const unsigned long long mask = strtoull(value.c_str(), &end, 0);
    if (errno == ERANGE || end == value.c_str() || *end != '\0') {
        return false; // malformed or does not fit 64 CPUs
    }

    cpus.clear();
    for (int i = 0; i < 64; ++i) {
        if (mask & (1ull << i)) {
            cpus.push_back(i);
        }
    }
    return !cpus.empty();
}

// parse a non-negative decimal CPU id, without throwing
static bool cpu_affinity_parse_id(const std::string & str, int & cpu) {
    if (str.empty()) {
        return false;
    }

    errno = 0;
    char * end = nullptr;
    const long value = strtol(str.c_str(), &end, 10);
    if (errno != 0 || end == str.c_str() || *end != '\0' || value < 0 || value > INT_MAX) {
        return false;
    }

    cpu = (int) value;
    return true;
}

// Parse a CPU list ("0-3,8,10-11") into a list of logical CPU ids.
bool cpu_affinity_parse_range(const std::string & value, std::vector<int32_t> & cpus) {
    // bound to what the backend supports (also avoids absurd ranges)
    const int max_cpu = GGML_MAX_CPU_AFFINITY;

    std::vector<int32_t> result;
    std::stringstream ss(value);
    std::string item;

    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            return false;
        }

        const size_t dash = item.find('-');
        if (dash == std::string::npos) {
            int cpu;
            if (!cpu_affinity_parse_id(item, cpu) || cpu >= max_cpu) {
                return false;
            }
            result.push_back(cpu);
        } else {
            int lo, hi;
            if (!cpu_affinity_parse_id(item.substr(0, dash), lo) ||
                !cpu_affinity_parse_id(item.substr(dash + 1), hi) ||
                hi < lo || hi >= max_cpu) {
                return false;
            }
            for (int cpu = lo; cpu <= hi; ++cpu) {
                result.push_back(cpu);
            }
        }
    }

    if (result.empty()) {
        return false;
    }

    cpus = std::move(result);
    return true;
}

//
// Arg utils
//
common_webui common_webui_from_name(const std::string& format) {
    if (format == "none") {
        return COMMON_WEBUI_NONE;
    }
    else if (format == "auto") {
        return COMMON_WEBUI_AUTO;
    }
    else if (format == "llamacpp") {
        return COMMON_WEBUI_LLAMACPP;
    }
    else {
        return COMMON_WEBUI_AUTO;
    }
}

common_checkpoint_eviction common_checkpoint_eviction_from_name(const std::string & format) {
    if (format == "fifo") {
        return COMMON_CHECKPOINT_EVICTION_FIFO;
    } else if (format == "variance") {
        return COMMON_CHECKPOINT_EVICTION_VARIANCE;
    } else if (format == "lcp" || format == "auto") {
        return COMMON_CHECKPOINT_EVICTION_LCP;
    } else if (format == "streamlined") {
        return COMMON_CHECKPOINT_EVICTION_STREAMLINED;
    }
    throw std::invalid_argument("error: unknown checkpoint eviction: " + format + " (use fifo, variance, lcp, streamlined or auto)");
}

thinking_tokens thinking_tokens_from_string(const std::string& format) {
    thinking_tokens think_token;
    std::string token_string = string_strip(format);
    if (token_string == "none" || token_string == "None") {
        think_token.exclude = false;
        return think_token;
    }
    else if (token_string == "auto" || token_string == "Auto") {
        think_token.exclude = true;
        think_token.begin = "<think>";
        think_token.end = "</think>";
        return think_token;
    }
    // Use user provided think tokens
    auto start_end = string_split(format, ",");
    if (start_end.size() == 2) {
        think_token.exclude = true;
        think_token.begin = start_end[0];
        think_token.end = start_end[1];
    }
    return think_token;
}


static std::string read_file(const std::string& fname) {
    std::ifstream file(fname);
    if (!file) {
        throw std::runtime_error(string_format("error: failed to open file '%s'\n", fname.c_str()));
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    return content;
}

static std::string parse_device_list(const std::string& value) {
    if (value==" " || value.find("-")!= std::string::npos) {
        throw std::invalid_argument("no devices specified");
    }
    return value;
}

static std::string add_rpc_devices(std::string& servers) {
    std::string rpc_devices;
#ifdef GGML_USE_RPC
    std::vector<std::string> rpc_servers = string_split(servers, ",");
    if (rpc_servers.empty()) {
        throw std::invalid_argument("no RPC servers specified");
    }
    for (auto& server : rpc_servers) {
        uint32_t dev_count = ggml_backend_rpc_get_device_count(server.c_str());
        uint32_t device = 0;
        for (uint32_t i = 0; i < dev_count; ++i) {
            const auto buft = ggml_backend_rpc_buffer_type(server.c_str(), device);
            if (buft != nullptr) {
                rpc_devices = rpc_devices + server + "|" + std::to_string(device) + ",";
                ++device;
            }
        }
    }
    if (!rpc_devices.empty()) {
        rpc_devices = rpc_devices.substr(0, rpc_devices.size() - 1); // remove trailing comma
    }
#endif
    return rpc_devices;
}

std::pair<long, std::vector<char>> common_remote_get_content(const std::string& url, const common_remote_params&) {
    if (!url.empty()) {
        throw std::runtime_error("error: built without CURL, cannot download file from the internet");
    }
    return {};
}

//
// CLI argument parsing
//

std::pair<int, char**> parse_command_line(const std::string& commandLine) {
    std::vector<std::string> tokens;
    std::string current;
    bool inQuotes = false;

    for (size_t i = 0; i < commandLine.length(); i++) {
        char c = commandLine[i];

        if (c == '\"') {
            inQuotes = !inQuotes;
        }
        else if (c == ' ' && !inQuotes) {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
        }
        else {
            current += c;
        }
    }

    if (!current.empty()) {
        tokens.push_back(current);
    }

    int argc = static_cast<int>(tokens.size());
    char** argv = new char* [static_cast<size_t>(argc) + 1];

    for (int i = 0; i < argc; i++) {
        argv[i] = new char[tokens[i].length() + 1];
        std::strcpy(argv[i], tokens[i].c_str());
    }
    argv[argc] = nullptr;
    return { argc, argv };
}

void free_command_line(int argc, char** argv) {
    if (argv == nullptr) return;

    for (int i = 0; i < argc; i++) {
        delete[] argv[i];
    }
    delete[] argv;
}


void gpt_params_handle_model_default(gpt_params & params) {
    if (!params.hf_repo.empty()) {
        // short-hand to avoid specifying --hf-file -> default it to --model
        if (params.hf_file.empty()) {
            if (params.model.empty()) {
                throw std::invalid_argument("error: --hf-repo requires either --hf-file or --model\n");
            }
            params.hf_file = params.model;
        } else if (params.model.empty()) {
            params.model = fs_get_cache_file(string_split(params.hf_file, "/").back());
        }
    } else if (!params.model_url.empty()) {
        if (params.model.empty()) {
            auto f = string_split(params.model_url, "#").front();
            f = string_split(f, "?").front();
            params.model = fs_get_cache_file(string_split(f, "/").back());
        }
    } else if (params.model.empty()) {
        params.model = DEFAULT_MODEL_PATH;
    }
}

static bool is_truthy(const std::string & value) {
    return value == "on" || value == "enabled" || value == "true" || value == "1";
}

static bool is_falsey(const std::string & value) {
    return value == "off" || value == "disabled" || value == "false" || value == "0";
}

static bool is_autoy(const std::string & value) {
    return value == "auto" || value == "-1";
}

static void common_speculative_finalize_stages(gpt_params & params) {
    auto & spec = params.speculative;

    if (!params.lookup_cache_static.empty()) {
        spec.lookup_cache_static = params.lookup_cache_static;
    }
    if (!params.lookup_cache_dynamic.empty()) {
        spec.lookup_cache_dynamic = params.lookup_cache_dynamic;
    }

    if (!spec.stages.empty()) {
        const auto resolved = spec.get_resolved_stages();
        if (resolved.size() != spec.stages.size()) {
            spec.stages = resolved;
        }

        spec.type = resolved.empty() ? COMMON_SPECULATIVE_TYPE_NONE : resolved.front().type;
        params.has_mtp = spec.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
        return;
    }

    if (spec.type != COMMON_SPECULATIVE_TYPE_NONE) {
        spec.stages.push_back({ .type = spec.type });
    } else if (params.has_mtp) {
        spec.stages.push_back({ .type = COMMON_SPECULATIVE_TYPE_MTP });
    }

    spec.type = spec.stages.empty() ? COMMON_SPECULATIVE_TYPE_NONE : spec.stages.front().type;
    params.has_mtp = spec.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
}

void gpt_params_terminate_lists(gpt_params & params) {
    if (!params.kv_overrides.empty()) {
        params.kv_overrides.emplace_back();
        params.kv_overrides.back().key[0] = 0;
    }
    if (!params.tensor_buft_overrides.empty()) {
        params.tensor_buft_overrides.push_back({nullptr, nullptr});
    }
    if (!params.fit_margin_array.empty()) {
        params.fit_margin_array.push_back(-1);
        params.fit_margin_array.push_back(0);
    }
}

bool gpt_params_parse_ex(int argc, char ** argv, gpt_params & params) {
    bool invalid_param = false;
    std::string arg;
    const std::string arg_prefix = "--";
    common_params_sampling & sparams = params.sparams;

    // expand --key=value into --key value so value-taking handlers (CHECK_ARG) just work
    std::vector<std::string> args_store;
    std::vector<char *> args_ptrs;
    args_store.reserve(argc + 4);
    args_ptrs.reserve(argc + 4);
    args_store.emplace_back(argv[0]);
    for (int k = 1; k < argc; k++) {
        std::string a = argv[k];
        if (a.compare(0, arg_prefix.size(), arg_prefix) == 0) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                args_store.push_back(a.substr(0, eq));
                args_store.push_back(a.substr(eq + 1));
                continue;
            }
        }
        args_store.push_back(a);
    }
    for (auto & s : args_store) {
        args_ptrs.push_back(s.data());
    }
    argc = (int) args_ptrs.size();
    argv = args_ptrs.data();

    // honor -iu/--ignore-unknown regardless of position: an unknown flag must
    // not throw just because -iu comes after it on the command line
    for (int k = 1; k < argc; k++) {
        const std::string a = argv[k];
        if (a == "-iu" || a == "--ignore-unknown" || a == "--ignore_unknown") {
            params.ignore_unknown = true;
            break;
        }
    }

    for (int i = 1; i < argc; i++) {
        arg = argv[i];

        // a commented line (batch files etc.): REM, rem or # as the first non-space/tab
        // character of the first argument marks the whole command line as a comment, so it
        // must neither be executed nor rejected as unknown - skip the remaining arguments
        if (i == 1) {
            const size_t ns = arg.find_first_not_of(" \t");
            // REM/rem must be a whole word: a prompt or path like "Remember..." is not a comment
            const bool is_rem = ns != std::string::npos &&
                (arg.compare(ns, 3, "REM") == 0 || arg.compare(ns, 3, "rem") == 0) &&
                (ns + 3 == arg.size() || arg[ns + 3] == ' ' || arg[ns + 3] == '\t');
            if (ns != std::string::npos && (arg[ns] == '#' || is_rem)) {
                fprintf(stderr, "warning: skipping commented line: %s", argv[i]);
                for (int j = i + 1; j < argc; j++) {
                    fprintf(stderr, " %s", argv[j]);
                }
                fprintf(stderr, "\n");
                break;
            }
        }

        if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
            std::replace(arg.begin(), arg.end(), '_', '-');
        }
        if (!gpt_params_find_arg(argc, argv, arg, params, i, invalid_param)) {
            if (params.ignore_unknown) {
                // never consume the following token: it may be a positional or
                // another flag, not this flag's value
                fprintf(stderr, "warning: ignoring unknown argument: %s\n", argv[i]);
                continue;
            }
            throw std::invalid_argument("error: unknown argument: " + arg);
        }
        if (invalid_param) {
            throw std::invalid_argument("error: invalid parameter for argument: " + arg);
        }
    }

    if (params.moe_cache_size > 0 && params.moe_cache_layers > 0) {
        throw std::invalid_argument("error: --moe-cache-mib and --moe-cache-layers are mutually exclusive");
    }
    const bool moe_cache_requested = params.moe_cache_size > 0 || params.moe_cache_layers > 0;
    // llama.cpp disables --fit when -ncmoe or tensor overrides are present, so
    // only reject the combinations where --fit would actually remain active.
    const bool fit_active = params.fit && params.ncmoe == 0 && params.tensor_buft_overrides.empty();
    if (fit_active && moe_cache_requested) {
        throw std::invalid_argument("error: --fit cannot be combined with --moe-cache-mib or --moe-cache-layers because fit does not reserve context-time cache memory");
    }
    if (params.moe_cache_async && !moe_cache_requested) {
        throw std::invalid_argument("error: --moe-cache-async requires a nonzero --moe-cache-mib budget or --moe-cache-layers");
    }
    if (!moe_cache_requested) {
        if (params.moe_cache_policy != LLAMA_MOE_CACHE_POLICY_LRU) {
            LLAMA_LOG_WARN("gpt_params: --moe-cache-policy has no effect without --moe-cache-mib or --moe-cache-layers\n");
        }
        if (params.moe_cache_cpu_share > 0.0) {
            LLAMA_LOG_WARN("gpt_params: --moe-cache-cpu-share has no effect without --moe-cache-mib or --moe-cache-layers\n");
        }
    }
    if (params.moe_cache_async && params.moe_cache_cpu_share > 0.0) {
        LLAMA_LOG_WARN("gpt_params: --moe-cache-cpu-share is ignored with --moe-cache-async (the async hybrid executor always runs misses on the CPU)\n");
    }
    if (params.moe_cache_async && params.moe_cache_policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU) {
        LLAMA_LOG_WARN("gpt_params: --moe-cache-policy classlru is ignored with --moe-cache-async (the async hybrid executor always uses LRU)\n");
    }
    if (params.prompt_cache_all && (params.interactive || params.interactive_first)) {
        throw std::invalid_argument("error: --prompt-cache-all not supported in interactive mode yet\n");
    }

    gpt_params_handle_model_default(params);

    if (params.hf_token.empty()) {
        get_env("HF_TOKEN", params.hf_token);
    }

    if (params.escape) {
        if (!params.prompt_is_binary) {
            string_process_escapes(params.prompt);
        }
        string_process_escapes(params.input_prefix);
        string_process_escapes(params.input_suffix);
        string_process_escapes(sparams.cfg_negative_prompt);
        for (auto & antiprompt : params.antiprompt) {
            string_process_escapes(antiprompt);
        }
    }

    for (auto & rep : params.speculative.replacements) {
        string_process_escapes(rep.first);
        string_process_escapes(rep.second);
    }

    gpt_params_terminate_lists(params);

    if (!params.chat_template.empty() && !common_chat_verify_template(params.chat_template, params.use_jinja)) {
        throw std::runtime_error(string_format(
            "error: the supplied chat template is not supported: %s%s\n",
            params.chat_template.c_str(),
            params.use_jinja ? "" : "\nnote: llama.cpp was started without --jinja, we only support commonly used templates"
        ));
    }

    common_speculative_finalize_stages(params);

    std::string spec_error;
    if (!common_speculative_validate_chain(params.speculative, &spec_error)) {
        throw std::invalid_argument("error: invalid speculative stage configuration: " + spec_error);
    }

    return true;
}

void gpt_params_parse_from_env(gpt_params & params) {
    // we only care about server-related params for now
    get_env("LLAMA_ARG_MODEL",            params.model);
    get_env("LLAMA_ARG_MODEL_URL",        params.model_url);
    get_env("LLAMA_ARG_MODEL_ALIAS",      params.model_alias);
    get_env("LLAMA_ARG_HF_REPO",          params.hf_repo);
    get_env("LLAMA_ARG_HF_FILE",          params.hf_file);
    get_env("LLAMA_ARG_THREADS",          params.n_threads);
    get_env("LLAMA_ARG_CTX_SIZE",         params.n_ctx);
    get_env("LLAMA_ARG_N_PARALLEL",       params.n_parallel);
    get_env("LLAMA_ARG_BATCH",            params.n_batch);
    get_env("LLAMA_ARG_UBATCH",           params.n_ubatch);
    get_env("LLAMA_ARG_N_GPU_LAYERS",     params.n_gpu_layers);
    get_env("LLAMA_ARG_THREADS_HTTP",     params.n_threads_http);
    get_env("LLAMA_ARG_CHAT_TEMPLATE",    params.chat_template);
    get_env("LLAMA_ARG_N_PREDICT",        params.n_predict);
    get_env("LLAMA_ARG_ENDPOINT_METRICS", params.endpoint_metrics);
    get_env("LLAMA_ARG_ENDPOINT_MEMORY",  params.endpoint_memory);
    get_env("LLAMA_ARG_ENDPOINT_SLOTS",   params.endpoint_slots);
    get_env("LLAMA_ARG_EMBEDDINGS",       params.embedding);
    get_env("LLAMA_ARG_FLASH_ATTN",       params.flash_attn);
    get_env("LLAMA_ARG_DEFRAG_THOLD",     params.defrag_thold);
    get_env("LLAMA_ARG_CONT_BATCHING",    params.cont_batching);
    get_env("LLAMA_ARG_HOST",             params.hostname);
    get_env("LLAMA_ARG_PORT",             params.port);
    get_env("LLAMA_ARG_CACHE_TYPE_K", params.cache_type_k);
    get_env("LLAMA_ARG_CACHE_TYPE_V", params.cache_type_v);
    get_env("LLAMA_ARG_MLOCK",            params.use_mlock);
    get_env("LLAMA_ARG_K_CACHE_HADAMARD", params.k_cache_hadamard);
    get_env("LLAMA_ARG_V_CACHE_HADAMARD", params.v_cache_hadamard);
    if (std::getenv("LLAMA_ARG_CPU_POWER") != nullptr) {
        params.cpu_power_set = true;
    }
    get_env("LLAMA_ARG_CPU_POWER",        params.cpu_power_cap);
    get_env("LLAMA_ARG_POWER_SLEEP",      params.power_sleep);

    get_env("LLAMA_ARG_TOKEN_GENERATION_SPEED_LIMIT", params.token_generation_speed_limit);

    // OMP controls for bench automation (CLI flags win over these env defaults)
    get_env("LLAMA_ARG_OMP_WAIT_POLICY",  params.omp_wait_policy);
    get_env("LLAMA_ARG_OMP_PROC_BIND",    params.omp_proc_bind);
    get_env("LLAMA_ARG_OMP_PLACES",       params.omp_places);
    get_env("LLAMA_ARG_OMP_DYNAMIC",      params.omp_dynamic);
    get_env("LLAMA_ARG_OMP_SCHEDULE",     params.omp_schedule);
    get_env("LLAMA_ARG_OMP_THREAD_LIMIT", params.omp_thread_limit);
    get_env("LLAMA_ARG_OMP_MAX_ACTIVE_LEVELS", params.omp_max_active_levels);
    get_env("LLAMA_ARG_OMP_STACKSIZE",    params.omp_stacksize);
    get_env("LLAMA_ARG_OMP_BLOCKTIME",    params.omp_blocktime);
    get_env("LLAMA_ARG_OMP_AFFINITY",     params.omp_affinity);
    {
        // ';'-separated VAR=VAL list (';' chosen because KMP_AFFINITY values contain commas)
        std::string omp_env_list;
        get_env("LLAMA_ARG_OMP_ENV", omp_env_list);
        if (!omp_env_list.empty()) {
            std::istringstream ss(omp_env_list);
            std::string tok;
            while (std::getline(ss, tok, ';')) {
                if (!tok.empty()) {
                    params.omp_env.push_back(tok);
                }
            }
        }
    }
    // GGML CPU-backend controls for bench automation (CLI flags win over these env defaults)
    get_env("LLAMA_ARG_GGML_MOE_PREFETCH_AHEAD", params.ggml_moe_prefetch_ahead);
    get_env("LLAMA_ARG_GGML_HYBRID",             params.ggml_hybrid);
    get_env("LLAMA_ARG_GGML_SCHED_DEBUG",        params.ggml_sched_debug);
    get_env("LLAMA_ARG_GGML_MOE_PREFETCH_DEBUG", params.ggml_moe_prefetch_debug);
    {
        // ';'-separated VAR=VAL list
        std::string ggml_env_list;
        get_env("LLAMA_ARG_GGML_ENV", ggml_env_list);
        if (!ggml_env_list.empty()) {
            std::istringstream ss(ggml_env_list);
            std::string tok;
            while (std::getline(ss, tok, ';')) {
                if (!tok.empty()) {
                    params.ggml_env.push_back(tok);
                }
            }
        }
    }
    // GGML CUDA-backend controls for bench automation (CLI flags win over these env defaults)
    // Presence flags: >0 set VAR=1, <0 force-remove VAR, 0 untouched.
    get_env("LLAMA_ARG_CUDA_DEVICE_ORDER",            params.cuda_device_order);
    get_env("LLAMA_ARG_CUDA_VISIBLE_DEVICES",         params.cuda_visible_devices);
    get_env("LLAMA_ARG_CUDA_PINNED_CAP_GIB",          params.cuda_pinned_cap_gib);
    get_env("LLAMA_ARG_CUDA_HOST_CHUNK_GIB",          params.cuda_host_chunk_gib);
    get_env("LLAMA_ARG_CUDA_ENABLE_UNIFIED_MEMORY",   params.cuda_enable_unified_memory);
    get_env("LLAMA_ARG_CUDA_NO_PINNED",               params.cuda_no_pinned);
    get_env("LLAMA_ARG_CUDA_NO_PINNED_WEIGHTS",       params.cuda_no_pinned_weights);
    get_env("LLAMA_ARG_CUDA_HOST_MALLOC_THP",         params.cuda_host_malloc_thp);
    get_env("LLAMA_ARG_CUDA_DISABLE_GRAPHS",          params.cuda_disable_graphs);
    get_env("LLAMA_ARG_CUDA_REGISTER_HOST",           params.cuda_register_host);
}

bool gpt_params_parse(int argc, char ** argv, gpt_params & params, bool draft_affinity) {
    gpt_params_parse_from_env(params);
    const auto params_org = params; // the example can modify the default params

    try {
        if (!gpt_params_parse_ex(argc, argv, params) || params.usage) {
            params = params_org;
            params.usage = true;
            return false;
        }
    } catch (const std::invalid_argument & ex) {
        fprintf(stderr, "%s\n", ex.what());
        params = params_org;
        params.error_message = ex.what();
        return false;
    }

    // Resolve once here so every example sees -ca/-cr/-cm through cparams;
    // --draft-params stays unresolved (auto = E-cores, see speculative.cpp).
    if (!draft_affinity) {
        const int n_threads_batch = params.n_threads_batch > 0 ? params.n_threads_batch : params.n_threads;
        common_cpu_affinity_resolve(params.cpu_affinity, params.cpu_affinity_auto, n_threads_batch);
    }

    return true;
}

namespace {
bool parse_buft_overrides(const std::string& value, std::vector<llama_model_tensor_buft_override>& overrides) {
    /* static */ std::map<std::string, ggml_backend_buffer_type_t> buft_list;
    if (buft_list.empty()) {
        // enumerate all the devices and add their buffer types to the list
        for (size_t i = 0; i < ggml_backend_reg_get_count(); ++i) {
            //auto * dev = ggml_backend_reg_get_name(i);
            auto * buft = ggml_backend_reg_get_default_buffer_type(i);
            if (buft) {
                buft_list[ggml_backend_buft_name(buft)] = buft;
            }
        }
#if defined(GGML_USE_CUDA)
        buft_list[ggml_backend_buft_name(ggml_backend_cuda_host_buffer_type())]    = ggml_backend_cuda_host_buffer_type();
        buft_list[ggml_backend_buft_name(ggml_backend_cuda_split_buffer_type(nullptr))] = ggml_backend_cuda_split_buffer_type(nullptr);
#endif
    }
    for (const auto & override : string_split<std::string>(value, ',')) {
        std::string::size_type pos = override.find('=');
        if (pos == std::string::npos) {
            fprintf(stderr, "Invalid buft override argument %s\n", value.c_str());
            return false;
        }
        std::string tensor_name = override.substr(0, pos);
        std::string buffer_type = override.substr(pos + 1);
        if (buft_list.find(buffer_type) == buft_list.end()) {
            fprintf(stderr, "Available buffer types:\n");
            for (const auto & it : buft_list) {
                fprintf(stderr, "  %s\n", ggml_backend_buft_name(it.second));
            }
            return false;
        }
        overrides.push_back({strdup(tensor_name.c_str()), buft_list.at(buffer_type)});
    }
    return true;
}
template<class T1, class T2>
std::vector<std::pair<T1,T2>> string_split_pairs(const std::string & str, char delim) {
    std::vector<std::pair<T1,T2>> values;
    std::istringstream str_stream(str);
    std::string token;
    T1 first_value;
    int i = 0;
    while (std::getline(str_stream, token, delim)) {
        std::istringstream token_stream(token);
        if (i%2 == 0) {
            token_stream >> first_value;
        } else {
            T2 value;
            token_stream >> value;
            values.emplace_back(first_value, value);
        }
        i++;
    }
    return values;
}

static std::string common_normalize_spec_stage_key(std::string key) {
    while (!key.empty() && key.front() == '-') {
        key.erase(key.begin());
    }

    std::replace(key.begin(), key.end(), '-', '_');

    return key;
}

static std::invalid_argument common_speculative_legacy_option_error(
        const std::string & arg,
        const std::string & replacement) {
    return std::invalid_argument(
        "legacy speculative option '" + arg + "' is disabled; use " + replacement);
}

static void common_speculative_remove_explicit_stage(common_params_speculative & params, common_speculative_type type) {
    params.stages.erase(std::remove_if(params.stages.begin(), params.stages.end(), [type](const common_speculative_stage_params & stage) {
        return stage.type == type;
    }), params.stages.end());

    if (params.stages.empty() && params.type == type) {
        params.type = COMMON_SPECULATIVE_TYPE_NONE;
    }
}

static void common_speculative_stage_apply_kv(
        common_speculative_stage_params & stage,
        const std::string & key_raw,
        const std::string & value_raw) {
    const std::string key = common_normalize_spec_stage_key(key_raw);

    if (key == "n_max") {
        stage.n_max = std::stoi(value_raw);
        if (stage.n_max < 0) {
            throw std::invalid_argument("speculative stage n_max must be >= 0");
        }
        return;
    }
    if (key == "n_min") {
        stage.n_min = std::stoi(value_raw);
        if (stage.n_min < 0) {
            throw std::invalid_argument("speculative stage n_min must be >= 0");
        }
        return;
    }
    if (key == "p_min") {
        stage.p_min_auto = value_raw == "auto";
        if (stage.p_min_auto && stage.type != COMMON_SPECULATIVE_TYPE_DFLASH) {
            throw std::invalid_argument("speculative stage p_min=auto is supported for DFlash2 only (stage type dflash)");
        }
        stage.p_min = stage.p_min_auto ? 0.0f : std::stof(value_raw);
        if (stage.p_min < 0.0f) {
            throw std::invalid_argument("speculative stage p_min must be >= 0");
        }
        return;
    }
    if (key == "heads" || key == "mtp_heads") {
        stage.mtp_heads = std::stoi(value_raw);
        if (stage.mtp_heads < 0) {
            throw std::invalid_argument("speculative stage mtp_heads must be >= 0");
        }
        return;
    }
    if (key == "ngram_size_n") {
        stage.ngram_size_n = std::stoi(value_raw);
        if (stage.ngram_size_n < 1 || stage.ngram_size_n > 1024) {
            throw std::invalid_argument("speculative stage ngram_size_n must be between 1 and 1024 inclusive");
        }
        return;
    }
    if (key == "ngram_size_m") {
        stage.ngram_size_m = std::stoi(value_raw);
        if (stage.ngram_size_m < 1 || stage.ngram_size_m > 1024) {
            throw std::invalid_argument("speculative stage ngram_size_m must be between 1 and 1024 inclusive");
        }
        return;
    }
    if (key == "ngram_min_hits") {
        stage.ngram_min_hits = std::stoi(value_raw);
        if (stage.ngram_min_hits < 1) {
            throw std::invalid_argument("speculative stage ngram_min_hits must be at least 1");
        }
        return;
    }
    if (key == "suffix_min_match_len") {
        stage.suffix_min_match_len = std::stoi(value_raw);
        if (stage.suffix_min_match_len < 1) {
            throw std::invalid_argument("speculative stage suffix_min_match_len must be at least 1");
        }
        return;
    }
    if (key == "suffix_max_depth") {
        stage.suffix_max_depth = std::stoi(value_raw);
        if (stage.suffix_max_depth < 1) {
            throw std::invalid_argument("speculative stage suffix_max_depth must be at least 1");
        }
        return;
    }
    if (key == "suffix_corpus") {
        stage.suffix_corpus = value_raw;
        if (stage.suffix_corpus.empty()) {
            throw std::invalid_argument("speculative stage suffix_corpus must not be empty");
        }
        return;
    }

    throw std::invalid_argument("unknown speculative stage parameter: " + key_raw);
}

static std::vector<std::string> common_speculative_stage_split_kvs(const std::string & values) {
    std::vector<std::string> result;
    std::string current;
    char quote = '\0';
    bool escaped = false;

    for (char ch : values) {
        if (escaped) {
            current += ch;
            escaped = false;
            continue;
        }

        if (ch == '\\') {
            current += ch;
            escaped = true;
            continue;
        }

        if (quote != '\0') {
            if (ch == quote) {
                quote = '\0';
            }
            current += ch;
            continue;
        }

        if ((ch == '\'' || ch == '"') && !current.empty() && current.back() == '=') {
            quote = ch;
            current += ch;
            continue;
        }

        if (ch == ',') {
            result.push_back(current);
            current.clear();
            continue;
        }

        current += ch;
    }

    if (quote != '\0') {
        throw std::invalid_argument("invalid speculative stage option list: unterminated quote");
    }

    result.push_back(current);
    return result;
}

static std::string common_speculative_stage_unescape_value(const std::string & value_raw) {
    std::string value = value_raw;
    if (value.size() >= 2) {
        const char first = value.front();
        const char last = value.back();
        if ((first == '\'' && last == '\'') || (first == '"' && last == '"')) {
            value = value.substr(1, value.size() - 2);
        }
    }

    std::string result;
    result.reserve(value.size());

    for (size_t i = 0; i < value.size(); ++i) {
        const char ch = value[i];
        if (ch != '\\' || i + 1 >= value.size()) {
            result += ch;
            continue;
        }

        const char next = value[i + 1];
        if (next == '\\' || next == ',' || next == '\'' || next == '"') {
            result += next;
            ++i;
            continue;
        }

        result += ch;
    }

    return result;
}

static common_speculative_stage_params common_speculative_stage_from_arg(const std::string & value) {
    const auto spec_pos = value.find(':');
    const std::string type_name = value.substr(0, spec_pos);

    common_speculative_stage_params stage;
    stage.type = common_speculative_type_from_name(type_name);
    if (stage.type == COMMON_SPECULATIVE_TYPE_COUNT) {
        throw std::invalid_argument("unknown speculative stage type: " + type_name);
    }

    if (spec_pos == std::string::npos) {
        return stage;
    }

    for (const std::string & kv : common_speculative_stage_split_kvs(value.substr(spec_pos + 1))) {
        const auto eq_pos = kv.find('=');
        if (eq_pos == std::string::npos) {
            throw std::invalid_argument("invalid speculative stage option: " + kv);
        }

        common_speculative_stage_apply_kv(stage, kv.substr(0, eq_pos), common_speculative_stage_unescape_value(kv.substr(eq_pos + 1)));
    }

    return stage;
}
}

#define CHECK_ARG if (++i >= argc) { invalid_param = true; return true; }

// Defaults for the bare --poller-warmup-fma / --poller-ping-fma-amplitude / --poller-activity-fma / --poller-warmup-mma /
// --poller-activity-mma flags (no value). Mirrored in ggml-cuda.cu (GGML_CUDA_POLLER_WARMUP_FMA_DEFAULT /
// GGML_CUDA_POLLER_PING_FMA_AMPLITUDE_DEFAULT / GGML_CUDA_POLLER_ACTIVITY_FMA_DEFAULT /
// GGML_CUDA_POLLER_WARMUP_MMA_DEFAULT / GGML_CUDA_POLLER_ACTIVITY_MMA_DEFAULT).
static constexpr int GGML_POLLER_WARMUP_FMA_DEFAULT      = 32768;
static constexpr int GGML_POLLER_PING_FMA_AMPLITUDE_DEFAULT = 8192;
static constexpr int GGML_POLLER_ACTIVITY_FMA_DEFAULT = 8192;
static constexpr int GGML_POLLER_WARMUP_MMA_DEFAULT    = 8192;
static constexpr int GGML_POLLER_ACTIVITY_MMA_DEFAULT   = 8192;
static constexpr int GGML_POLLER_WARMUP_MEM_BURSTS_DEFAULT  = 1;
static constexpr int GGML_POLLER_ACTIVITY_MEM_BURSTS_DEFAULT = 1;
static constexpr int GGML_POLLER_WARMUP_INTERVAL_DEFAULT   = 1;
static constexpr int GGML_POLLER_WARMUP_START_DEFAULT      = 2;
static constexpr float GGML_POLLER_FMA_OCCUPANCY_DEFAULT    = 50.0f;
static constexpr float GGML_POLLER_MMA_OCCUPANCY_DEFAULT    = 50.0f;
static constexpr float GGML_POLLER_MEM_OCCUPANCY_DEFAULT    = 25.0f;
static constexpr int GGML_POLLER_PING_MEM_AMPLITUDE_DEFAULT = 1;
static constexpr int GGML_POLLER_PING_MMA_AMPLITUDE_DEFAULT = 8192;

bool gpt_params_find_arg(int argc, char ** argv, const std::string & arg, gpt_params & params, int & i, bool & invalid_param) {
    const char split_delim = ',';

    common_params_sampling & sparams = params.sparams;

    if (arg == "-s" || arg == "--seed") {
        CHECK_ARG
        // TODO: this is temporary, in the future the sampling state will be moved fully to llama_sampling_context.
        params.seed = std::stoul(argv[i]);
        sparams.seed = std::stoul(argv[i]);
        return true;
    }
    if (arg == "-t" || arg == "--threads") {
        CHECK_ARG
        params.n_threads = std::stoi(argv[i]);
        if (params.n_threads <= 0) {
            params.n_threads = std::thread::hardware_concurrency();
        }
        return true;
    }
    if (arg == "-tb" || arg == "--threads-batch") {
        CHECK_ARG
        params.n_threads_batch = std::stoi(argv[i]);
        if (params.n_threads_batch <= 0) {
            params.n_threads_batch = std::thread::hardware_concurrency();
        }
        return true;
    }
    if (arg == "-tm" || arg == "--threads-mtmd") {
        CHECK_ARG
        params.n_threads_mtmd = std::stoi(argv[i]);
        if (params.n_threads_mtmd <= 0) {
            params.n_threads_mtmd = std::thread::hardware_concurrency();
        }
        return true;
    }
    if (arg == "-td" || arg == "--threads-draft") {
        CHECK_ARG
        params.speculative.n_threads = std::stoi(argv[i]);
        if (params.speculative.n_threads <= 0) {
            params.speculative.n_threads = std::thread::hardware_concurrency();
        }
        return true;
    }
    if (arg == "-tbd" || arg == "--threads-batch-draft") {
        CHECK_ARG
        params.speculative.n_threads_batch = std::stoi(argv[i]);
        if (params.speculative.n_threads_batch <= 0) {
            params.speculative.n_threads_batch = std::thread::hardware_concurrency();
        }
        return true;
    }
    if (arg == "-gbtt" || arg == "--ggml-batch-thread-threshold") {
        CHECK_ARG
        params.ggml_batch_thread_thresh = argv[i];
        return true;
    }
    // OMP runtime controls (applied via common_apply_omp_env() before first compute).
    // NOTE: ggml pins threads via num_threads(n_threads), so -t wins over OMP_NUM_THREADS.
    if (arg == "--omp-wait-policy") {
        CHECK_ARG
        params.omp_wait_policy = argv[i];
        return true;
    }
    if (arg == "--omp-proc-bind") {
        CHECK_ARG
        params.omp_proc_bind = argv[i];
        return true;
    }
    if (arg == "--omp-places") {
        CHECK_ARG
        params.omp_places = argv[i];
        return true;
    }
    if (arg == "--omp-dynamic") {
        CHECK_ARG
        params.omp_dynamic = argv[i];
        return true;
    }
    if (arg == "--omp-schedule") {
        CHECK_ARG
        params.omp_schedule = argv[i];
        return true;
    }
    if (arg == "--omp-thread-limit") {
        CHECK_ARG
        params.omp_thread_limit = argv[i];
        return true;
    }
    if (arg == "--omp-max-active-levels") {
        CHECK_ARG
        params.omp_max_active_levels = argv[i];
        return true;
    }
    if (arg == "--omp-stacksize") {
        CHECK_ARG
        params.omp_stacksize = argv[i];
        return true;
    }
    if (arg == "--omp-blocktime") {
        CHECK_ARG
        params.omp_blocktime = argv[i];
        return true;
    }
    if (arg == "--omp-affinity") {
        CHECK_ARG
        params.omp_affinity = argv[i];
        return true;
    }
    if (arg == "--omp" || arg == "--omp-env") {
        CHECK_ARG
        params.omp_env.emplace_back(argv[i]);
        return true;
    }
    if (arg == "--omp-display-env") {
        params.omp_display_env = true;
        return true;
    }
    if (arg == "--no-omp-display-env") {
        params.omp_display_env = false;
        return true;
    }
    // GGML CPU-backend env controls (applied via common_apply_ggml_cpu_env()
    // before backend init; --no- removes the var from the process env).
    if (arg == "--ggml-sched-debug") {
        params.ggml_sched_debug = 1;
        return true;
    }
    if (arg == "--no-ggml-sched-debug") {
        params.ggml_sched_debug = -1;
        return true;
    }
    if (arg == "--ggml-moe-prefetch-ahead") {
        CHECK_ARG
        params.ggml_moe_prefetch_ahead = argv[i];
        return true;
    }
    if (arg == "--ggml-moe-prefetch-debug") {
        params.ggml_moe_prefetch_debug = 1;
        return true;
    }
    if (arg == "--no-ggml-moe-prefetch-debug") {
        params.ggml_moe_prefetch_debug = -1;
        return true;
    }
    if (arg == "--ggml-hybrid") {
        CHECK_ARG
        params.ggml_hybrid = argv[i];
        return true;
    }
    if (arg == "--ggml-env" || arg == "--ggml") {
        CHECK_ARG
        params.ggml_env.emplace_back(argv[i]);
        return true;
    }
    // GGML CUDA-backend env controls (typed CUDA flags win over --ggml-env
    // entries for the same var; --no- always removes the var from the env).
    if (arg == "--cuda-device-order") {
        CHECK_ARG
        params.cuda_device_order = argv[i];
        return true;
    }
    if (arg == "--cuda-visible-devices") {
        CHECK_ARG
        params.cuda_visible_devices = argv[i];
        return true;
    }
    if (arg == "--cuda-pinned-cap-gib") {
        CHECK_ARG
        params.cuda_pinned_cap_gib = argv[i];
        return true;
    }
    if (arg == "--cuda-host-chunk-gib") {
        CHECK_ARG
        params.cuda_host_chunk_gib = argv[i];
        return true;
    }
    if (arg == "--cuda-enable-unified-memory") {
        params.cuda_enable_unified_memory = 1;
        return true;
    }
    if (arg == "--no-cuda-enable-unified-memory") {
        params.cuda_enable_unified_memory = -1;
        return true;
    }
    if (arg == "--cuda-no-pinned") {
        params.cuda_no_pinned = 1;
        return true;
    }
    if (arg == "--no-cuda-no-pinned") {
        params.cuda_no_pinned = -1;
        return true;
    }
    if (arg == "--cuda-no-pinned-weights") {
        params.cuda_no_pinned_weights = 1;
        return true;
    }
    if (arg == "--no-cuda-no-pinned-weights") {
        params.cuda_no_pinned_weights = -1;
        return true;
    }
    if (arg == "--cuda-host-malloc-thp") {
        params.cuda_host_malloc_thp = 1;
        return true;
    }
    if (arg == "--no-cuda-host-malloc-thp") {
        params.cuda_host_malloc_thp = -1;
        return true;
    }
    if (arg == "--cuda-disable-graphs") {
        params.cuda_disable_graphs = 1;
        return true;
    }
    if (arg == "--no-cuda-disable-graphs") {
        params.cuda_disable_graphs = -1;
        return true;
    }
    if (arg == "--cuda-register-host") {
        params.cuda_register_host = 1;
        return true;
    }
    if (arg == "--no-cuda-register-host") {
        params.cuda_register_host = -1;
        return true;
    }
    if (arg == "-p" || arg == "--prompt") {
        CHECK_ARG
        params.prompt = argv[i];
        params.prompt_is_binary = false;
        return true;
    }
    if (arg == "-e" || arg == "--escape") {
        params.escape = true;
        return true;
    }
    if (arg == "-ne" || arg == "--no-escape") {
        params.escape = false;
        return true;
    }
    if (arg == "-pc" || arg == "--prompt-cache") {
        CHECK_ARG
        params.path_prompt_cache = argv[i];
        return true;
    }
    if (arg == "-pc-all" || arg == "--prompt-cache-all") {
        params.prompt_cache_all = true;
        return true;
    }
    if (arg == "-pc-ro" || arg == "--prompt-cache-ro") {
        params.prompt_cache_ro = true;
        return true;
    }
    if (arg == "-bf" || arg == "--binary-file") {
        CHECK_ARG
        std::ifstream file(argv[i], std::ios::binary);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        // store the external file name in params
        params.prompt_file = argv[i];
        std::ostringstream ss;
        ss << file.rdbuf();
        params.prompt = ss.str();
        fprintf(stderr, "Read %zu bytes from binary file %s\n", params.prompt.size(), argv[i]);
        params.prompt_is_binary = true;
        return true;
    }
    if (arg == "-f" || arg == "--file") {
        CHECK_ARG
        std::ifstream file(argv[i]);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        // store the external file name in params
        params.prompt_file = argv[i];
        std::copy(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>(), back_inserter(params.prompt));
        if (!params.prompt.empty() && params.prompt.back() == '\n') {
            params.prompt.pop_back();
        }
        params.prompt_is_binary = false;
        return true;
    }
    if (arg == "--in-file") {
        CHECK_ARG
        std::ifstream file(argv[i]);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        params.in_files.push_back(argv[i]);
        return true;
    }
    if (arg == "-n" || arg == "--predict" || arg == "--n-predict") {
        CHECK_ARG
        params.n_predict = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-tgsl" || arg == "--token-generation-speed-limit") {
        CHECK_ARG
        params.token_generation_speed_limit = std::stof(argv[i]);
        if (params.token_generation_speed_limit < 0) {
            invalid_param = true;
            return true;
        }
        return true;
    }
    if (arg == "--top-k") {
        CHECK_ARG
        sparams.top_k = std::stoi(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TOP_K;
        return true;
    }
    if (arg == "-mc" || arg == "--max-candidates") {
        CHECK_ARG
        sparams.max_candidates = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-c" || arg == "--ctx-size") {
        CHECK_ARG
        params.n_ctx = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-cd" || arg == "--ctx-size-draft") {
        CHECK_ARG
        params.speculative.n_ctx = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-gan" || arg == "--grp-attn-n") {
        CHECK_ARG
        params.grp_attn_n = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-gaw" || arg == "--grp-attn-w") {
        CHECK_ARG
        params.grp_attn_w = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--rope-freq-base") {
        CHECK_ARG
        params.rope_freq_base = std::stof(argv[i]);
        return true;
    }
    if (arg == "--rope-freq-scale") {
        CHECK_ARG
        params.rope_freq_scale = std::stof(argv[i]);
        return true;
    }
    if (arg == "--rope-scaling") {
        CHECK_ARG
        std::string value(argv[i]);
        /**/ if (value == "none") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE; }
        else if (value == "linear") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR; }
        else if (value == "yarn") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN; }
        else { invalid_param = true; }
        return true;
    }
    if (arg == "--rope-scale") {
        CHECK_ARG
        params.rope_freq_scale = 1.0f / std::stof(argv[i]);
        return true;
    }
    if (arg == "--yarn-orig-ctx") {
        CHECK_ARG
        params.yarn_orig_ctx = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--yarn-ext-factor") {
        CHECK_ARG
        params.yarn_ext_factor = std::stof(argv[i]);
        return true;
    }
    if (arg == "--yarn-attn-factor") {
        CHECK_ARG
        params.yarn_attn_factor = std::stof(argv[i]);
        return true;
    }
    if (arg == "--yarn-beta-fast") {
        CHECK_ARG
        params.yarn_beta_fast = std::stof(argv[i]);
        return true;
    }
    if (arg == "--yarn-beta-slow") {
        CHECK_ARG
        params.yarn_beta_slow = std::stof(argv[i]);
        return true;
    }
    if (arg == "--pooling") {
        CHECK_ARG
        std::string value(argv[i]);
        /**/ if (value == "none") { params.pooling_type = LLAMA_POOLING_TYPE_NONE; }
        else if (value == "mean") { params.pooling_type = LLAMA_POOLING_TYPE_MEAN; }
        else if (value == "cls") { params.pooling_type = LLAMA_POOLING_TYPE_CLS; }
        else if (value == "last") { params.pooling_type = LLAMA_POOLING_TYPE_LAST; }
        else { invalid_param = true; }
        return true;
    }
    if (arg == "--attention") {
        CHECK_ARG
        std::string value(argv[i]);
        /**/ if (value == "causal") { params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL; }
        else if (value == "non-causal") { params.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL; }
        else { invalid_param = true; }
        return true;
    }
    if (arg == "-dt" || arg == "--defrag-thold") {
        CHECK_ARG
        params.defrag_thold = std::stof(argv[i]);
        return true;
    }
    if (arg == "-mea" || arg == "--max-extra-alloc") {
        CHECK_ARG
        params.max_extra_alloc_MiB = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-nrep" || arg == "--n-repetitions") {
        CHECK_ARG
        params.nrep = std::stoi(argv[i]);
        return true;
    }
    if (params.sweep_bench && arg == "--sweep-stride") {
        CHECK_ARG
        params.sweep_stride = std::stoi(argv[i]);
        return true;
    }
    if (params.sweep_bench && arg == "--sweep-memory") {
        params.sweep_memory = true;
        return true;
    }
    if (arg == "--samplers") {
        CHECK_ARG
        const auto sampler_names = string_split(argv[i], ";");
        sparams.samplers_sequence = llama_sampling_types_from_names(sampler_names, true);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS;
        return true;
    }
    if (arg == "--sampling-seq") {
        CHECK_ARG
        sparams.samplers_sequence = llama_sampling_types_from_chars(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS;
        return true;
    }
    if (arg == "--top-p") {
        CHECK_ARG
        sparams.top_p = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TOP_P;
        return true;
    }
    if (arg == "--min-p") {
        CHECK_ARG
        sparams.min_p = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_MIN_P;
        return true;
    }
    if (arg == "--temp") {
        CHECK_ARG
        sparams.temp = std::stof(argv[i]);
        sparams.temp = std::max(sparams.temp, 0.0f);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TEMP;
        return true;
    }
    if (arg == "--tfs") {
        CHECK_ARG
        sparams.tfs_z = std::stof(argv[i]);
        return true;
    }
    if (arg == "--typical") {
        CHECK_ARG
        sparams.typical_p = std::stof(argv[i]);
        return true;
    }
    if (arg == "--repeat-last-n") {
        CHECK_ARG
        sparams.penalty_last_n = std::stoi(argv[i]);
        sparams.n_prev = std::max(sparams.n_prev, sparams.penalty_last_n);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N;
        return true;
    }
    if (arg == "--repeat-penalty") {
        CHECK_ARG
        sparams.penalty_repeat = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT;
        return true;
    }
    if (arg == "--frequency-penalty") {
        CHECK_ARG
        sparams.penalty_freq = std::stof(argv[i]);
        return true;
    }
    if (arg == "--presence-penalty") {
        CHECK_ARG
        sparams.penalty_present = std::stof(argv[i]);
        return true;
    }
    if (arg == "--dynatemp-range") {
        CHECK_ARG
        sparams.dynatemp_range = std::stof(argv[i]);
        return true;
    }
    if (arg == "--dynatemp-exp") {
        CHECK_ARG
        sparams.dynatemp_exponent = std::stof(argv[i]);
        return true;
    }
    if (arg == "--mirostat") {
        CHECK_ARG
        sparams.mirostat = std::stoi(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT;
        return true;
    }
    if (arg == "--mirostat-lr") {
        CHECK_ARG
        sparams.mirostat_eta = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA;
        return true;
    }
    if (arg == "--mirostat-ent") {
        CHECK_ARG
        sparams.mirostat_tau = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU;
        return true;
    }
    if (arg == "--xtc-probability") {
        CHECK_ARG
        sparams.xtc_probability = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY;
        return true;
    }
    if (arg == "--xtc-threshold") {
        CHECK_ARG
        sparams.xtc_threshold = std::stof(argv[i]);
        sparams.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD;
        return true;
    }
    if (arg == "--top-n-sigma") {
        CHECK_ARG
        sparams.top_n_sigma = std::stof(argv[i]);
        return true;
    }
    if (arg == "-eostp" || arg == "--eos-token-probability") {
        CHECK_ARG
        sparams.eos_token_probability = std::max(0.0f, std::stof(argv[i]));
        return true;
    }
    if (arg == "-seosgt" || arg == "--special-eosg-token") {
        CHECK_ARG
        for (const auto & token : string_split<std::string>(argv[i], ',')) {
            if (!token.empty()) {
                sparams.special_eosg_tokens.push_back(token);
            }
        }
        return true;
    }

    if (arg == "--dry-multiplier") {
        CHECK_ARG
            sparams.dry_multiplier = std::stof(argv[i]);
        return true;
    }
    if (arg == "--dry-base") {
        CHECK_ARG
            sparams.dry_base = std::stof(argv[i]);
        return true;
    }
    if (arg == "--dry-allowed-length") {
        CHECK_ARG
            sparams.dry_allowed_length = std::stof(argv[i]);
        return true;
    }
    if (arg == "--dry-penalty-last-n") {
        CHECK_ARG
            sparams.dry_penalty_last_n = std::stof(argv[i]);
        return true;
    }
    if (arg == "--dry-sequence-breaker") {
        CHECK_ARG
        static bool defaults_cleared = false;

        if (!defaults_cleared) {
            params.sparams.dry_sequence_breakers.clear();
            defaults_cleared = true;
        }
       std::string value= std::string(argv[i]);
        if (value == "none") {
            params.sparams.dry_sequence_breakers.clear();
        }
        else {
            for (size_t i = 0; i < value.size(); i++) {
                params.sparams.dry_sequence_breakers.emplace_back(std::string{}+value[i]);
            }
        }
        return true;
    }
    if (arg == "--adaptive-target") {
        CHECK_ARG
        sparams.adaptive_target = std::stof(argv[i]);
        return true;
    }
    if (arg == "--adaptive-decay") {
        CHECK_ARG
        sparams.adaptive_decay = std::stof(argv[i]);
        return true;
    }
    if (arg == "--adaptive-updt-w-cur") {
        sparams.adaptive_updt_w_cur = true;
        return true;
    }
    if (arg == "--spec-replace") {
        CHECK_ARG
        std::string target = argv[i];
        CHECK_ARG
        std::string draft = argv[i];
        params.speculative.replacements.emplace_back(std::move(target), std::move(draft));
        return true;
    }
    if (arg == "-cfg-np" || arg == "--cfg-negative-prompt") {
        CHECK_ARG
        sparams.cfg_negative_prompt = argv[i];
        return true;
    }
    if (arg == "-cfg-np-f" || arg == "--cfg-negative-prompt-file") {
        CHECK_ARG
        std::ifstream file(argv[i]);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        std::copy(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>(), back_inserter(sparams.cfg_negative_prompt));
        if (!sparams.cfg_negative_prompt.empty() && sparams.cfg_negative_prompt.back() == '\n') {
            sparams.cfg_negative_prompt.pop_back();
        }
        return true;
    }
    if (arg == "-cfg-s" || arg == "--cfg-scale") {
        CHECK_ARG
        sparams.cfg_scale = std::stof(argv[i]);
        return true;
    }
    if (arg == "-b" || arg == "--batch-size") {
        CHECK_ARG
        params.n_batch = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ub" || arg == "--ubatch-size") {
        CHECK_ARG
        params.n_ubatch = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--keep") {
        CHECK_ARG
        params.n_keep = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--draft" || arg == "--draft-max" || arg == "--draft-n") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the value inside the relevant repeated --spec-type entry, e.g. --spec-type mtp:n_max=" + std::string(argv[i]) + ",p_min=0.0 or --spec-type draft:n_max=" + std::string(argv[i]) + ",p_min=0.0");
    }
    if (arg == "--draft-min" || arg == "--draft-n-min") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the value inside the relevant repeated --spec-type entry using the canonical key n_min, e.g. --spec-type ngram-mod:n_min=" + std::string(argv[i]));
    }
    if (arg == "--draft-p-min") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the value inside the relevant repeated --spec-type entry using the canonical key p_min, e.g. --spec-type mtp:p_min=" + std::string(argv[i]));
    }
    if (arg == "--spec-ckpt-mode" || arg == "--recurrent-ckpt-mode") {
        CHECK_ARG
        const std::string val = argv[i];
        if (val == "auto" || val == "AUTO") {
            params.speculative.spec_ckpt_mode = LLAMA_SPEC_CKPT_AUTO;
        } else if (val == "per-step" || val == "PER_STEP") {
            params.speculative.spec_ckpt_mode = LLAMA_SPEC_CKPT_PER_STEP;
        } else if (val == "gpu-fallback" || val == "GPU_FALLBACK") {
            params.speculative.spec_ckpt_mode = LLAMA_SPEC_CKPT_GPU_FALLBACK;
        } else if (val == "cpu" || val == "CPU") {
            params.speculative.spec_ckpt_mode = LLAMA_SPEC_CKPT_CPU;
        } else {
            throw std::invalid_argument("unknown " + std::string(arg) + " value: " + val +
                "; expected auto, per-step, gpu-fallback, or cpu");
        }
        if (arg == "--recurrent-ckpt-mode") {
            fprintf(stderr, "warning: --recurrent-ckpt-mode is deprecated; use --spec-ckpt-mode\n");
        }
        return true;
    }
    if (arg == "--spec-autotune") {
        params.speculative.autotune = true;
        return true;
    }
    if (arg == "--spec-max-loss") {
        CHECK_ARG
        params.speculative.max_loss = std::stof(argv[i]);
        return true;
    }
    if (arg == "--chunks") {
        CHECK_ARG
        params.n_chunks = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-np" || arg == "--parallel") {
        CHECK_ARG
        params.n_parallel = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ns" || arg == "--sequences") {
        CHECK_ARG
        params.n_sequences = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ps" || arg == "--p-split") {
        CHECK_ARG
        params.p_split = std::stof(argv[i]);
        return true;
    }
    if (arg == "-m" || arg == "--model") {
        CHECK_ARG
        params.model = argv[i];
        return true;
    }
    if (arg == "-tokembed" || arg == "--token-embeddings") {
        CHECK_ARG
        params.token_embd_path = argv[i];
        return true;
    }
    if (arg == "-outweight" || arg == "--output-weight") {
        CHECK_ARG
        params.output_weight_path = argv[i];
        return true;
    }
    if (arg == "-md" || arg == "--model-draft") {
        CHECK_ARG
        params.speculative.model = argv[i];
        return true;
    }
    if (arg == "--spec-stage") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "repeated --spec-type SPEC[:k=v,...] entries, e.g. --spec-type ngram-mod:n_max=64,n_min=2,ngram_size_n=8 --spec-type mtp:n_max=1,p_min=0.0");
    }
    if (arg == "--spec-type") {
        CHECK_ARG
        params.speculative.stages.push_back(common_speculative_stage_from_arg(argv[i]));
        const auto resolved = params.speculative.get_resolved_stages();
        params.speculative.type = resolved.empty() ? COMMON_SPECULATIVE_TYPE_NONE : resolved.front().type;
        params.has_mtp = params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
        return true;
    }
    if (arg == "--spec-ngram-size-n") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the canonical stage key inside --spec-type, e.g. --spec-type ngram-mod:ngram_size_n=" + std::string(argv[i]));
    }
    if (arg == "--spec-ngram-size-m") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the canonical stage key inside --spec-type, e.g. --spec-type ngram-map-k4v:ngram_size_m=" + std::string(argv[i]));
    }
    if (arg == "--spec-ngram-min-hits") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the canonical stage key inside --spec-type, e.g. --spec-type ngram-map-k4v:ngram_min_hits=" + std::string(argv[i]));
    }
    if (arg == "--suffix-pattern-len") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the canonical stage key inside --spec-type, e.g. --spec-type suffix:suffix_min_match_len=" + std::string(argv[i]));
    }
    if (arg == "--suffix-max-depth") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the canonical stage key inside --spec-type, e.g. --spec-type suffix:suffix_max_depth=" + std::string(argv[i]));
    }
    if (arg == "--suffix-corpus") {
        CHECK_ARG
        throw common_speculative_legacy_option_error(arg,
            "the canonical stage key inside --spec-type, e.g. --spec-type suffix:suffix_corpus=" + std::string(argv[i]));
    }
    if (arg == "-a" || arg == "--alias") {
        CHECK_ARG
        params.model_alias = argv[i];
        return true;
    }
    if (arg == "-mu" || arg == "--model-url") {
        CHECK_ARG
        params.model_url = argv[i];
        return true;
    }
    if (arg == "-hft" || arg == "--hf-token") {
        if (++i >= argc) {
          invalid_param = true;
          return true;
        }
        params.hf_token = argv[i];
        return true;
    }
    if (arg == "-hf" || arg == "-hfr" || arg == "--hf-repo") {
        CHECK_ARG
        params.hf_repo = argv[i];
        return true;
    }
    if (arg == "-hff" || arg == "--hf-file") {
        CHECK_ARG
        params.hf_file = argv[i];
        return true;
    }
    if (arg == "--lora") {
        CHECK_ARG
        params.lora_adapters.push_back({
            std::string(argv[i]),
            1.0,
        });
        return true;
    }
    if (arg == "--lora-scaled") {
        CHECK_ARG
        std::string lora_adapter = argv[i];
        CHECK_ARG
        params.lora_adapters.push_back({
            lora_adapter,
            std::stof(argv[i]),
        });
        return true;
    }
    if (arg == "--lora-init-without-apply") {
        params.lora_init_without_apply = true;
        return true;
    }
    if (arg == "--lora-alias") {
        CHECK_ARG
        const std::string value = argv[i];
        const size_t eq = value.find('=');
        if (eq == std::string::npos || eq == 0) {
            fprintf(stderr, "error: --lora-alias expects NAME=ID[:SCALE][,ID[:SCALE]...], got '%s'\n", value.c_str());
            invalid_param = true;
            return true;
        }
        params.lora_aliases.emplace_back(value.substr(0, eq), value.substr(eq + 1));
        return true;
    }
    if (arg == "-cv" || arg == "--control-vector") {
        CHECK_ARG
        params.control_vectors.push_back({ 1.0f, argv[i], });
        return true;
    }
    if (arg == "-cv-s" || arg == "--control-vector-scaled") {
        CHECK_ARG
        const char* fname = argv[i];
        CHECK_ARG
        params.control_vectors.push_back({ std::stof(argv[i]), fname, });
        return true;
    }
    if (arg == "-cv-lr" || arg == "--control-vector-layer-range") {
        CHECK_ARG
        params.control_vector_layer_start = std::stoi(argv[i]);
        CHECK_ARG
        params.control_vector_layer_end = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-mm" || arg == "--mmproj") {
        CHECK_ARG
        params.mmproj.path = argv[i];
        return true;
    }
    if (arg == "-mmu" || arg == "--mmproj-url") {
        CHECK_ARG
        params.mmproj.url = argv[i];
        return true;
    }
    if (arg == "--no-mmproj-offload") {
        params.mmproj_use_gpu = false;
        return true;
    }
    if (arg == "--mtmd-kq-type") {
        CHECK_ARG
        params.mtmd_kq_type = argv[i];
        return true;
    }
    if (arg == "--image" || arg == "--audio") {
        CHECK_ARG
        params.image.emplace_back(argv[i]);
        return true;
    }
    if (arg == "--image-min-tokens") {
        CHECK_ARG
            params.image_min_tokens = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--image-max-tokens") {
        CHECK_ARG
            params.image_max_tokens = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-i" || arg == "--interactive") {
        params.interactive = true;
        return true;
    }
    if (arg == "-sp" || arg == "--special") {
        params.special = true;
        return true;
    }
    if (arg == "--embedding" || arg == "--embeddings") {
        params.embedding = true;
        return true;
    }
    if (arg == "--embd-normalize") {
        CHECK_ARG
        params.embd_normalize = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--embd-output-format") {
        CHECK_ARG
        params.embd_out = argv[i];
        return true;
    }
    if (arg == "--embd-separator") {
        CHECK_ARG
        params.embd_sep = argv[i];
        return true;
    }
    if (arg == "-if" || arg == "--interactive-first") {
        params.interactive_first = true;
        return true;
    }
    if (arg == "-cnv" || arg == "--conversation") {
        params.conversation = true;
        return true;
    }
    if (arg == "--infill") {
        params.infill = true;
        return true;
    }
    if (arg == "-dkvc" || arg == "--dump-kv-cache") {
        params.dump_kv_cache = true;
        return true;
    }
    if (arg == "-nkvo" || arg == "--no-kv-offload") {
        params.no_kv_offload = true;
        return true;
    }
    if (arg == "-ctk" || arg == "--cache-type-k") {
        CHECK_ARG
        params.cache_type_k = argv[i];
        return true;
    }
    if (arg == "-ctv" || arg == "--cache-type-v") {
        CHECK_ARG
        params.cache_type_v = argv[i];
        return true;
    }
    if (arg == "-ictk" || arg == "--indexer-cache-type-k") {
        CHECK_ARG
        params.indexer_cache_type_k = argv[i];
        return true;
    }
    if (arg == "-ctk-first" || arg == "--cache-type-k-first") {
        CHECK_ARG
        auto p = string_split(argv[i], ",");
        if (p.size() != 2) {
            invalid_param = true;
        } else {
            params.type_k_first = p[0];
            params.n_k_first = std::stoi(p[1].c_str());
        }
        return true;
    }
    if (arg == "-ctk-last" || arg == "--cache-type-k-last") {
        CHECK_ARG
        auto p = string_split(argv[i], ",");
        if (p.size() != 2) {
            invalid_param = true;
        } else {
            params.type_k_last = p[0];
            params.n_k_last = std::stoi(p[1].c_str());
        }
        return true;
    }
    if (arg == "-ctv-first" || arg == "--cache-type-v-first") {
        CHECK_ARG
        auto p = string_split(argv[i], ",");
        if (p.size() != 2) {
            invalid_param = true;
        } else {
            params.type_v_first = p[0];
            params.n_v_first = std::stoi(p[1].c_str());
        }
        return true;
    }
    if (arg == "-ctv-last" || arg == "--cache-type-v-last") {
        CHECK_ARG
        auto p = string_split(argv[i], ",");
        if (p.size() != 2) {
            invalid_param = true;
        } else {
            params.type_v_last = p[0];
            params.n_v_last = std::stoi(p[1].c_str());
        }
        return true;
    }
    if (arg == "-mtprot" || arg == "--mtp-requantize-output-tensor") {
        CHECK_ARG
        params.extra_output_type = argv[i];
        return true;
    }
    if (arg == "-ctkd" || arg == "--cache-type-k-draft") {
        CHECK_ARG
        params.speculative.cache_type_k = argv[i];
        return true;
    }
    if (arg == "-ctvd" || arg == "--cache-type-v-draft") {
        CHECK_ARG
        params.speculative.cache_type_v = argv[i];
        return true;
    }
    if (arg == "-mli" || arg == "--multiline-input") {
        params.multiline_input = true;
        return true;
    }
    if (arg == "--simple-io") {
        params.simple_io = true;
        return true;
    }
    if (arg == "-cb" || arg == "--cont-batching") {
        params.cont_batching = true;
        return true;
    }
    if (arg == "-nocb" || arg == "--no-cont-batching") {
        params.cont_batching = false;
        return true;
    }
    if (arg == "--fp8-precision") {
        CHECK_ARG
        const std::string value = argv[i];
        if (value == "auto") params.fp8_precision = LLAMA_FP8_PRECISION_AUTO;
        else if (value == "w8a16") params.fp8_precision = LLAMA_FP8_PRECISION_W8A16;
        else if (value == "w8a8") params.fp8_precision = LLAMA_FP8_PRECISION_W8A8;
        else invalid_param = true;
        return true;
    }
    if (arg == "--nvfp4-precision") {
        CHECK_ARG
        const std::string value = argv[i];
        if (value == "auto") params.nvfp4_precision = LLAMA_NVFP4_PRECISION_AUTO;
        else if (value == "w4a4") params.nvfp4_precision = LLAMA_NVFP4_PRECISION_W4A4;
        else if (value == "int8") params.nvfp4_precision = LLAMA_NVFP4_PRECISION_INT8;
        else invalid_param = true;
        return true;
    }
    if (arg == "-no-fa" || arg == "--no-flash-attn") {
        params.flash_attn = false;
        return true;
    }
    if (arg == "-mtmd-fa" || arg == "--mtmd-flash-attn") {
        CHECK_ARG
        std::string next_arg = argv[i];
        for (auto& c : next_arg) c = std::tolower(c);
        if (next_arg == "1" || next_arg == "on") {
            params.mtmd_flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        else if (next_arg == "auto") {
            params.mtmd_flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
        }
        else if (next_arg == "0" || next_arg == "off") {
            params.mtmd_flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        }
        else {
            invalid_param = true;
        }
        return true;
    }

    if (arg == "-fa" || arg == "--flash-attn") {
        CHECK_ARG
        std::string next_arg{argv[i]};
        for (auto& c : next_arg) c = std::tolower(c);
        if (next_arg == "auto" || next_arg == "1" || next_arg == "on") {
            params.flash_attn = true;
        }
        else if (next_arg == "off" || next_arg == "0") {
            params.flash_attn = false;
        }
        else {
            invalid_param = true;
        }
        return true;
    }
    if (arg == "-mla" || arg == "--mla-use") {
        CHECK_ARG
        params.mla_attn = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-dsa" || arg == "--dsa") {
        params.dsa = true;
        return true;
    }
    if (arg == "-fidx" || arg == "--fused-indexer-topk") {
        params.fused_idx_topk = true;
        return true;
    }
    if (arg == "-no-fidx" || arg == "--no-fused-indexer-topk") {
        params.fused_idx_topk = false;
        return true;
    }
    if (arg == "--swa-compress") {
        params.swa_compress = true;
        return true;
    }
    if (arg == "--swa-split") {
        // Keep the compacted sliding-window cache sharded on the per-device KV head
        // shards (split-mode tensor parallel/attn). It only makes sense together with
        // --swa-compress, so enable compaction as well.
        params.swa_split    = true;
        params.swa_compress = true;
        return true;
    }
    if (arg == "-feod" || arg == "--force-expert-offload-device") {
        params.feod = true;
        return true;
    }
    if (arg == "-dsv41-r-k" || arg == "--dsv41-replay-keep") {
        CHECK_ARG
        params.dsv41_replay_keep = std::max(0, std::stoi(argv[i]));
        return true;
    }
    if (arg == "-dsv4l-s" || arg == "-dsv4ls" || arg == "--dsv4-legacy-state") {
        params.dsv4_legacy_state = true;
        return true;
    }
    if (arg == "-dsatk" || arg == "--dsa-top-k") {
        CHECK_ARG
        params.dsa_top_k = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-amb" || arg == "--attention-max-batch") {
        CHECK_ARG
        params.attn_max_batch = std::stoi(argv[i]);
        if (params.attn_max_batch > 0 && params.attn_max_batch < 128) {
            LLAMA_LOG_WARN("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX amb = %d is too low. Changing to 128\n", params.attn_max_batch);
            params.attn_max_batch = 128;
        }
        return true;
    }
    if (arg == "-no-fmoe" || arg == "--no-fused-moe") {
        params.fused_moe_up_gate = false;
        return true;
    }
    if (arg == "-ger" || arg == "--grouped-expert-routing") {
        params.grouped_expert_routing = true;
        return true;
    }
    if (arg == "-no-fug" || arg == "--no-fused-up-gate") {
        params.fused_up_gate = false;
        return true;
    }
    if (arg == "-no-mmad" || arg == "--no-fused-mul-multiadd") {
        params.fused_mmad = false;
        return true;
    }
    if (arg == "-rcache" || arg == "--rope-cache") {
        params.rope_cache = true;
        return true;
    }
    if (arg == "-gr" || arg == "--graph-reuse") {
        params.graph_reuse = true;
        return true;
    }
    if (arg == "-no-gr" || arg == "--no-graph-reuse") {
        params.graph_reuse = false;
        return true;
    }
    if (arg == "-ser" || arg == "--smart-expert-reduction") {
        CHECK_ARG
        auto values = string_split_pairs<int,float>(argv[i], ',');
        if (values.size() == 1) {
            params.min_experts    = values.front().first;
            params.thresh_experts = values.front().second;
        } else {
            invalid_param = true;
        }
        return true;
    }
    if (arg == "-co" || arg == "--color") {
        params.use_color = true;
        return true;
    }
    if (arg == "--mlock") {
        params.use_mlock = true;
        return true;
    }
    if (arg == "-ngl" || arg == "--gpu-layers" || arg == "--n-gpu-layers") {
        CHECK_ARG
        params.n_gpu_layers = std::stoi(argv[i]);
        if (!llama_supports_gpu_offload()) {
            fprintf(stderr, "warning: not compiled with GPU offload support, --gpu-layers option will be ignored\n");
            fprintf(stderr, "warning: see main README.md for information on enabling GPU BLAS support\n");
        }
        return true;
    }
    if (arg == "-ngld" || arg == "--gpu-layers-draft" || arg == "--n-gpu-layers-draft") {
        CHECK_ARG
        params.speculative.n_gpu_layers = std::stoi(argv[i]);
        if (!llama_supports_gpu_offload()) {
            fprintf(stderr, "warning: not compiled with GPU offload support, --gpu-layers-draft option will be ignored\n");
            fprintf(stderr, "warning: see main README.md for information on enabling GPU BLAS support\n");
        }
        return true;
    }
    if (arg == "-mg" || arg == "--main-gpu") {
        CHECK_ARG
        params.main_gpu = std::stoi(argv[i]);
#ifndef GGML_USE_CUDA_SYCL_VULKAN
        fprintf(stderr, "warning: llama.cpp was compiled without CUDA/SYCL/Vulkan. Setting the main GPU has no effect.\n");
#endif // GGML_USE_CUDA_SYCL_VULKAN
        return true;
    }
    else if (arg == "--max-gpu-per-split" || arg == "--max-gpu" ||  arg == "-mgps") {
        CHECK_ARG
        params.max_gpu_per_split = std::stoi(argv[i]);
        return true;
    }
    else if (arg == "--split-adjust-step-frequency" || arg == "-sasf") {
        CHECK_ARG
        params.split_adjust_step_frequency = std::stof(argv[i]);
        return true;
    }
    else if (arg == "--split-tensor-split-factor" || arg == "-stpf") {
        CHECK_ARG
        params.split_tensor_split_factor = std::stof(argv[i]);
        return true;
    }
    else if (arg == "--split-vram-free-factor" || arg == "-svff") {
        CHECK_ARG
        params.split_vram_free_factor = std::stof(argv[i]);
        return true;
    }
    else if (arg == "--split-usage-penalty-factor" || arg == "-supf") {
        CHECK_ARG
        params.split_usage_penalty_factor = std::stof(argv[i]);
        return true;
    }
    else if (arg == "--split-vram-reserve-factor" || arg == "-svrf") {
        CHECK_ARG
        std::string arg_next = argv[i];
        const std::regex regex{ R"([,/]+)" };
        std::sregex_token_iterator it{ arg_next.begin(), arg_next.end(), regex, -1 };
        std::vector<std::string> split_arg{ it, {} };
        if (split_arg.size() > llama_max_devices()) {
            invalid_param = true;
            return true;
        }
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            if (i < split_arg.size()) {
                params.split_vram_reserve_factor[i] = std::stof(split_arg[i]);
            } else {
                params.split_vram_reserve_factor[i] = 0.0f;
            }
        }
        return true;
    }
    else if (arg == "--split-adjust-vram-aware" || arg == "-sava") {
        params.split_adjust_vram_aware = true;
        return true;
    }
    else if (arg == "--split-adjust-not-used" || arg == "-sanu") {
        params.split_adjust_not_used = true;
        return true;
    }
    else if (arg == "--split-granularity" || arg == "-sg") {
        CHECK_ARG
        params.split_granularity = std::max(1, std::stoi(argv[i]));
        return true;
    }
    if (arg == "-sm" || arg == "--split-mode") {
        CHECK_ARG
        std::string arg_next = argv[i];
        if (arg_next == "none") {
            params.split_mode = LLAMA_SPLIT_MODE_NONE;
        }
        else if (arg_next == "layer") {
            params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }
        else if (arg_next == "attn") {
            params.split_mode = LLAMA_SPLIT_MODE_ATTN;
        }
        else if (arg_next == "tenpar" || arg_next == "graph") {
            params.split_mode = LLAMA_SPLIT_MODE_TENSOR_PARALLEL;
        }
        else {
            invalid_param = true;
            return true;
        }
#ifndef GGML_USE_CUDA_SYCL_VULKAN
        fprintf(stderr, "warning: llama.cpp was compiled without CUDA/SYCL/Vulkan. Setting the split mode has no effect.\n");
#endif // GGML_USE_CUDA_SYCL_VULKAN
        return true;
    }
    if (arg == "-ts" || arg == "--tensor-split") {
        CHECK_ARG
        std::string arg_next = argv[i];

        // split string by , and /
        const std::regex regex{ R"([,/]+)" };
        std::sregex_token_iterator it{ arg_next.begin(), arg_next.end(), regex, -1 };
        std::vector<std::string> split_arg{ it, {} };
        if (split_arg.size() > llama_max_devices()) {
            invalid_param = true;
            return true;
        }
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            if (i < split_arg.size()) {
                params.tensor_split[i] = std::stof(split_arg[i]);
            }
            else {
                params.tensor_split[i] = 0.0f;
            }
        }
#ifndef GGML_USE_CUDA_SYCL_VULKAN
        fprintf(stderr, "warning: llama.cpp was compiled without CUDA/SYCL/Vulkan. Setting a tensor split has no effect.\n");
#endif // GGML_USE_CUDA_SYCL_VULKAN
        return true;
    }
    if (arg == "-tss" || arg == "--tensor-split-strict") {
        params.tensor_split_strict = true;
        return true;
    }
    if (arg == "--rpc") {
        CHECK_ARG
#ifdef GGML_USE_RPC
        std::string servers(argv[i]);
        servers = add_rpc_devices(servers);
        if (servers.empty()) {
            return false;
        }
        params.rpc_servers = servers;
#endif
        return true;
    }
    if (arg == "-okv" || arg == "--override-kv") {
        CHECK_ARG
            if (!string_parse_kv_override(argv[i], params.kv_overrides)) {
                fprintf(stderr, "error: Invalid type for KV override: %s\n", argv[i]);
                invalid_param = true;
                return true;
            }
        return true;
    }
    if (arg == "-ot" || arg == "--override-tensor") {
        CHECK_ARG
        if (!parse_buft_overrides(std::string{ argv[i] }, params.tensor_buft_overrides)) {
            fprintf(stderr, "error: Invalid tensor buffer type override: %s\n", argv[i]);
            invalid_param = true;
        }
        return true;
    }
    if (arg == "-gfm" || arg == "--gpu-fit-margin") {
        CHECK_ARG
        auto p = string_split_pairs<int,int>(argv[i], ',');
        if (p.empty()) {
            fprintf(stderr, "error: invalid GPU split margin argument: %s\n", argv[i]);
            invalid_param = true;
        } else {
            auto cur_size = params.fit_margin_array.size();
            params.fit_margin_array.resize(cur_size + 2*p.size());
            for (auto & pair : p) {
                params.fit_margin_array[cur_size+0] = pair.first;
                params.fit_margin_array[cur_size+1] = pair.second;
                cur_size += 2;
            }
        }
        return true;
    }
    if (arg == "-cuda" || arg == "--cuda-params") {
        CHECK_ARG
        params.cuda_params = argv[i];
        return true;
    }
    if (arg == "--shark") {
        // Optional value: --shark N or N,N,... sets the external poller
        // interval(s) in ms. Single value applies to every WDDM GPU; a comma
        // list maps positionally. Bare --shark applies the default 25 ms to
        // every WDDM GPU.
        params.shark_enable = true;
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.shark_interval_ms = string_split<int>(argv[i+1], ',');
            for (int v : params.shark_interval_ms) {
                if (v < 1) {
                    fprintf(stderr, "error: --shark intervals must be >= 1 ms\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the interval value
        } else {
            params.shark_interval_ms = {25};
        }
        return true;
    }
    if (arg == "-p-nv" || arg == "--poller-nvapi" || arg == "-piranha") {
        // Optional value: --poller-nvapi N or N,N,... sets the in-process NVAPI
        // poller interval(s) in ms (same per-GPU mapping as --shark). A 0 in
        // the list disables polling on that GPU; --poller-nvapi 0 disables the
        // poller entirely. Bare --poller-nvapi applies the default 50 ms to every
        // WDDM GPU.
        params.poller_nvapi_enable = true;
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_nvapi_interval_ms = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_nvapi_interval_ms) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-nvapi intervals must be >= 0 ms (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the interval value
        } else {
            params.poller_nvapi_interval_ms = {50};
        }
        return true;
    }
    if (arg == "-p-temps" || arg == "--poller-temps" || arg == "-pt") {
        // --poller-temps N,N: per-card heat protection thresholds in Celsius.
        // First value = pause temp, second = resume temp. A single value N sets
        // pause = N with resume = N - 10°C hysteresis. Bare --poller-temps keeps
        // the defaults (85,75); 0 disables heat protection.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_temps = string_split<int>(argv[i+1], ',');
            if (params.poller_temps.size() > 2) {
                fprintf(stderr, "error: --poller-temps accepts at most 2 values: pause,resume (e.g. --poller-temps 85,75)\n");
                invalid_param = true;
            }
            for (int v : params.poller_temps) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-temps values must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_temps = {85, 75};
        }
        return true;
    }
    if (arg == "-p-warm-fma" || arg == "--poller-warmup-fma" || arg == "-orca") {
        // Optional value: --poller-warmup-fma FMA1,FMA2,... sets the per-GPU FMA chain
        // length (positional, 0 disables a GPU). Bare --poller-warmup-fma applies the
        // default 32768 FMA to every WDDM GPU.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_warmup_fma_strength = string_split<int>(argv[i+1], ',');
            if (params.poller_warmup_fma_strength.empty()) {
                fprintf(stderr, "error: --poller-warmup-fma requires at least one FMA length, e.g. --poller-warmup-fma 262144,393216\n");
                invalid_param = true;
            }
            i++;
        } else {
            params.poller_warmup_fma_strength = {GGML_POLLER_WARMUP_FMA_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-ping-fma-a" || arg == "--poller-ping-fma-amplitude" || arg == "-orca-ping") {
        // Optional value: --poller-ping-fma-amplitude FMA1,FMA2,... sets the per-GPU FMA ping
        // strength (positional, 0 disables a GPU). Bare --poller-ping-fma-amplitude applies
        // the default 8192 to every WDDM GPU.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_ping_fma_amplitude = string_split<int>(argv[i+1], ',');
            if (params.poller_ping_fma_amplitude.empty()) {
                fprintf(stderr, "error: --poller-ping-fma-amplitude requires at least one FMA length, e.g. --poller-ping-fma-amplitude 8192,98304\n");
                invalid_param = true;
            }
            i++;
        } else {
            params.poller_ping_fma_amplitude = {GGML_POLLER_PING_FMA_AMPLITUDE_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-ping-mma-a" || arg == "--poller-ping-mma-amplitude" || arg == "-kraken-ping") {
        // Optional value: --poller-ping-mma-amplitude MMA1,MMA2,... sets the per-GPU tensor-core
        // (HMMA) ping strength for the autonomous --poller-ping-mma thread (positional, 0 disables
        // a GPU). Bare --poller-ping-mma-amplitude applies the default 8192 to every WDDM GPU.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_ping_mma_amplitude = string_split<int>(argv[i+1], ',');
            if (params.poller_ping_mma_amplitude.empty()) {
                fprintf(stderr, "error: --poller-ping-mma-amplitude requires at least one MMA length, e.g. --poller-ping-mma-amplitude 8192,16384\n");
                invalid_param = true;
            }
            i++;
        } else {
            params.poller_ping_mma_amplitude = {GGML_POLLER_PING_MMA_AMPLITUDE_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-warm-mem" || arg == "--poller-warmup-mem" || arg == "-cobra") {
        // Optional value: --poller-warmup-mem N1,N2,... per-WDDM-GPU burst count (number of 2 MiB
        // passes over the companion buffer per TG batch, 0 = off for a GPU). Bare --poller-warmup-mem
        // applies the default 1 burst to every WDDM GPU.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_warmup_mem_bursts = string_split<int>(argv[i+1], ',');
            if (params.poller_warmup_mem_bursts.empty()) {
                fprintf(stderr, "error: --poller-warmup-mem requires at least one burst count, e.g. --poller-warmup-mem 4,8\n");
                invalid_param = true;
            }
            for (int v : params.poller_warmup_mem_bursts) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-warmup-mem burst counts must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_warmup_mem_bursts = {GGML_POLLER_WARMUP_MEM_BURSTS_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-act-fma" || arg == "--poller-activity-fma" || arg == "-fisherman") {
        // --poller-activity-fma FMA1,FMA2,...: per-WDDM-GPU FMA chain length for the
        // decode-solicited probe (0 = off for a GPU). Bare --poller-activity-fma applies the
        // default 8192 to every WDDM GPU. Decoupled from --shark/--poller-warmup-fma/--poller-nvapi.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_activity_fma_strength = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_activity_fma_strength) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-activity-fma FMA lengths must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_activity_fma_strength = {GGML_POLLER_ACTIVITY_FMA_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-warm-mma" || arg == "--poller-warmup-mma" || arg == "-kraken") {
        // --poller-warmup-mma MMA1,MMA2,...: per-WDDM-GPU HMMA chain length for the
        // tensor-core warmup (0 = off for a GPU). Bare --poller-warmup-mma applies the
        // default 8192 to every WDDM GPU. Same cadence as --poller-warmup-fma (every TG
        // batch), but tensor-core MMA gives a much denser pulse per ms.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_warmup_mma_strength = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_warmup_mma_strength) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-warmup-mma MMA lengths must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_warmup_mma_strength = {GGML_POLLER_WARMUP_MMA_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-warm-i" || arg == "--poller-warmup-interval" || arg == "-warmstream") {
        // --poller-warmup-interval N[,N,...]: per-WDDM-GPU token interval between warmup bursts.
        // Applies to all three warmup functions (mma, fma, mem): each GPU fires its burst on
        // every N-th TG batch instead of every batch. Single value broadcasts to every WDDM GPU
        // (bare --poller-warmup-interval = 1 = every batch); more values map positionally;
        // missing values use the default.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_warmup_interval = string_split<int>(argv[i+1], ',');
            if (params.poller_warmup_interval.empty()) {
                fprintf(stderr, "error: --poller-warmup-interval requires at least one interval, e.g. --poller-warmup-interval 4,2\n");
                invalid_param = true;
            }
            for (int v : params.poller_warmup_interval) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-warmup-interval intervals must be >= 0 (0 = never fire)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_warmup_interval = {GGML_POLLER_WARMUP_INTERVAL_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-warm-s" || arg == "--poller-warmup-start" || arg == "-streamsource") {
        // --poller-warmup-start N[,N,...]: per-WDDM-GPU first TG token at which the warmup
        // burst fires. Applies to all three warmup functions (mma, fma, mem): each GPU's burst
        // first fires on the N-th TG batch (token) of a phase. Single value broadcasts to every
        // WDDM GPU (bare --poller-warmup-start = 2 = fire on the second TG token, the historical
        // skip-first-batch behavior); more values map positionally; missing values use the
        // default. 0 = never fire on that GPU.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_warmup_start = string_split<int>(argv[i+1], ',');
            if (params.poller_warmup_start.empty()) {
                fprintf(stderr, "error: --poller-warmup-start requires at least one token, e.g. --poller-warmup-start 4,2\n");
                invalid_param = true;
            }
            for (int v : params.poller_warmup_start) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-warmup-start tokens must be >= 0 (0 = never fire)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_warmup_start = {GGML_POLLER_WARMUP_START_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-fma-o" || arg == "--poller-fma-occupancy" || arg == "-fishpit") {
        // --poller-fma-occupancy N[,N,...]: per-WDDM-GPU occupancy % of the poller FMA
        // kernels, direct 0..100: 0 = disabled (no burst), 100 = full grid. Scales the
        // burst grid so fewer SMs are engaged during the pulse, leaving more room for
        // the real TG compute. Single value broadcasts to every WDDM GPU (bare
        // --poller-fma-occupancy = 50, the default); more values map positionally;
        // missing values use the default. Applies to warmup, activity and ping. When
        // any FMA poller is used without this flag, the default 50 applies.
        if (i + 1 < argc && argv[i+1] != nullptr && (isdigit(argv[i+1][0]) || argv[i+1][0] == '.')) {
            params.poller_fma_occupancy = string_split<float>(argv[i+1], ',');
            if (params.poller_fma_occupancy.empty()) {
                fprintf(stderr, "error: --poller-fma-occupancy requires at least one value, e.g. --poller-fma-occupancy 25,50\n");
                invalid_param = true;
            }
            for (float v : params.poller_fma_occupancy) {
                if (v < 0.0f || v > 100.0f) {
                    fprintf(stderr, "error: --poller-fma-occupancy values must be 0..100 (0 = disabled)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_fma_occupancy = {GGML_POLLER_FMA_OCCUPANCY_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-mma-o" || arg == "--poller-mma-occupancy" || arg == "-abyss") {
        // --poller-mma-occupancy N[,N,...]: per-WDDM-GPU occupancy % of the poller MMA
        // kernels, direct 0..100: 0 = disabled (no burst), 100 = full grid. Scales the
        // burst grid so fewer SMs / tensor-core warps are engaged during the pulse,
        // leaving more room for the real TG compute. Single value broadcasts to every
        // WDDM GPU (bare --poller-mma-occupancy = 50, the default); more values map
        // positionally; missing values use the default. Applies to warmup, activity and
        // ping. When any MMA poller is used without this flag, the default 50 applies.
        if (i + 1 < argc && argv[i+1] != nullptr && (isdigit(argv[i+1][0]) || argv[i+1][0] == '.')) {
            params.poller_mma_occupancy = string_split<float>(argv[i+1], ',');
            if (params.poller_mma_occupancy.empty()) {
                fprintf(stderr, "error: --poller-mma-occupancy requires at least one value, e.g. --poller-mma-occupancy 25,50\n");
                invalid_param = true;
            }
            for (float v : params.poller_mma_occupancy) {
                if (v < 0.0f || v > 100.0f) {
                    fprintf(stderr, "error: --poller-mma-occupancy values must be 0..100 (0 = disabled)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_mma_occupancy = {GGML_POLLER_MMA_OCCUPANCY_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-mem-o" || arg == "--poller-mem-occupancy" || arg == "-snakepit") {
        // --poller-mem-occupancy N[,N,...]: per-WDDM-GPU L2 occupancy % of the poller mem
        // companion, direct 0..100: 0 = disabled (no burst), 100 = full 2 MiB buffer.
        // Scales the slots streamed per pass (the L2 footprint, then multiplied by the
        // burst count) so it leaves more L2 for the real TG compute. Single value
        // broadcasts to every WDDM GPU (bare --poller-mem-occupancy = 25, the default);
        // more values map positionally; missing values use the default. Applies to
        // warmup, activity and ping. When any mem poller is used without this flag, the
        // default 25 applies.
        if (i + 1 < argc && argv[i+1] != nullptr && (isdigit(argv[i+1][0]) || argv[i+1][0] == '.')) {
            params.poller_mem_occupancy = string_split<float>(argv[i+1], ',');
            if (params.poller_mem_occupancy.empty()) {
                fprintf(stderr, "error: --poller-mem-occupancy requires at least one value, e.g. --poller-mem-occupancy 12,25\n");
                invalid_param = true;
            }
            for (float v : params.poller_mem_occupancy) {
                if (v < 0.0f || v > 100.0f) {
                    fprintf(stderr, "error: --poller-mem-occupancy values must be 0..100 (0 = disabled)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_mem_occupancy = {GGML_POLLER_MEM_OCCUPANCY_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-act-mma" || arg == "--poller-activity-mma" || arg == "-harpoon") {
        // --poller-activity-mma MMA1,MMA2,...: per-WDDM-GPU HMMA chain length for the
        // decode-solicited tensor-core probe (0 = off for a GPU). Bare --poller-activity-mma
        // applies the default 8192 to every WDDM GPU. Like --poller-activity-fma but for
        // tensor cores: fires only when the GPU actually gets compute in the TG
        // batch, with a far denser pulse per ms.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_activity_mma_strength = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_activity_mma_strength) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-activity-mma MMA lengths must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_activity_mma_strength = {GGML_POLLER_ACTIVITY_MMA_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-act-mem" || arg == "--poller-activity-mem" || arg == "-spear") {
        // --poller-activity-mem N1,N2,...: per-WDDM-GPU burst count (number of 2 MiB passes) for the
        // decode-solicited mem-clock burst (0 = off for a GPU). Bare --poller-activity-mem applies
        // the default 1 burst to every WDDM GPU. Like --poller-activity-fma but for the mem
        // companion: fires only when the GPU actually gets compute in the TG batch.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_activity_mem_bursts = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_activity_mem_bursts) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-activity-mem burst counts must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_activity_mem_bursts = {GGML_POLLER_ACTIVITY_MEM_BURSTS_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-sync" || arg == "--poller-sync" || arg == "-hb") {
        // --poller-sync N,N,...: per-device event record+sync interval(s) in ms (0 = off
        // for a GPU). Bare --poller-sync applies the default 25 ms to every WDDM GPU.
        // Decoupled from --shark/--poller-warmup-fma/--poller-nvapi.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_sync_interval_ms = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_sync_interval_ms) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-sync intervals must be >= 0 ms (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the interval value
        } else {
            params.poller_sync_interval_ms = {25};
        }
        return true;
    }
    if (arg == "-p-ping-mem" || arg == "--poller-ping-mem" || arg == "-barracuda") {
        // --poller-ping-mem N or N,N,...: autonomous mem-clock stream. Single value
        // applies to every WDDM GPU; a comma list maps positionally (0 = off
        // for that GPU). Bare --poller-ping-mem applies the default 200 ms to every
        // WDDM GPU. Decoupled from --shark/--poller-warmup-fma/--poller-nvapi (no NVAPI).
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_ping_mem_interval_ms = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_ping_mem_interval_ms) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-ping-mem intervals must be >= 0 ms (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the interval value
        } else {
            params.poller_ping_mem_interval_ms = {200};
        }
        return true;
    }
    if (arg == "-p-ping-mem-a" || arg == "--poller-ping-mem-amplitude" || arg == "-cobra-ping") {
        // Optional value: --poller-ping-mem-amplitude N1,N2,... sets the per-GPU number of 2 MiB
        // passes (bursts) for each autonomous mem-clock ping (--poller-ping-mem); 0 disables a GPU.
        // Bare --poller-ping-mem-amplitude applies the default 1 burst to every WDDM GPU.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_ping_mem_amplitude = string_split<int>(argv[i+1], ',');
            if (params.poller_ping_mem_amplitude.empty()) {
                fprintf(stderr, "error: --poller-ping-mem-amplitude requires at least one burst count, e.g. --poller-ping-mem-amplitude 4,8\n");
                invalid_param = true;
            }
            for (int v : params.poller_ping_mem_amplitude) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-ping-mem-amplitude burst counts must be >= 0 (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the value
        } else {
            params.poller_ping_mem_amplitude = {GGML_POLLER_PING_MEM_AMPLITUDE_DEFAULT};
        }
        return true;
    }
    if (arg == "-p-ping-fma" || arg == "--poller-ping-fma" || arg == "-perch") {
        // --poller-ping-fma N or N,N,...: autonomous FMA ping (core-clock FMA half). Same
        // per-GPU mapping as --poller-ping-mem (0 = off for that GPU). Bare --poller-ping-fma
        // applies the default 100 ms to every WDDM GPU. Decoupled from the pollers.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_ping_fma_interval_ms = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_ping_fma_interval_ms) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-ping-fma intervals must be >= 0 ms (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the interval value
        } else {
            params.poller_ping_fma_interval_ms = {100};
        }
        return true;
    }
    if (arg == "-p-ping-mma" || arg == "--poller-ping-mma" || arg == "-megalodon") {
        // --poller-ping-mma N or N,N,...: autonomous tensor-core (HMMA) ping (core-clock MMA
        // half). Same per-GPU mapping as --poller-ping-fma (0 = off for that GPU); shares the
        // same ping thread. Bare --poller-ping-mma applies the default 100 ms to every WDDM
        // GPU. Decoupled from the pollers.
        if (i + 1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) {
            params.poller_ping_mma_interval_ms = string_split<int>(argv[i+1], ',');
            for (int v : params.poller_ping_mma_interval_ms) {
                if (v < 0) {
                    fprintf(stderr, "error: --poller-ping-mma intervals must be >= 0 ms (0 = off)\n");
                    invalid_param = true;
                    break;
                }
            }
            i++; // consume the interval value
        } else {
            params.poller_ping_mma_interval_ms = {100};
        }
        return true;
    }
    if (arg == "--shark-path") {
        CHECK_ARG
        params.shark_path = argv[i];
        return true;
    }
    if (arg == "--shark-arg") {
        CHECK_ARG
        params.shark_args.push_back(argv[i]);
        return true;
    }
    if (arg == "-mtp" || arg == "--multi-token-prediction") {
        throw common_speculative_legacy_option_error(arg,
            "--spec-type mtp:n_max=1,p_min=0.0");
    }
    if (arg == "-no-mtp" || arg == "--no-multi-token-prediction") {
        throw common_speculative_legacy_option_error(arg,
            "remove the mtp entry from repeated --spec-type arguments");
    }
    if (arg == "-draft" || arg == "--draft-params") {
        CHECK_ARG
        params.speculative.params = argv[i];
        return true;
    }
    if (arg == "-cmoe" || arg == "--cpu-moe") {
        params.ncmoe = 999;
        //params.tensor_buft_overrides.push_back({strdup("\\.ffn_(up|down|gate|gate_up)_exps\\.weight"), ggml_backend_cpu_buffer_type()});
        return true;
    }
    if (arg == "-ncmoe" || arg == "--n-cpu-moe") {
        CHECK_ARG
        // accept only a complete non-negative integer, no trailing garbage
        int32_t n_layers = 0;
        const char * value = argv[i];
        const char * end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, n_layers);
        if (parsed.ec != std::errc() || parsed.ptr != end || n_layers < 0) {
            fprintf(stderr, "error: Invalid value for --n-cpu-moe: %s (must be a non-negative integer)\n", argv[i]);
            invalid_param = true;
            return true;
        }
        params.ncmoe = n_layers;
        //for (int32_t l = 0; l < n_layers; ++l) {
        //    std::string pattern = "blk\\." + std::to_string(l) + "\\.(ffn_(up|down|gate|gate_up)_exps\\.weight)";
        //    params.tensor_buft_overrides.push_back({strdup(pattern.c_str()), ggml_backend_cpu_buffer_type()});
        //}
        return true;
    }
    if (arg == "--moe-cache-mib") {
        CHECK_ARG
        uint64_t mib = 0;
        const char * value = argv[i];
        const char * end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, mib);
        if (parsed.ec != std::errc() || parsed.ptr != end || value[0] == '-' ||
                mib > std::numeric_limits<size_t>::max() / (1024*1024)) {
            fprintf(stderr, "error: Invalid value for --moe-cache-mib: %s (must be non-negative and fit in MiB)\n", argv[i]);
            invalid_param = true;
            return true;
        }
        params.moe_cache_size = (size_t) mib * 1024 * 1024;
        return true;
    }
    if (arg == "--moe-cache-layers") {
        CHECK_ARG
        uint64_t layers = 0;
        const char * value = argv[i];
        const char * end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, layers);
        if (parsed.ec != std::errc() || parsed.ptr != end || value[0] == '-' ||
                layers > (uint64_t) std::numeric_limits<int32_t>::max()) {
            fprintf(stderr, "error: Invalid value for --moe-cache-layers: %s (must be non-negative and fit in a layer count)\n", argv[i]);
            invalid_param = true;
            return true;
        }
        params.moe_cache_layers = (int32_t) layers;
        return true;
    }
    if (arg == "--moe-cache-policy") {
        CHECK_ARG
        if (std::strcmp(argv[i], "lru") == 0) {
            params.moe_cache_policy = LLAMA_MOE_CACHE_POLICY_LRU;
        } else if (std::strcmp(argv[i], "classlru") == 0) {
            params.moe_cache_policy = LLAMA_MOE_CACHE_POLICY_CLASSLRU;
        } else {
            fprintf(stderr, "error: Invalid value for --moe-cache-policy: %s (expected lru or classlru)\n", argv[i]);
            invalid_param = true;
        }
        return true;
    }
    if (arg == "--moe-cache-cpu-share") {
        CHECK_ARG
        const char * value = argv[i];
        char * end = nullptr;
        const double share = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(share) || share < 0.0 || share > 1.0) {
            fprintf(stderr, "error: Invalid value for --moe-cache-cpu-share: %s (expected finite value in [0,1])\n", value);
            invalid_param = true;
            return true;
        }
        params.moe_cache_cpu_share = share;
        return true;
    }
    if (arg == "-fit" || arg == "--fit") {
        params.fit = true;
        return true;
    }
    if (arg == "--moe-cache-async" || arg == "-mca") {
        params.moe_cache_async = true;
        return true;
    }
    if (arg == "-dexp" || arg == "--defer-experts") {
        params.defer_experts = true;
        params.warmup = false;
        return true;
    }
    if (arg == "-dple" || arg == "--defer-ple") {
        params.defer_ple = true;
        return true;
    }
    if (arg == "--ngram-file" || arg == "--ple-file") {
        CHECK_ARG
        params.ngram_file = argv[i];
        return true;
    }
    if (arg == "--cpu-mask" || arg == "-cm") {
        CHECK_ARG;
        if (!cpu_affinity_parse_mask(argv[i], params.cpu_affinity)) {
            fprintf(stderr, "error: invalid CPU mask '%s' for %s\n", argv[i], arg.c_str());
            invalid_param = true;
            return true;
        }
        params.cpu_affinity_configured = true;
        params.cpu_affinity_auto = false;
        return true;
    }
    if (arg == "--cpu-range" || arg == "-cr") {
        CHECK_ARG;
        if (!cpu_affinity_parse_range(argv[i], params.cpu_affinity)) {
            fprintf(stderr, "error: invalid CPU range '%s' for %s\n", argv[i], arg.c_str());
            invalid_param = true;
            return true;
        }
        params.cpu_affinity_configured = true;
        params.cpu_affinity_auto = false;
        return true;
    }
    if (arg == "--cpu-affinity-auto" || arg == "-ca" || arg == "--cpu-affinity") {
        params.cpu_affinity.clear(); // last flag wins: drop any explicit list
        params.cpu_affinity_configured = true;
        params.cpu_affinity_auto = true;
        return true;
    }
    if (arg == "--no-cpu-affinity") {
        params.cpu_affinity.clear();
        params.cpu_affinity_configured = true;
        params.cpu_affinity_auto = false;
        return true;
    }
    if (arg == "-cp" || arg == "--cpu-power") {
        CHECK_ARG;
        int percent = 0;
        try {
            percent = std::stoi(argv[i]);
        } catch (...) {
            invalid_param = true;
            return true;
        }
        if (percent < 1 || percent > 100) {
            fprintf(stderr, "error: Invalid value for --cpu-power: %d (must be in 1..100)\n", percent);
            invalid_param = true;
        } else {
            params.cpu_power_cap = percent;
            params.cpu_power_set = true;
        }
        return true;
    }
    if (arg == "-psl" || arg == "--power-sleep") {
        CHECK_ARG;
        int percent = 0;
        try {
            percent = std::stoi(argv[i]);
        } catch (...) {
            invalid_param = true;
            return true;
        }
        if (percent < 1 || percent > 100) {
            fprintf(stderr, "error: Invalid value for --power-sleep: %d (must be in 1..100)\n", percent);
            invalid_param = true;
        } else {
            params.power_sleep = percent;
        }
        return true;
    }
    if (arg == "-prexp" || arg == "--prefetch-experts") {
        params.prefetch_experts = true;
        return true;
    }
    if (arg == "-prexp-t" || arg == "--prefetch-experts-threads") {
        CHECK_ARG;
        params.prefetch_experts_threads = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--fit-margin") {
        CHECK_ARG;
        int32_t margin = std::stoi(argv[i]);
        if (margin < 0) {
            fprintf(stderr, "error: Invalid value for --fit-margin: %d (must be >= 0)\n", margin);
            invalid_param = true;
        } else {
            params.fit_margin = margin;
        }
        return true;
    }
    if (arg == "-wgt" || arg == "--worst-graph-tokens") {
        CHECK_ARG;
        params.worst_graph_tokens = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-nmm" || arg == "--no-mmap") {
        params.use_mmap = false;
        return true;
    }
    if (arg == "-rtr" || arg == "--run-time-repack") {
        params.repack_tensors = true;
        params.use_mmap = false;
        // Optional r16 value (revived 61bdcdb2847 form): -rtr r16 repacks
        // IQ4_XS to IQ4_XS_R16 instead of R8. Bare -rtr keeps R8.
        if (i + 1 < argc && argv[i + 1][0] != '-') {
            std::string val = argv[i + 1];
            if (val == "r16") {
                ++i;
                iqk_set_repack_iq4_xs_r16(true);
            } else {
                invalid_param = true;
                return true;
            }
        }
        return true;
    }
    if (arg == "-rtr16p" || arg == "--run-time-repack-16-path") {
        params.repack_tensors = true;
        params.use_mmap = false;
        iqk_set_r16_path(true);
        return true;
    }
    if (arg == "-rtrd" || arg == "--run-time-repack-direct") {
        params.repack_tensors = true;
        params.use_mmap = false;
        iqk_set_direct_repacked(true);
        if (i + 1 < argc && argv[i + 1][0] != '-') {
            std::string val = argv[i + 1];
            if (val == "r16") {
                ++i;
                iqk_set_repack_iq4_xs_r16(true);
            } else {
                invalid_param = true;
                return true;
            }
        }
        return true;
    }
    if (arg == "-thp" || arg == "--transparent-huge-pages") {
        params.use_thp = true;
        return true;
    }
    if (arg == "-vq" || arg == "--validate-quants") {
        params.validate_quants = true;
        return true;
    }
    if (arg == "-mqkv" || arg == "--merge-qkv") {
        params.merge_qkv = true;
        return true;
    }
    if (arg == "-muge" || arg == "--merge-up-gate-experts") {
        params.merge_up_gate_exps = true;
        return true;
    }
    if (arg == "-khad" || arg == "--k-cache-hadamard") {
        params.k_cache_hadamard = true;
        return true;
    }
    if (arg == "-vhad" || arg == "--v-cache-hadamard") {
        params.v_cache_hadamard = true;
        return true;
    }
    if (arg == "-smtps" || arg == "-smgs" || arg == "--split-mode-tensor-parallel-scheduling"|| arg == "--split-mode-graph-scheduling") {
        params.split_mode_tensor_parallel_scheduling = true;
        return true;
    }
    if (arg == "-sot" || arg == "--split-output-tensor") {
        if (i + 1 < argc && argv[i + 1][0] != '-') {
            ++i;
            try {
                params.split_output_tensor = std::max(1, std::stoi(argv[i]));
            } catch (...) {
                invalid_param = true;
                return true;
            }
        } else {
            params.split_output_tensor = 1;
        }
        return true;
    }
    if (arg == "-sot-s" || arg == "--split-output-tensor-subset") {
        if (i + 1 < argc && argv[i + 1][0] != '-') {
            ++i;
            try {
                params.split_output_tensor_subset = std::max(1, std::stoi(argv[i]));
            } catch (...) {
                invalid_param = true;
                return true;
            }
        } else {
            params.split_output_tensor_subset = -1; // follow -sot
        }
        return true;
    }
    if (arg == "-soh" || arg == "--output-subset-host") {
        params.output_subset_host = true;
        return true;
    }
    if (arg == "-sas" || arg == "--scheduler-async") {
        params.scheduler_async = true;
        return true;
    }
    if (arg == "-smc" || arg == "--sched-max-copies") {
        CHECK_ARG
        params.sched_max_copies = std::atoi(argv[i]);
        return true;
    }
    if (arg == "-fdn" || arg == "--fused-delta-net") {
        CHECK_ARG
        fprintf(stderr, "=================== %s has been deprecated\n", arg.c_str());
        return true;
    }
    if (arg == "-smf16" || arg == "--split-mode-f16") {
        params.reduce_type = "f16";
        //params.split_mode_f16 = true;
        return true;
    }
    if (arg == "-smf32" || arg == "--split-mode-f32") {
        params.reduce_type = "f32";
        //params.split_mode_f16 = false;
        return true;
    }
    if (arg == "-grt" || arg == "--graph-reduce-type") {
        CHECK_ARG
        params.reduce_type = argv[i];
        return true;
    }
    if (arg == "-gap" || arg == "--graph-attn-precision") {
        CHECK_ARG
        params.graph_attn_precision = argv[i];
        return true;
    }
    if (arg == "--numa") {
        CHECK_ARG
        std::string value(argv[i]);
        /**/ if (value == "distribute" || value == "") { params.numa = GGML_NUMA_STRATEGY_DISTRIBUTE; }
        else if (value == "isolate") { params.numa = GGML_NUMA_STRATEGY_ISOLATE; }
        else if (value == "numactl") { params.numa = GGML_NUMA_STRATEGY_NUMACTL; }
#ifdef GGML_NUMA_SHARD
        else if (value == "shard")  { params.numa = GGML_NUMA_STRATEGY_SHARD; }
#endif
        else { invalid_param = true; }
        return true;
    }
    if (arg == "-dev" || arg == "--device") {
        CHECK_ARG
        std::string value(argv[i]);
        params.devices = parse_device_list(value);
        return true;
    }
    if (arg == "-devd" || arg == "--device-draft") {
        CHECK_ARG
        std::string value(argv[i]);
        params.speculative.devices = parse_device_list(value);
        return true;
    }
    if (arg == "--kv-devices") {
        CHECK_ARG
        std::string value(argv[i]);
        params.kv_devices = parse_device_list(value);
        return true;
    }
    if (arg == "-v" || arg == "--verbose") {
        params.verbosity = 1;
        return true;
    }
    if (arg == "--verbosity") {
        CHECK_ARG
        params.verbosity = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--verbose-prompt") {
        params.verbose_prompt = true;
        return true;
    }
    if (arg == "--no-display-prompt") {
        params.display_prompt = false;
        return true;
    }
    if (arg == "-r" || arg == "--reverse-prompt") {
        CHECK_ARG
        params.antiprompt.emplace_back(argv[i]);
        return true;
    }
    if (arg == "--banned-string-file") {
        CHECK_ARG
        std::string files = read_file(std::string(argv[i]));
        std::vector<std::string> ban_strings=string_split(files, "\n");
        std::vector<std::string> ban_phrases;
        for (auto& str : ban_strings) {
            std::erase(str, '"');
            if (!str.empty()) {
                ban_phrases.push_back(str);
            }
        }
        params.ban_phrases = ban_phrases;
        return true;
    }
    if (arg == "--banned-n") {
        CHECK_ARG
        params.banned_n = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--allowlist-unicode-rule") {
        CHECK_ARG
        if (params.allow_rules.size() == 0) {
            params.allow_rules.push_back({});
        }
        // multiple rules can be given in a single argument, separated by ';'
        for (const auto& subarg : string_split(std::string(argv[i]), ';')) {
            if (!subarg.empty()) {
                for (auto& rule : argparse_allowlist_unicode_rules(subarg)) {
                    params.allow_rules.back().push_back(rule);
                }
            }
        }
        return true;
    }
    if (arg == "--disallowlist-unicode-rule") {
        CHECK_ARG
        // multiple rules can be given in a single argument, separated by ';'
        for (const auto& subarg : string_split(std::string(argv[i]), ';')) {
            if (!subarg.empty()) {
                for (auto& rule : argparse_allowlist_unicode_rules(subarg)) {
                    params.disallow_rules.push_back(rule);
                }
            }
        }
        return true;
    }
    if (arg == "--allowlist-pieces") {
        CHECK_ARG
        params.allow_pieces.push_back(argv[i]);
        return true;
    }
    if (arg == "--disallowlist-pieces") {
        CHECK_ARG
        params.disallow_pieces.push_back(argv[i]);
        return true;
    }
    if (arg == "--disallowlist-em-dash") {
        params.disallow_emdash = true;
        return true;
    }
    if (arg == "--allowlist-subset") {
        params.allow_subset = true;
        return true;
    }
    if (arg == "--allowlist-keyword") {
        CHECK_ARG
        params.allow_kws.push_back(argv[i]);
        params.allow_rules.push_back({});
        return true;
    }
    if (arg == "--allowlist-keyword-delay") {
        CHECK_ARG
        params.allow_kw_delay = std::stoul(argv[i]);
        return true;
    }
    if (arg == "--expiring-logit-bias-file") {
        CHECK_ARG
        std::string content = read_file(argv[i]);
        argparse_expiring_logit_bias(content, sparams);
        return true;
    }
    if (arg == "-ld" || arg == "--logdir") {
        CHECK_ARG
        params.logdir = argv[i];

        if (params.logdir.back() != DIRECTORY_SEPARATOR) {
            params.logdir += DIRECTORY_SEPARATOR;
        }
        return true;
    }
    if (arg == "-lcs" || arg == "--lookup-cache-static") {
        CHECK_ARG
        params.lookup_cache_static = argv[i];
        return true;
    }
    if (arg == "-lcd" || arg == "--lookup-cache-dynamic") {
        CHECK_ARG
        params.lookup_cache_dynamic = argv[i];
        return true;
    }
    if (arg == "--save-all-logits" || arg == "--kl-divergence-base") {
        CHECK_ARG
        params.logits_file = argv[i];
        return true;
    }
    if (arg == "--perplexity" || arg == "--all-logits") {
        params.logits_all = true;
        return true;
    }
    if (arg == "--ppl-stride") {
        CHECK_ARG
        params.ppl_stride = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--ppl-output-type") {
        CHECK_ARG
        params.ppl_output_type = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ppl-run" || arg == "--ppl-run-params") {
        CHECK_ARG
        params.ppl_run_params.push_back(argv[i]);
        return true;
    }
    if (arg == "-ptc" || arg == "--print-token-count") {
        CHECK_ARG
        params.n_print = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--check-tensors") {
        params.check_tensors = true;
        return true;
    }
    if (arg == "--hellaswag") {
        params.hellaswag = true;
        return true;
    }
    if (arg == "--hellaswag-tasks") {
        CHECK_ARG
        params.hellaswag_tasks = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--winogrande") {
        params.winogrande = true;
        return true;
    }
    if (arg == "--winogrande-tasks") {
        CHECK_ARG
        params.winogrande_tasks = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--multiple-choice") {
        params.multiple_choice = true;
        return true;
    }
    if (arg == "--multiple-choice-tasks") {
        CHECK_ARG
        params.multiple_choice_tasks = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--kl-divergence") {
        params.kl_divergence = true;
        return true;
    }
    if (arg == "--ignore-eos") {
        params.ignore_eos = true;
        return true;
    }
    if (arg == "--penalize-nl") {
        sparams.penalize_nl = true;
        return true;
    }
    if (arg == "-nsaq" || arg == "--no-space-after-quote") {
        sparams.no_space_after_quote = true;
        return true;
    }
    if (arg == "-bsaq" || arg == "--boost-space-after-quote") {
        CHECK_ARG
        sparams.boost_space_after_quote = std::stof(argv[i]);
        return true;
    }
    if (arg == "-bes" || arg == "--break-endless-sentences") {
        CHECK_ARG
        sparams.break_endless_sentences = std::stof(argv[i]);
        return true;
    }
    if (arg == "-as-c" || arg == "--antislop-coding") {
        if (i + 1 < argc && argv[i + 1][0] != '-') {
            ++i;
            try {
                sparams.antislop_coding = std::stof(argv[i]);
            } catch (...) {
                invalid_param = true;
                return true;
            }
        } else {
            sparams.antislop_coding = 2.0f; // default reduction when no value is given
        }
        return true;
    }
    if (arg == "-l" || arg == "--logit-bias") {
        CHECK_ARG
        std::stringstream ss(argv[i]);
        llama_token key;
        char sign;
        std::string value_str;
        try {
            if (ss >> key && ss >> sign && std::getline(ss, value_str) && (sign == '+' || sign == '-')) {
                sparams.logit_bias[key] = std::stof(value_str) * ((sign == '-') ? -1.0f : 1.0f);
            }
            else {
                throw std::exception();
            }
        }
        catch (const std::exception&) {
            invalid_param = true;
            return true;
        }
        return true;
    }
    if (arg == "-h" || arg == "--help" || arg == "--usage"  ) {
        params.usage = true;
        return true;
    }
    if (arg == "--version") {
        fprintf(stderr, "version: %d (%s)\n", LLAMA_BUILD_NUMBER, LLAMA_COMMIT);
        fprintf(stderr, "built with %s for %s\n", LLAMA_COMPILER, LLAMA_BUILD_TARGET);
        exit(0);
    }
    if (arg == "-dr" || arg == "--dry-run") {
        params.dry_run = true;
        return true;
    }
    if (arg == "-iu" || arg == "--ignore-unknown") {
        params.ignore_unknown = true;
        return true;
    }
    if (arg == "--in-prefix-bos") {
        params.input_prefix_bos = true;
        params.enable_chat_template = false;
        return true;
    }
    if (arg == "--in-prefix") {
        CHECK_ARG
        params.input_prefix = argv[i];
        params.enable_chat_template = false;
        return true;
    }
    if (arg == "--in-suffix") {
        CHECK_ARG
        params.input_suffix = argv[i];
        params.enable_chat_template = false;
        return true;
    }
    if (arg == "--spm-infill") {
        params.spm_infill = true;
        return true;
    }
    if (arg == "--grammar") {
        CHECK_ARG
            sparams.grammar = { COMMON_GRAMMAR_TYPE_USER, argv[i] };
        return true;
    }
    if (arg == "--grammar-file") {
        CHECK_ARG
        std::ifstream file(argv[i]);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        sparams.grammar = {COMMON_GRAMMAR_TYPE_USER, read_file(argv[i])};
        return true;
    }
    if (arg == "-j" || arg == "--json-schema") {
        CHECK_ARG
        sparams.grammar = { COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT,  json_schema_to_grammar(json::parse(argv[i]))};
        return true;
    }

    if (arg == "-op" || arg == "--offload-policy") {
        CHECK_ARG
        auto p = string_split_pairs<int,int>(argv[i], ',');
        if (p.empty()) {
            fprintf(stderr, "error: Invalid offload policy argument: %s\n", argv[i]);
            invalid_param = true;
        } else {
            params.offload_policy.insert(params.offload_policy.end(), p.begin(), p.end());
        }
        return true;
    }
    if (arg == "-no-ooae" || arg == "--no-offload-only-active-experts") {
        params.only_active_exps = false;
        return true;
    }
    if (arg == "--host") {
        CHECK_ARG
        params.hostname = argv[i];
        return true;
    }
    if (arg == "--port") {
        CHECK_ARG
        params.port = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--send-done") {
        params.send_done = true;
        return true;
    }
    if (arg == "--path") {
        CHECK_ARG
        params.public_path = argv[i];
        return true;
    }
    if (arg == "--webui") {
        CHECK_ARG
        params.webui = common_webui_from_name(std::string(argv[i]));
        return true;
    }
    if (arg == "--webui-mcp-proxy" || arg == "--ui-mcp-proxy") {
        params.webui_mcp_proxy = true;
        return true;
    }
    if (arg == "--api-key") {
        CHECK_ARG
        params.api_keys.push_back(argv[i]);
        return true;
    }
    if (arg == "--api-key-file") {
        CHECK_ARG
        std::ifstream key_file(argv[i]);
        if (!key_file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        std::string key;
        while (std::getline(key_file, key)) {
            if (!key.empty()) {
                params.api_keys.push_back(key);
            }
        }
        key_file.close();
        return true;
    }
    if (arg == "--ssl-key-file") {
        CHECK_ARG
        params.ssl_file_key = argv[i];
        return true;
    }
    if (arg == "--ssl-cert-file") {
        CHECK_ARG
        params.ssl_file_cert = argv[i];
        return true;
    }
    if (arg == "-to" || arg == "--timeout") {
        CHECK_ARG
        params.timeout_read  = std::stoi(argv[i]);
        params.timeout_write = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--threads-http") {
        CHECK_ARG
        params.n_threads_http = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-spf" || arg == "--system-prompt-file") {
        CHECK_ARG
        std::ifstream file(argv[i]);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        std::string system_prompt;
        std::copy(
                std::istreambuf_iterator<char>(file),
                std::istreambuf_iterator<char>(),
                std::back_inserter(system_prompt)
                );
        params.system_prompt = system_prompt;
        return true;
    }
    if (arg == "--log-format") {
        CHECK_ARG
        if (std::strcmp(argv[i], "json") == 0) {
            params.log_json = true;
        } else if (std::strcmp(argv[i], "text") == 0) {
            params.log_json = false;
        } else {
            invalid_param = true;
            return true;
        }
        return true;
    }
    if (arg == "--no-slots") {
        params.endpoint_slots = false;
        return true;
    }
    if (arg == "--metrics") {
        params.endpoint_metrics = true;
        return true;
    }
    if (arg == "--memory") {
        params.endpoint_memory = true;
        return true;
    }
    if (arg == "--slot-save-path") {
        CHECK_ARG
        params.slot_save_path = argv[i];
        // if doesn't end with DIRECTORY_SEPARATOR, add it
        if (!params.slot_save_path.empty() && params.slot_save_path[params.slot_save_path.size() - 1] != DIRECTORY_SEPARATOR) {
            params.slot_save_path += DIRECTORY_SEPARATOR;
        }
        return true;
    }
    if (arg == "-rea-t" || arg == "--reasoning-tokens") {
        CHECK_ARG
        params.think_tokens = thinking_tokens_from_string(std::string(argv[i]));
        return true;
    }
    if (arg == "-rea-b" || arg == "--reasoning-budget") {
        CHECK_ARG
        params.reasoning_budget = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--sql-save-file") {
        CHECK_ARG
        params.sql_save_file = argv[i];
        return true;
    }
    if (arg == "--sqlite-zstd-ext-file") {
        CHECK_ARG
        params.sqlite_zstd_ext_file = argv[i];
        return true;
    }
    if (arg == "-ct" || arg == "--chat-template") {
        CHECK_ARG
        if (!common_chat_verify_template(argv[i], true)) {
            fprintf(stderr, "error: the supplied chat template is not supported: %s\n", argv[i]);
            fprintf(stderr, "note: llama.cpp does not use jinja parser, we only support commonly used templates\n");
            invalid_param = true;
            return true;
        }
        params.chat_template = argv[i];
        return true;
    }
    if (arg == "-ct-f" || arg == "--chat-template-file") {
        CHECK_ARG
        std::string chat_template = read_file(std::string(argv[i]));
        if (!common_chat_verify_template(chat_template, true)) {
            fprintf(stderr, "error: the supplied chat template is not supported: %s\n", argv[i]);
            invalid_param = true;
            return true;
        }
        params.chat_template = chat_template;
        return true;
    }
    if (arg == "--jinja") {
        params.use_jinja = true;
        return true;
    }
    if (arg == "--peg") {
        return true;
    }
    if (arg == "-ct-kwargs" || arg == "--chat-template-kwargs") {
        CHECK_ARG
        std::string value = argv[i];
        auto parsed = json::parse(value);
        for (const auto& item : parsed.items()) {
            if (item.key() == "enable_thinking") {
                LOG_WRN("Setting 'enable_thinking' via --chat-template-kwargs is deprecated. "
                    "Use --reasoning on / --reasoning off instead.\n");
            }
            params.default_template_kwargs[item.key()] = item.value().dump();
        }
        return true;
    }
    if (arg == "-rea-f" || arg == "--reasoning-format") {
        CHECK_ARG
        std::string value = argv[i];
        params.reasoning_format = common_reasoning_format_from_name(value);
        return true;
    }
    if (arg == "-rea" || arg == "--reasoning") {
        CHECK_ARG
        std::string value = argv[i];
        if (is_truthy(value)) {
            params.enable_reasoning = 1;
            params.default_template_kwargs["enable_thinking"] = "true";
        } else if (is_falsey(value)) {
            params.enable_reasoning = 0;
            params.default_template_kwargs["enable_thinking"] = "false";
        } else if (is_autoy(value)) {
            params.enable_reasoning = -1;
        } else {
            throw std::invalid_argument(
                string_format("error: unknown value for --reasoning: '%s'\n", value.c_str()));
        }
        return true;
    }
    if (arg == "-rea-e" || arg == "--reasoning-effort") {
        CHECK_ARG
        params.reasoning_effort = argv[i];
        // Keep templates on the same level as model steering.
        if (params.reasoning_effort != "default") {
            params.default_template_kwargs["reasoning_effort"] = json(params.reasoning_effort).dump();
        } else {
            params.reasoning_effort.clear();
        }
        return true;
    }
    if (arg == "-rea-bm" || arg == "--reasoning-budget-message") {
        CHECK_ARG
        std::string value = argv[i];
        params.reasoning_budget_message = value;
        return true;
    }
    if (arg == "--skip-chat-parsing") {
        params.force_pure_content_parser = true;
        return true;
    }
    if (arg == "--no-prefill-assistant") {
        params.prefill_assistant = false;
        return true;
    }
    if (arg == "-ptcall" || arg == "--parallel-tool-calls") {
        params.parallel_tool_calls = true;
        return true;
    }
    if (arg == "-sps" || arg == "--slot-prompt-similarity") {
        CHECK_ARG
        params.slot_prompt_similarity = std::stof(argv[i]);
        return true;
    }
    if (arg == "-pps") {
        params.is_pp_shared = true;
        return true;
    }
    if (arg == "-npp") {
        CHECK_ARG
        auto p = string_split<int>(argv[i], split_delim);
        params.n_pp.insert(params.n_pp.end(), p.begin(), p.end());
        return true;
    }
    if (arg == "-ntg") {
        CHECK_ARG
        auto p = string_split<int>(argv[i], split_delim);
        params.n_tg.insert(params.n_tg.end(), p.begin(), p.end());
        return true;
    }
    if (arg == "-npl") {
        CHECK_ARG
        auto p = string_split<int>(argv[i], split_delim);
        params.n_pl.insert(params.n_pl.end(), p.begin(), p.end());
        return true;
    }
    if (arg == "--context-file") {
        CHECK_ARG
        std::ifstream file(argv[i], std::ios::binary);
        if (!file) {
            fprintf(stderr, "error: failed to open file '%s'\n", argv[i]);
            invalid_param = true;
            return true;
        }
        params.context_files.push_back(argv[i]);
        return true;
    }
    if (arg == "--chunk-size") {
        CHECK_ARG
        params.chunk_size = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--chunk-separator") {
        CHECK_ARG
        params.chunk_separator = argv[i];
        return true;
    }
    if (arg == "--junk") {
        CHECK_ARG
        params.n_junk = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--no-context-shift") {
        params.ctx_shift = false;
        return true;
    }
    if (arg == "--context-shift") {
        CHECK_ARG
        std::string next_arg{ argv[i] };
        for (auto& c : next_arg) c = std::tolower(c);
        if (next_arg == "auto" || next_arg == "1" || next_arg == "on") {
            params.ctx_shift = true;
        }
        else if (next_arg == "off" || next_arg == "0") {
            params.ctx_shift = false;
        }
        else {
            invalid_param = true;
        }
        return true;
    }
    if (arg == "-ctx-ckpt" || arg == "--ctx-checkpoints") {
        CHECK_ARG
        params.ctx_checkpoints_n = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ctx-ckpt-i" || arg == "--ctx-checkpoints-interval") {
        CHECK_ARG
        params.ctx_checkpoints_interval = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ctx-ckpt-t" || arg == "--ctx-checkpoints-tolerance") {
        CHECK_ARG
        params.ctx_checkpoints_tolerance = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ctx-ckpt-spill-dir" || arg == "--ctx-ckpt-spill-dir" || arg == "--ctx-checkpoints-spill-dir") {
        CHECK_ARG
        params.ctx_checkpoint_spill_dir = argv[i];
        return true;
    }
    if (arg == "-ctx-ckpt-live-n" || arg == "--ctx-ckpt-live-n" || arg == "--ctx-checkpoints-live-n") {
        CHECK_ARG
        params.ctx_checkpoint_ram_live = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ctx-ckpt-e" || arg == "--ctx-checkpoints-eviction") {
        CHECK_ARG
        params.ctx_checkpoint_eviction= common_checkpoint_eviction_from_name(std::string(argv[i]));
        return true;
    }
    if (arg == "-ctx-ckpt-ig" || arg == "--ctx-checkpoints-interval-gating") {
        params.ctx_checkpoints_interval_gating = true;
        return true;
    }
    if (arg == "-ctx-ckpt-mi" || arg == "--ctx-checkpoints-minimal-interval") {
        CHECK_ARG
        params.ctx_checkpoints_minimal_interval = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-ctx-ckpt-ip" || arg == "--ctx-checkpoints-interval-progressive") {
        params.ctx_checkpoints_interval_progressive = true;
        return true;
    }
    if (arg == "-ctx-ckpt-type" || arg == "--ctx-checkpoints-type") {
        CHECK_ARG
        params.ctx_checkpoint_type = argv[i];
        return true;
    }
    if (arg == "-cram" || arg == "--cache-ram") {
        CHECK_ARG
        params.cache_ram_mib = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-crs" || arg == "--cache-ram-similarity") {
        CHECK_ARG
        params.cache_ram_similarity = std::stof(argv[i]);
        return true;
    }
    if (arg == "-cram-n-min" || arg == "--cache-ram-n-min") {
        CHECK_ARG
        params.cache_ram_n_min = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-eus" || arg == "--expert-usage-stats") {
        params.expert_usage_stats = true;
        return true;
    }
    if (arg == "--pos") {
        CHECK_ARG
        params.i_pos = std::stoi(argv[i]);
        return true;
    }
    if (arg == "-o" || arg == "--output" || arg == "--output-file") {
        CHECK_ARG
        params.out_file = argv[i];
        params.cvector_outfile = argv[i];
        params.lora_outfile = argv[i];
        return true;
    }
    if (arg == "--output-draft" || arg == "--draft-output" || arg == "--draft-output-file") {
        CHECK_ARG
        params.out_file_draft = argv[i];
        return true;
    }
    if (arg == "-ofreq" || arg == "--output-frequency") {
        CHECK_ARG
        params.n_out_freq = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--save-frequency") {
        CHECK_ARG
        params.n_save_freq = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--process-output") {
        params.process_output = true;
        return true;
    }
    if (arg == "--output-tensor-name") {
        if (++i >= argc) {
            invalid_param = true;
            return true;
        }
        params.output_tensor_name = argv[i];
        return true;
    }
    if (arg == "--no-ppl") {
        params.compute_ppl = false;
        return true;
    }
    if (arg == "--chunk" || arg == "--from-chunk") {
        CHECK_ARG
        params.i_chunk = std::stoi(argv[i]);
        return true;
    }
    // cvector params
    if (arg == "--positive-file") {
        CHECK_ARG
        params.cvector_positive_file = argv[i];
        return true;
    }
    if (arg == "--negative-file") {
        CHECK_ARG
        params.cvector_negative_file = argv[i];
        return true;
    }
    if (arg == "--pca-batch") {
        CHECK_ARG
        params.n_pca_batch = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--pca-iter") {
        CHECK_ARG
        params.n_pca_iterations = std::stoi(argv[i]);
        return true;
    }
    if (arg == "--method") {
        CHECK_ARG
        std::string value(argv[i]);
        /**/ if (value == "pca") { params.cvector_dimre_method = DIMRE_METHOD_PCA; }
        else if (value == "mean") { params.cvector_dimre_method = DIMRE_METHOD_MEAN; }
        else { invalid_param = true; }
        return true;
    }
    if (arg == "-nw" || arg == "--no-warmup") {
        params.warmup = false;
        return true;
    }
    if (arg == "-tp" || arg == "--threadpool") {
        params.threadpool = true;
        return true;
    }
    if (arg == "--tpool") {
        // Optional batch threshold: bare --tpool pools batches >= 32
        // (gbtt default territory); --tpool 1 pools everywhere (equiv -tp).
        params.tpool_threshold = 32;
        if (i+1 < argc && argv[i+1] != nullptr && isdigit(argv[i+1][0])) params.tpool_threshold = atoi(argv[++i]);
        return true;
    }
    if (arg == "-wb" || arg == "--warmup-batch") {
        params.batch_warmup = true;
        return true;
    }
    if (arg == "--output-format") {
        CHECK_ARG
        std::string value(argv[i]);
        /**/ if (value == "jsonl") { params.sweep_bench_output_jsonl = true; }
        else if (value == "md" || value == "table") { params.sweep_bench_output_jsonl = false; }
        else { invalid_param = true; }
        return true;
    }
    if (arg == "--minilog") {
        params.minilog = true;
        return true;
    }
    if (arg == "--dumplog") {
        params.dumplog = true;
        return true;
    }

#ifndef LOG_DISABLE_LOGS
    // Parse args for logging parameters
    if (log_param_single_parse(argv[i])) {
        // Do nothing, log_param_single_parse automatically does it's thing
        //  and returns if a match was found and parsed.
        return true;
    }
    if (log_param_pair_parse( /*check_but_dont_parse*/ true, argv[i])) {
        // We have a matching known parameter requiring an argument,
        //  now we need to check if there is anything after this argv
        //  and flag invalid_param or parse it.
        CHECK_ARG
        if (!log_param_pair_parse( /*check_but_dont_parse*/ false, argv[i - 1], argv[i])) {
            invalid_param = true;
            return true;
        }
        return true;
    }
    // End of Parse args for logging parameters
#endif // LOG_DISABLE_LOGS

    return false;
}

#ifdef __GNUC__
#ifdef __MINGW32__
#define LLAMA_COMMON_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#define LLAMA_COMMON_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif
#else
#define LLAMA_COMMON_ATTRIBUTE_FORMAT(...)
#endif

void gpt_params_print_usage(int /*argc*/, char ** argv, const gpt_params & params) {
    const common_params_sampling & sparams = params.sparams;

    std::string sampler_type_chars;
    std::string sampler_type_names;
    for (const auto sampler_type : sparams.samplers_sequence) {
        sampler_type_chars += static_cast<char>(sampler_type);
        sampler_type_names += llama_sampling_type_to_str(sampler_type) + ";";
    }
    sampler_type_names.pop_back();

    struct option_info {
        LLAMA_COMMON_ATTRIBUTE_FORMAT(4, 5)
        option_info(const std::string & tags, const char * args, const char * desc, ...) : tags(tags), args(args), desc(desc) {
            va_list args_list;
            va_start(args_list, desc);
            char buffer[1024];
            vsnprintf(buffer, sizeof(buffer), desc, args_list);
            va_end(args_list);
            this->desc = buffer;
        }

        option_info(const std::string & grp) : grp(grp) {}

        std::string tags;
        std::string args;
        std::string desc;
        std::string grp;
    };

    std::vector<option_info> options;

    // TODO: filter by tags

    options.push_back({ "general" });
    options.push_back({ "*",           "-h,    --help, --usage",        "print usage and exit" });
    options.push_back({ "*",           "       --version",              "show version and build info" });
    options.push_back({ "*",           "-v,    --verbose",              "print verbose information" });
    options.push_back({ "*",           "       --minilog",              "print important information" });
    options.push_back({ "*",           "       --dumplog",              "dump prompt/logs to stderr" });
    options.push_back({ "*",           "       --verbosity N",          "set specific verbosity level (default: %d)", params.verbosity });
    options.push_back({ "*",           "       --verbose-prompt",       "print a verbose prompt before generation (default: %s)", params.verbose_prompt ? "true" : "false" });
    options.push_back({ "*",           "-dr,   --dry-run",       "skip loading tensors in the files"});
    options.push_back({ "*",           "       --no-display-prompt",    "don't print prompt at generation (default: %s)", !params.display_prompt ? "true" : "false" });
    options.push_back({ "*",           "-co,   --color",                "colorize output to distinguish prompt and user input from generations (default: %s)", params.use_color ? "true" : "false" });
    options.push_back({ "*",           "-s,    --seed SEED",            "RNG seed (default: %d, use random seed for < 0)", params.seed });
    options.push_back({ "*",           "-t,    --threads N",            "number of threads to use during generation (default: %d)", params.n_threads });
    options.push_back({ "*",           "-tb,   --threads-batch N",      "number of threads to use during batch and prompt processing (default: same as --threads)" });
    options.push_back({ "multi-modality", "-tm,   --threads-mtmd N",    "number of threads to use during multimodal image processing (default: same as --threads-batch)" });
    options.push_back({ "*",           "-gbtt, --ggml-batch-thread-threshold EXPR",
                                                                        "OpenMP barrier threshold: \">N\", \"<N\", \">=N\", \"<=N\", \"==N\" (default: %s)", params.ggml_batch_thread_thresh.c_str() });
    options.push_back({ "*",           "       --omp-wait-policy VAL",    "OMP_WAIT_POLICY: ACTIVE | PASSIVE (default: PASSIVE, biggest TG/PP barrier knob)" });
    options.push_back({ "*",           "       --omp-proc-bind VAL",      "OMP_PROC_BIND: false | true | master | close | spread (empty = untouched)" });
    options.push_back({ "*",           "       --omp-places VAL",         "OMP_PLACES: e.g. cores | threads | sockets (empty = untouched)" });
    options.push_back({ "*",           "       --omp-dynamic VAL",        "OMP_DYNAMIC: TRUE | FALSE (empty = untouched)" });
    options.push_back({ "*",           "       --omp-schedule VAL",       "OMP_SCHEDULE: e.g. static | dynamic,64 | guided | auto (empty = untouched)" });
    options.push_back({ "*",           "       --omp-thread-limit N",     "OMP_THREAD_LIMIT (empty = untouched)" });
    options.push_back({ "*",           "       --omp-max-active-levels N", "OMP_MAX_ACTIVE_LEVELS, e.g. 1 (ggml uses no nesting; caps nested parallel regions from libs)" });
    options.push_back({ "*",           "       --omp-stacksize VAL",      "OMP_STACKSIZE: e.g. 8M (empty = untouched)" });
    options.push_back({ "*",           "       --omp-blocktime MS",       "KMP_BLOCKTIME in ms, spin-before-sleep for libomp/libiomp (default: 200, unset behaves like 0 and tanks TG)" });
    options.push_back({ "*",           "       --omp-affinity VAL",       "KMP_AFFINITY string, e.g. granularity=fine,compact,1,0 (empty = untouched)" });
    options.push_back({ "*",           "       --omp VAR=VAL",            "generic OMP/KMP/GOMP passthrough, repeatable, applied last (e.g. --omp KMP_BLOCKTIME=0)" });
    options.push_back({ "*",           "       --omp-display-env",        "set OMP_DISPLAY_ENV/AFFINITY=TRUE for runtime diagnostics" });
    options.push_back({ "*",           "       --ggml-sched-debug",       "set GGML_SCHED_DEBUG=1 (scheduler debug trace; --no-ggml-sched-debug removes it)" });
    options.push_back({ "*",           "       --ggml-moe-prefetch-ahead N", "GGML_MOE_PREFETCH_AHEAD: splits prefetched ahead for MoE (ggml default 3)" });
    options.push_back({ "*",           "       --ggml-moe-prefetch-debug", "set GGML_MOE_PREFETCH_DEBUG=1 (--no-ggml-moe-prefetch-debug removes it)" });
    options.push_back({ "*",           "       --ggml-hybrid 0|1",        "GGML_HYBRID: 0 disables hybrid P/E-core detection (e.g. with Process Lasso)" });
    options.push_back({ "*",           "       --ggml-env VAR=VAL",       "generic GGML_* passthrough, repeatable, applied last (e.g. --ggml-env GGML_HYBRID=0)" });
    options.push_back({ "*",           "       --cuda-device-order VAL",  "CUDA_DEVICE_ORDER: FASTEST_FIRST | PCI_BUS_ID (ggml defaults to PCI_BUS_ID on Windows)" });
    options.push_back({ "*",           "       --cuda-visible-devices LIST", "CUDA_VISIBLE_DEVICES: e.g. 0,1 (which GPUs the CUDA runtime enumerates)" });
    options.push_back({ "*",           "       --cuda-pinned-cap-gib N",  "GGML_CUDA_PINNED_CAP_GIB: WDDM pinned-memory cap in GiB (requests beyond fall back to pageable)" });
    options.push_back({ "*",           "       --cuda-host-chunk-gib N",  "GGML_CUDA_HOST_CHUNK_GIB: split host weight buffers into N-GiB pinnable pieces" });
    options.push_back({ "*",           "       --cuda-enable-unified-memory", "set GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 (cudaMallocManaged; --no-... removes it)" });
    options.push_back({ "*",           "       --cuda-no-pinned",         "set GGML_CUDA_NO_PINNED=1 (disable pinned host memory; --no-cuda-no-pinned removes it)" });
    options.push_back({ "*",           "       --cuda-no-pinned-weights", "set GGML_CUDA_NO_PINNED_WEIGHTS=1 (mmap weights, keep staging pinned; --no-... removes it)" });
    options.push_back({ "*",           "       --cuda-host-malloc-thp",   "set GGML_CUDA_HOST_MALLOC_THP=1 (Linux hugepages for pinned allocs; --no-... removes it)" });
    options.push_back({ "*",           "       --cuda-disable-graphs",    "set GGML_CUDA_DISABLE_GRAPHS=1 (disable CUDA graphs; --no-... removes it)" });
    options.push_back({ "*",           "       --cuda-register-host",     "set GGML_CUDA_REGISTER_HOST=1 (cudaHostRegister path; --no-... removes it)" });
    options.push_back({ "speculative", "-td,   --threads-draft N",      "number of threads to use during generation (default: same as --threads)" });
    options.push_back({ "speculative", "-tbd,  --threads-batch-draft N",
                                                                        "number of threads to use during batch and prompt processing (default: same as --threads-draft)" });
    options.push_back({ "speculative", "-ps,   --p-split N",            "speculative decoding split probability (default: %.1f)", (double)params.p_split });
    options.push_back({ "speculative", "       --spec-replace TARGET DRAFT","replace TARGET token with DRAFT token in speculative decoding" });
    options.push_back({ "*",           "-lcs,  --lookup-cache-static FNAME",
                                                                        "path to static lookup cache to use for lookup decoding (not updated by generation)" });
    options.push_back({ "*",           "-lcd,  --lookup-cache-dynamic FNAME",
                                                                        "path to dynamic lookup cache to use for lookup decoding (updated by generation)" });

    options.push_back({ "*",           "-c N,  --ctx-size N",           "size of the prompt context (default: %d, 0 = loaded from model)", params.n_ctx });
    options.push_back({ "*",           "-cd N, --ctx-size-draft N",     "size of the prompt context for the draft model (default: %d, 0 = inherits target context for DFlash/DSpark, otherwise loaded from model)", params.speculative.n_ctx });

    options.push_back({ "*",           "-ctx-ckpt N,             --ctx-checkpoints N",           "max number of context checkpoints to create per slot (default: %d)",params.ctx_checkpoints_n});
    options.push_back({ "*",           "-ctx-ckpt-spill-dir DIR, --ctx-checkpoints-spill-dir DIR",           "spill evicted checkpoints to DIR (NVMe) instead of dropping them; empty disables"});
    options.push_back({ "*",           "-ctx-ckpt-live-n N,      --ctx-checkpoints-live-n N",           "max checkpoints with resident data when spill is on (default: %d)",params.ctx_checkpoint_ram_live});
    options.push_back({ "*",           "-ctx-ckpt-i N,           --ctx-checkpoints-interval N",  "minimum number of tokens between each context checkpoint.  (default: %d, <=0 disable)",params.ctx_checkpoints_interval});
    options.push_back({ "*",           "-ctx-ckpt-t N,           --ctx-checkpoints-tolerance N", "the number of tokens before the full prompt to create the checkpoint.  (default: %d, <=0 disable)",params.ctx_checkpoints_tolerance});
    options.push_back({ "*",           "-ctx-ckpt-e NAME,        --ctx-checkpoints-eviction NAME", "Eviction strategy for checkpoint. Accepts fifo, variance, lcp, streamlined and auto. Auto selects lcp. Variance preserves coverage and maintains uniform interval. lcp pins the longest common prefix root(s) and protects prompt_end checkpoints. Streamlined evicts the checkpoint in the tightest cluster. With fewer than 2 checkpoints lcp runs as variance.  (default: lcp)" });
    options.push_back({ "*",           "-ctx-ckpt-ig,            --ctx-checkpoints-interval-gating", "Gate ALL checkpoint creation paths (PP-end, release, tolerance) through the interval check. Prevents checkpoint bursts from short follow-up tasks. (default: disabled)" });
    options.push_back({ "*",           "-ctx-ckpt-mi N,         --ctx-checkpoints-minimal-interval N", "minimum pos_max gap between consecutive checkpoints. Skips creation if within N of the last one. (default: %d, 0 = disabled)", params.ctx_checkpoints_minimal_interval });
    options.push_back({ "*",           "-ctx-ckpt-ip,           --ctx-checkpoints-interval-progressive",  "enable progressive checkpoint intervals. Requires --ctx-checkpoints N to be a multiple of eight. Intervals per eighth: 50%%, 75%%, 100%%, 100%%, 100%%, 100%%, 125%%, 150%%." });
    options.push_back({ "*",           "-ctx-ckpt-type TYPE,     --ctx-checkpoints-type TYPE", "storage type for the recurrent checkpoint state: f32, bf16, f16 or q8_0 (default: %s)", params.ctx_checkpoint_type.c_str() });
    options.push_back({ "*",           "-cram, --cache-ram N",          "set the maximum cache size in MiB (default: %d, -1 - no limit, 0 - disable)",params.cache_ram_mib });
    options.push_back({ "*",           "-crs,  --cache-ram-similarity N",           "minimum fraction of a cached entry that must match the new prompt for that entry to be reusable; lcp eviction also reuses an entry with a checkpoint inside the shared part (default: %.2f).",params.cache_ram_similarity });
    options.push_back({ "*",           "-cram-n-min N, --cache-ram-n-min N",           "minimum number of the cached tokens that triggers prompt cache (default: %d).", params.cache_ram_n_min });
    options.push_back({ "*",           "-eus, --expert-usage-stats",       "log a descending MoE expert usage ranking after PP_OK and TG_STOP (reads the ffn_moe_topk tensors back to the host, slower; use --parallel 1 for per-request stats)" });
    options.push_back({ "*",           "-n,    --predict N",            "number of tokens to predict (default: %d, -1 = infinity, -2 = until context filled)", params.n_predict });
    options.push_back({ "*",           "-tgsl, --token-generation-speed-limit N", "limit token generation speed to N tokens per second (approx, 0.25s quantum, 0 = disabled, default: %.1f)", (double)params.token_generation_speed_limit });
    options.push_back({ "*",           "-b,    --batch-size N",         "logical maximum batch size (default: %d)", params.n_batch });
    options.push_back({ "*",           "-ub,   --ubatch-size N",        "physical maximum batch size (default: %d)", params.n_ubatch });
    options.push_back({ "*",           "       --keep N",               "number of tokens to keep from the initial prompt (default: %d, -1 = all)", params.n_keep });
    options.push_back({ "*",           "       --chunks N",             "max number of chunks to process (default: %d, -1 = all)", params.n_chunks });
    options.push_back({ "*", "--fp8-precision (auto|w8a16|w8a8)", "FP8 prefill precision (default: auto = w8a8 if the file declares 8-bit activations or has FP8 input scales, else w8a16). w8a8: dynamic E4M3 activations on CUDA Ada and Blackwell, lower accuracy." });
    options.push_back({ "*", "--nvfp4-precision (auto|w4a4|int8)", "NVFP4 matmul precision on Blackwell (default: auto). w4a4: 4-bit activations, fastest, lower accuracy. int8: 8-bit activations, more accurate. auto: w4a4 when the model has input scales, unless it is marked W4A16 or has imatrix data; older ggml-org/llama.cpp W4A16 conversions may need int8." });
    options.push_back({ "*",           "-no-fa, --no-flash-attn",       "disable Flash Attention (default: %s)", params.flash_attn ? "enabled" : "disabled" });
    options.push_back({ "*",           "-fa, --flash-attn (auto|on|off|0|1)", "set Flash Attention (default: %s)", params.flash_attn ? "on" : "off" });
    options.push_back({ "*",           "-mtmd-fa, --mtmd-flash-attn (auto|on|off|0|1)", "set MTMD Flash Attention (default: %s)", params.mtmd_flash_attn == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : params.mtmd_flash_attn == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" : "auto"});
    options.push_back({ "*",           "-mla,  --mla-use",              "enable MLA (default: %d)", params.mla_attn });
    options.push_back({ "*",           "-dsa,  --dsa",                  "enable sparse attention (GLM-DSA; MiniMax-M3 on the CPU backend; default: %s)", params.dsa ? "enabled" : "disabled" });
    options.push_back({ "*",           "-fidx,  --fused-indexer-topk",  "enable the fused indexer topk op (DSA only; default: %s)", params.fused_idx_topk ? "enabled" : "disabled" });
    options.push_back({ "*",           "-no-fidx, --no-fused-indexer-topk", "disable the fused indexer topk op (DSA only; default: %s)", params.fused_idx_topk ? "enabled" : "disabled" });
    options.push_back({ "*",           "        --swa-compress",         "allocate sliding-window layers at window size instead of n_ctx (default: %s)", params.swa_compress ? "enabled" : "disabled" });
    options.push_back({ "*",           "        --swa-split",            "split the compacted sliding-window cache across devices under split-mode tensor parallel; implies --swa-compress (default: %s)", params.swa_split ? "enabled" : "disabled" });
    options.push_back({ "*",           "-feod, --force-expert-offload-device", "force offload of experts left in RAM to the default layer device (default: %s)", params.feod ? "enabled" : "disabled" });
    options.push_back({ "*",           "-dsv41-r-k N , --dsv41-replay-keep N", "DeepSeek-V4.1 prefill: run the decoder layers on the last N prompt tokens only; requires --swa-compress (default: %d, 0 = off)", params.dsv41_replay_keep });
    options.push_back({ "*",           "-dsv4l-s ,     --dsv4-legacy-state",   "write DeepSeek-V4 state in the legacy full-slice layout, byte-identical to main (default: %d)", params.dsv4_legacy_state });
    options.push_back({ "*",           "-dsatk, --dsa-top-k",           "DSA top-k override; <0 uses the model's configured indexer_top_k (default: %d)", params.dsa_top_k });
    options.push_back({ "*",           "-amb,  --attention-max-batch",  "max batch size for attention computations (default: %d)", params.attn_max_batch});
    options.push_back({ "*",           "-no-fmoe, --no-fused-moe",      "disable fused MoE (default: %s)", params.fused_moe_up_gate ? "enabled" : "disabled" });
    options.push_back({ "*",           "-ger,  --grouped-expert-routing", "enable grouped expert routing (default: %s)", params.grouped_expert_routing ? "enabled" : "disabled" });
    options.push_back({ "*",           "-no-fug, --no-fused-up-gate",   "disable fused up-gate (default: %s)", params.fused_up_gate ? "enabled" : "disabled" });
    options.push_back({ "*",           "-no-mmad, --no-fused-mul-multiadd", "disable fused mul-multi_add (default: %s)", params.fused_mmad ? "enabled" : "disabled" });
    options.push_back({ "*",           "-rcache, --rope-cache",         "enable RoPE cache (default: %s)", params.rope_cache ? "enabled" : "disabled" });
    options.push_back({ "*",           "-gr, --graph-reuse",            "enable graph reuse (default: %s)", params.graph_reuse ? "enabled" : "disabled" });
    options.push_back({ "*",           "-no-gr, --no-graph-reuse",      "disable graph reuse (default: %s)", !params.graph_reuse ? "enabled" : "disabled" });
    options.push_back({ "*",         "-ser,  --smart-expert-reduction", "experts reduction (default: %d,%g)", params.min_experts, params.thresh_experts});
    options.push_back({ "*",         "-mqkv,  --merge-qkv",            "merge Q,K,V (default: %d)", params.merge_qkv});
    options.push_back({ "*",         "-muge,  --merge-up-gate-experts","merge ffn_up/gate_exps (default: %d)", params.merge_up_gate_exps});
    options.push_back({ "*",         "-khad,  --k-cache-hadamard",     "Use Hadamard transform for K-cache (default: %d)", params.k_cache_hadamard});
    options.push_back({ "*",         "-vhad,  --v-cache-hadamard",     "Use Hadamard transform for V-cache (default: %d)", params.v_cache_hadamard});
    options.push_back({ "*",         "-smf16, --split-mode-f16",       "Use f16 for data exchange between GPUs (default: %d)", true});
    options.push_back({ "*",         "-smf32, --split-mode-f32",       "Use f32 for data exchange between GPUs (default: %d)", false});
    options.push_back({ "*",         "-grt, --graph-reduce-type",       "Type for data exchange between GPUs (default: %s)", "f16"});
    options.push_back({ "*",         "-gap, --graph-attn-precision",    "Flash-attn precision under -sm graph (default: %s)", "f16"});
    options.push_back({ "*",         "-smtps, -smgs, --split-mode-tensor-parallel-scheduling, --split-mode-graph-scheduling,", "Force Split Mode Tensor Parallel (Graph) Scheduling (default: %d)", params.split_mode_tensor_parallel_scheduling});
    options.push_back({ "*",         "-sot, --split-output-tensor [N]",  "Force split of the Output Tensor in Split Mode Graph/Attn (no arg=all GPUs, N=top N GPUs by VRAM) (default: %d)", params.split_output_tensor});
    options.push_back({ "*",         "-sot-s, --split-output-tensor-subset [N]", "Split the allowlist output logits subset across the output GPUs (no arg=follow -sot, 1=all output GPUs, N>1=top N output GPUs; requires -sot) (default: %d)", params.split_output_tensor_subset});
    options.push_back({ "*",         "-soh,  --output-subset-host",            "Keep the full output tensor in host memory (CUDA_Host with CUDA, CPU otherwise) and free its GPU buffer once the allowlist output logits subset is set (requires --allowlist-subset) (default: %d)", params.output_subset_host});
    options.push_back({ "*",         "-sas,  --scheduler-async",        "Async evaluation of compute graphs (default: %d)", params.scheduler_async});
    options.push_back({ "*",         "-smc,  --sched-max-copies,",      "Max graph parallel copies (default: %d)", params.sched_max_copies});
    options.push_back({ "*",         "-vq, --validate-quants",          "validate quantized data while loading the model (default: %d)", params.validate_quants});
    options.push_back({ "*",           "-p,    --prompt PROMPT",        "prompt to start generation with\n"
                                                                        "in conversation mode, this will be used as system prompt\n"
                                                                        "(default: '%s')", params.prompt.c_str() });
    options.push_back({ "*",           "-f,    --file FNAME",           "a file containing the prompt (default: none)" });
    options.push_back({ "*",           "       --in-file FNAME",        "an input file (repeat to specify multiple files)" });
    options.push_back({ "*",           "-bf,   --binary-file FNAME",    "binary file containing the prompt (default: none)" });
    options.push_back({ "*",           "-e,    --escape",               "process escapes sequences (\\n, \\r, \\t, \\', \\\", \\\\) (default: %s)", params.escape ? "true" : "false" });
    options.push_back({ "*",           "-ne,   --no-escape",            "do not process escape sequences" });
    options.push_back({ "main",        "-ptc,  --print-token-count N",  "print token count every N tokens (default: %d)", params.n_print });
    options.push_back({ "main",        "-pc FNAME , --prompt-cache FNAME",   "file to cache prompt state for faster startup (default: none)" });
    options.push_back({ "main",        "-pc-all,    --prompt-cache-all",     "if specified, saves user input and generations to cache as well\n"
                                                                        "not supported with --interactive or other interactive options" });
    options.push_back({ "main",        "-pc-ro,     --prompt-cache-ro",      "if specified, uses the prompt cache but does not update it" });
    options.push_back({ "main",        "-r,    --reverse-prompt PROMPT",
                                                                        "halt generation at PROMPT, return control in interactive mode\n"
                                                                        "can be specified more than once for multiple prompts" });
    options.push_back({ "main",        "-sp,   --special",              "special tokens output enabled (default: %s)", params.special ? "true" : "false" });
    options.push_back({ "main",        "-cnv,  --conversation",         "run in conversation mode, does not print special tokens and suffix/prefix\n"
                                                                        "if suffix/prefix are not specified, default chat template will be used\n"
                                                                        "(default: %s)", params.conversation ? "true" : "false" });
    options.push_back({ "main infill", "-i,    --interactive",          "run in interactive mode (default: %s)", params.interactive ? "true" : "false" });
    options.push_back({ "main infill", "-if,   --interactive-first",    "run in interactive mode and wait for input right away (default: %s)", params.interactive_first ? "true" : "false" });
    options.push_back({ "main infill", "-mli,  --multiline-input",      "allows you to write or paste multiple lines without ending each in '\\'" });
    options.push_back({ "main infill", "       --in-prefix-bos",        "prefix BOS to user inputs, preceding the `--in-prefix` string" });
    options.push_back({ "main infill", "       --in-prefix STRING",     "string to prefix user inputs with (default: empty)" });
    options.push_back({ "main infill", "       --in-suffix STRING",     "string to suffix after user inputs with (default: empty)" });
    options.push_back({ "main infill", "       --infill",               "use infill mode" });
    options.push_back({ "main",        "-nw,   --no-warmup",            "skip warming up the model with an empty run" });
    options.push_back({ "server infill",
                                       "       --spm-infill",           "use Suffix/Prefix/Middle pattern for infill (instead of Prefix/Suffix/Middle) as some models prefer this. (default: %s)", params.spm_infill ? "enabled" : "disabled" });

    options.push_back({ "sampling" });
    options.push_back({ "*",           "       --samplers SAMPLERS",    "samplers that will be used for generation in the order, separated by \';\'\n"
                                                                        "(default: %s)", sampler_type_names.c_str() });
    options.push_back({ "*",           "       --sampling-seq SEQUENCE",
                                                                        "simplified sequence for samplers that will be used (default: %s)", sampler_type_chars.c_str() });
    options.push_back({ "*",           "       --ignore-eos",           "ignore end of stream token and continue generating (implies --logit-bias EOS-inf)" });
    options.push_back({ "*",           "       --eos-token-probability N", "scales the probability of the EOS/EOG tokens (default: %.1f, 1.0 = no change, 0.0 = EOG tokens effectively disabled)", (double)sparams.eos_token_probability });
    options.push_back({ "*",           "       --special-eosg-token STR",  "stop generation when STR is found in the generated text (acts like an EOG/EOS token; comma-separated list, e.g. -seosgt '<,[,('; can be repeated)" });
    options.push_back({ "*",           "       --penalize-nl",          "penalize newline tokens (default: %s)", sparams.penalize_nl ? "true" : "false" });
    options.push_back({ "*",           "-nsaq, --no-space-after-quote", "contextual rule: while inside an open \" quote, disallow tokens that begin with a space (e.g. \" You -> \"You)" });
    options.push_back({ "*",         "-bsaq N, --boost-space-after-quote N", "contextual rule: while inside an open \" quote, boost logits of tokens that begin with a space (e.g. \"You -> \" You) (default: %.1f)", (double)sparams.boost_space_after_quote });
    options.push_back({ "*",         "-bes N, --break-endless-sentences N", "boost sentence-end logits (\".\", \"?\", \"!\") and reduce continuation logits (\",\", \";\", \"-\") by N percent per generated token since the previous sentence end (3-token grace delay) to break endless sentences (default: %.1f, 0.0 = disabled)", (double)sparams.break_endless_sentences });
    options.push_back({ "*",         "-as-c N, --antislop-coding N", "reduce by N the logits of tokens spelling common coding filler phrases (e.g. \" perhaps\", \" wait\", \" however\", \" hmm\", ...) (default: 2.0, 0.0 = disabled)" });
    options.push_back({ "*",           "       --temp N",               "temperature (default: %.1f)", (double)sparams.temp });
    options.push_back({ "*",           "       --top-k N",              "top-k sampling (default: %d, 0 = disabled)", sparams.top_k });
    options.push_back({ "*",           "       --max-candidates N",     "max candidates to keep as prefilter (default: %d, 0 = disabled)", sparams.max_candidates });
    options.push_back({ "*",           "       --top-p N",              "top-p sampling (default: %.1f, 1.0 = disabled)", (double)sparams.top_p });
    options.push_back({ "*",           "       --min-p N",              "min-p sampling (default: %.1f, 0.0 = disabled)", (double)sparams.min_p });
    options.push_back({ "*",           "       --tfs N",                "tail free sampling, parameter z (default: %.1f, 1.0 = disabled)", (double)sparams.tfs_z });
    options.push_back({ "*",           "       --typical N",            "locally typical sampling, parameter p (default: %.1f, 1.0 = disabled)", (double)sparams.typical_p });
    options.push_back({ "*",           "       --repeat-last-n N",      "last n tokens to consider for penalize (default: %d, 0 = disabled, -1 = ctx_size)", sparams.penalty_last_n });
    options.push_back({ "*",           "       --repeat-penalty N",     "penalize repeat sequence of tokens (default: %.1f, 1.0 = disabled)", (double)sparams.penalty_repeat });
    options.push_back({ "*",           "       --presence-penalty N",   "repeat alpha presence penalty (default: %.1f, 0.0 = disabled)", (double)sparams.penalty_present });
    options.push_back({ "*",           "       --frequency-penalty N",  "repeat alpha frequency penalty (default: %.1f, 0.0 = disabled)", (double)sparams.penalty_freq });
    options.push_back({ "*",           "       --dynatemp-range N",     "dynamic temperature range (default: %.1f, 0.0 = disabled)", (double)sparams.dynatemp_range });
    options.push_back({ "*",           "       --dynatemp-exp N",       "dynamic temperature exponent (default: %.1f)", (double)sparams.dynatemp_exponent });
    options.push_back({ "*",           "       --mirostat N",           "use Mirostat sampling.\n"
                                                                        "Top K, Nucleus, Tail Free and Locally Typical samplers are ignored if used.\n"
                                                                        "(default: %d, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0)", sparams.mirostat });
    options.push_back({ "*",           "       --mirostat-lr N",        "Mirostat learning rate, parameter eta (default: %.1f)", (double)sparams.mirostat_eta });
    options.push_back({ "*",           "       --mirostat-ent N",       "Mirostat target entropy, parameter tau (default: %.1f)", (double)sparams.mirostat_tau });
    options.push_back({ "*",           "       --xtc-probability p",    "xtc probability (default: %.1f, 0.0 = disabled)", (double)sparams.xtc_probability });
    options.push_back({ "*",           "       --xtc-threshold t",      "xtc threshold (default: %.1f, >0.5 = disabled)", (double)sparams.xtc_threshold});
    options.push_back({ "*",           "       --dry-multiplier N",     "DRY sampling multiplier (default: %.1f, 0.0 = disabled)", (double)sparams.dry_multiplier });
    options.push_back({ "*",           "       --dry-base N",            "DRY sampling base (default: %.2f)", (double)sparams.dry_base });
    options.push_back({ "*",           "       --dry-allowed-length N", "DRY sampling allowed length (default: %d)", sparams.dry_allowed_length });
    options.push_back({ "*",           "       --dry-penalty-last-n N", "DRY sampling penalty last N tokens (default: %d, 0 = disabled, -1 = context size)", sparams.dry_penalty_last_n });
    options.push_back({ "*",           "       --dry-sequence-breaker STR",  "DRY sampling sequence breaker characters (each char becomes a breaker) or 'none' to clear" });
    options.push_back({ "*",           "       --top-n-sigma t",        "top-n-sigma parameter (default: %.1f, 0.0 = disabled)", (double)sparams.top_n_sigma});
    options.push_back({ "*",           "       --adaptive-target",      "adaptive-p sampling: (default: %.2f, <0.0 = disabled)", (double)sparams.adaptive_target});
    options.push_back({ "*",           "       --adaptive-decay",       "adaptive-p sampling: (default: %.2f)", (double)sparams.adaptive_decay});
    options.push_back({ "*",           "       --adaptive-updt-w-cur",  "adaptive-p sampling: (default: %s)", sparams.adaptive_updt_w_cur ? "true" : "false"});
    options.push_back({ "*",           "       --banned-string-file",   "file path of the list of banned strings on each line" });
    options.push_back({ "*",           "       --banned-n",             "number of tokens banned in the phrase during rewind. -1 means all tokens: (default: %d)",params.banned_n });
    options.push_back({ "*",           "       --allowlist-unicode-rule",
                                                                        "rule for allowlisting unicode script and/or codepoints. disabled without any rule. format: `LOWER..UPPER,SCRIPT:BIAS`\n"
                                                                        "if unspecified: LOWER = 0, UPPER = -1(=max), SCRIPT=\"\", BIAS = 0. at least one of LOWER, UPPER, or SCRIPT is required\n"
                                                                        "multiple rules can be specified in one argument, separated by `;`\n"
                                                                        "named subsets: `ideographic` (han, hiragana, katakana, hangul, bopomofo, yi, tangut, nushu), `indic` (devanagari, bengali, gujarati, gurmukhi, kannada, malayalam, oriya, tamil, telugu, sinhala), `persic` (arabic, old_persian, avestan, inscriptional_pahlavi, psalter_pahlavi, manichaean, sogdian, old_sogdian, chorasmian), `semitic` (hebrew, arabic, syriac, samaritan, mandaic, ethiopic, phoenician, imperial_aramaic, old_south_arabian, old_north_arabian, ugaritic, hatran, palmyrene, nabataean, elymaic), `caucasian` (armenian, georgian, caucasian_albanian), `african` (adlam, bamum, bassa_vah, coptic, egyptian_hieroglyphs, ethiopic, garay, medefaidrin, mende_kikakui, meroitic_cursive, meroitic_hieroglyphs, nko, tifinagh, vai), `amerindian` (canadian_aboriginal, cherokee, osage), `austronesian` (balinese, batak, buginese, buhid, cham, hanunoo, javanese, kawi, makasar, rejang, sundanese, tagalog, tagbanwa), `mesopotamic` (cuneiform, old_persian, ugaritic, hatran, imperial_aramaic), `turko_mongol` (old_turkic, mongolian, soyombo, phags_pa), `finno_ugric_uralic` (old_hungarian), `ancient_european` (linear_a, linear_b, cypro_minoan, cypriot, anatolian_hieroglyphs, carian, lycian, lydian, old_italic, runic, ogham, glagolitic, old_hungarian, gothic), `southeast_asian` (thai, lao, khmer, myanmar, tibetan, tai_le, tai_tham, tai_viet, new_tai_lue), `latin_diacritics_viet` (Vietnamese accented latin), `latin_diacritics_western` (Western European accented latin), `latin_diacritics` (union of both), `exotic` (union of all named subsets: every indigenous writing system outside the latin/greek/cyrillic world)\n" });
    options.push_back({ "*",           "       --disallowlist-unicode-rule",
                                                                        "rule for disallowing unicode script and/or codepoints. tokens whose non-common codepoints match a rule are banned.\n"
                                                                        "takes precedence over --allowlist-unicode-rule and --allowlist-pieces. format: `LOWER..UPPER,SCRIPT:BIAS`\n"
                                                                        "if unspecified: LOWER = 0, UPPER = -1(=max), SCRIPT=\"\", BIAS = 0. at least one of LOWER, UPPER, or SCRIPT is required\n"
                                                                        "multiple rules can be specified in one argument, separated by `;`\n"
                                                                        "named subsets: `ideographic` (han, hiragana, katakana, hangul, bopomofo, yi, tangut, nushu), `indic` (devanagari, bengali, gujarati, gurmukhi, kannada, malayalam, oriya, tamil, telugu, sinhala), `persic` (arabic, old_persian, avestan, inscriptional_pahlavi, psalter_pahlavi, manichaean, sogdian, old_sogdian, chorasmian), `semitic` (hebrew, arabic, syriac, samaritan, mandaic, ethiopic, phoenician, imperial_aramaic, old_south_arabian, old_north_arabian, ugaritic, hatran, palmyrene, nabataean, elymaic), `caucasian` (armenian, georgian, caucasian_albanian), `african` (adlam, bamum, bassa_vah, coptic, egyptian_hieroglyphs, ethiopic, garay, medefaidrin, mende_kikakui, meroitic_cursive, meroitic_hieroglyphs, nko, tifinagh, vai), `amerindian` (canadian_aboriginal, cherokee, osage), `austronesian` (balinese, batak, buginese, buhid, cham, hanunoo, javanese, kawi, makasar, rejang, sundanese, tagalog, tagbanwa), `mesopotamic` (cuneiform, old_persian, ugaritic, hatran, imperial_aramaic), `turko_mongol` (old_turkic, mongolian, soyombo, phags_pa), `finno_ugric_uralic` (old_hungarian), `ancient_european` (linear_a, linear_b, cypro_minoan, cypriot, anatolian_hieroglyphs, carian, lycian, lydian, old_italic, runic, ogham, glagolitic, old_hungarian, gothic), `southeast_asian` (thai, lao, khmer, myanmar, tibetan, tai_le, tai_tham, tai_viet, new_tai_lue), `latin_diacritics_viet` (Vietnamese accented latin), `latin_diacritics_western` (Western European accented latin), `latin_diacritics` (union of both), `exotic` (union of all named subsets: every indigenous writing system outside the latin/greek/cyrillic world)\n" });
    options.push_back({ "*",           "       --allowlist-pieces",     "allowlist each token in argument. inherits max BIAS in --allowlist-unicode-rule. overrides --allowlist-unicode-rule" });
    options.push_back({ "*",           "       --disallowlist-pieces",    "disallow each token in argument. takes precedence over the allowlist. ';' separates entries; each entry is a comma-separated token-id list or a text piece, tokenized like --allowlist-pieces" });
    options.push_back({ "*",           "       --disallowlist-em-dash",   "automatically disallow every token containing U+2014 (em-dash), U+2013 (en-dash), the space+hyphen sequence or a run of 2+ hyphens. model-agnostic, no id list needed" });
    options.push_back({ "*",           "       --allowlist-keyword",    "keyword to expire earlier allowlist rules if matched during generation. does not affect later rules" });
    options.push_back({ "*",           "       --allowlist-keyword-delay",
                                                                        "# tokens to delay matching for the first keyword (default: %zu)", params.allow_kw_delay });
    options.push_back({ "*",           "       --allowlist-subset",     "restrict the output logits computation to the allowed vocab rows (Option A). requires at least one --allowlist-unicode-rule, --disallowlist-unicode-rule, --disallowlist-pieces or --disallowlist-em-dash" });
    options.push_back({ "*",           "       -l, --logit-bias TOKEN_ID(+/-)BIAS",
                                                                        "modifies the likelihood of token appearing in the completion,\n"
                                                                        "i.e. `--logit-bias 15043+1` to increase likelihood of token ' Hello',\n"
                                                                        "or `--logit-bias 15043-1` to decrease likelihood of token ' Hello'" });
    options.push_back({ "*",           "       --expiring-logit-bias-file",
                                                                        "original PR: https://github.com/ikawrakow/ik_llama.cpp/pull/1731\n"});
    options.push_back({ "main",        "-cfg-np PROMPT ,  --cfg-negative-prompt PROMPT",
                                                                        "negative prompt to use for guidance (default: '%s')", sparams.cfg_negative_prompt.c_str() });
    options.push_back({ "main",        "-cfg-np-f FNAME , --cfg-negative-prompt-file FNAME",
                                                                        "negative prompt file to use for guidance" });
    options.push_back({ "main",        "-cfg-s N ,        --cfg-scale N",  "strength of guidance (default: %.1f, 1.0 = disable)", (double)sparams.cfg_scale });
    options.push_back({ "template" });
    options.push_back({ "main",        "       --jinja",
                                                                        "set custom jinja chat template (default: template taken from model's metadata)\n"
                                                                        "if suffix/prefix are specified, template will be disabled\n"
                                                                        "only commonly used templates are accepted:\n"
                                                                        "https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template" });
    options.push_back({ "main",        "-ptcall, --parallel-tool-calls",  "enable parallel tool calls\n" });
    options.push_back({ "main",        "-ct JINJA_TEMPLATE , --chat-template JINJA_TEMPLATE",
                                                                        "use jinja template for chat (default: disabled)\n" });
    options.push_back({ "main",        "-ct-f FNAME ,        --chat-template-file file_with_JINJA_TEMPLATE",
                                                                        "load jinja template for chat from the file\n" });
    options.push_back({ "main",        "-ct-kwargs JSON ,    --chat-template-kwargs JSON",  "sets additional params for the json template parser"});

    options.push_back({ "main",        "-rea-f FORMAT , --reasoning-format FORMAT",
                                                                 "controls whether thought tags are allowed and/or extracted from the response, and in which format they're returned; one of:\n"
                        "- none: leaves thoughts unparsed in `message.content`\n"
                        "- deepseek: puts thoughts in `message.reasoning_content` (except in streaming mode, which behaves as `none`)\n"
                        "- deepseek-legacy: keeps `<think>` tags in `message.content` while also populating `message.reasoning_content`\n"
                        "(default: none)", });
    options.push_back({ "main",        "-rea MODE ,     --reasoning MODE",
                                                                 "Use reasoning/thinking in the chat ('on', 'off', or 'auto', default: 'auto' (detect from template))" });
    options.push_back({ "main",        "-rea-e LEVEL ,  --reasoning-effort LEVEL",  "reasoning effort level for templates and models that support it, e.g. low, medium, high, xhigh, max or none\n"
                                                                 "(default: model default, or 'default' to use it explicitly)\n"
                                                                 "'none' disables activation steering; in llama-cli combine it with --reasoning off to also close the thinking block" });
    options.push_back({ "main",        "-rea-b N ,      --reasoning-budget N",  "token budget for thinking: -1 for unrestricted, 0 for immediate end, N>0 for token budget (default: -1)" });
    options.push_back({ "main",        "-rea-t FORMAT , --reasoning-tokens FORMAT",     "exclude reasoning tokens to select the slot more accurately.\n"
                        "none: include all tokens\n"
                        "auto: exclude all tokens between <think> and </think>\n"
                        "Or comma separated start and end tokens such as [THINK],[/THINK]\n"
                        "(default: auto)" });
    options.push_back({ "main",        "-rea-bm ,       --reasoning-budget-message",  "message injected before the end-of-thinking tag when reasoning budget is exhausted (default: none)" });
    options.push_back({ "main",        "       --skip-chat-parsing",  "force a pure content parser, even if a Jinja template is specified; model will output everything "
            "in the content section, including any reasoning and/or tool calls (default: disabled)" });
    options.push_back({ "main",        "       --no-prefill-assistant",  "whether to prefill the assistant's response if the last message is an assistant message (default: prefill enabled)\n"
            "when this flag is set, if the last message is an assistant message then it will be treated as a full message and not prefilled\n" });
    options.push_back({ "grammar" });
    options.push_back({ "*",           "       --grammar GRAMMAR",      "BNF-like grammar to constrain generations (see samples in grammars/ dir) (default: '%s')", sparams.grammar.grammar.c_str() });
    options.push_back({ "*",           "       --grammar-file FNAME",   "file to read grammar from" });
    options.push_back({ "*",           "-j,    --json-schema SCHEMA",
                                                                        "JSON schema to constrain generations (https://json-schema.org/), e.g. `{}` for any JSON object\n"
                                                                        "For schemas w/ external $refs, use --grammar + example/json_schema_to_grammar.py instead" });

    options.push_back({ "embedding" });
    options.push_back({ "embedding",   "       --pooling {none,mean,cls,last}",
                                                                        "pooling type for embeddings, use model default if unspecified" });
    options.push_back({ "embedding",   "       --attention {causal,non-causal}",
                                                                        "attention type for embeddings, use model default if unspecified" });
    options.push_back({ "embedding",   "       --embd-normalize",       "normalization for embeddings (default: %d) (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)", params.embd_normalize });
    options.push_back({ "embedding",   "       --embd-output-format",   "empty = default, \"array\" = [[],[]...], \"json\" = OpenAI style, \"json+\" = same \"json\" + cosine similarity matrix" });
    options.push_back({ "embedding",   "       --embd-separator",       "separator of embeddings (default \\n) for example \"<#sep#>\"" });

    options.push_back({ "context hacking" });
    options.push_back({ "*",           "       --rope-scaling {none,linear,yarn}",
                                                                        "RoPE frequency scaling method, defaults to linear unless specified by the model" });
    options.push_back({ "*",           "       --rope-scale N",         "RoPE context scaling factor, expands context by a factor of N" });
    options.push_back({ "*",           "       --rope-freq-base N",     "RoPE base frequency, used by NTK-aware scaling (default: loaded from model)" });
    options.push_back({ "*",           "       --rope-freq-scale N",    "RoPE frequency scaling factor, expands context by a factor of 1/N" });
    options.push_back({ "*",           "       --yarn-orig-ctx N",      "YaRN: original context size of model (default: %d = model training context size)", params.yarn_orig_ctx });
    options.push_back({ "*",           "       --yarn-ext-factor N",    "YaRN: extrapolation mix factor (default: %.1f, 0.0 = full interpolation)", (double)params.yarn_ext_factor });
    options.push_back({ "*",           "       --yarn-attn-factor N",   "YaRN: scale sqrt(t) or attention magnitude (default: %.1f)", (double)params.yarn_attn_factor });
    options.push_back({ "*",           "       --yarn-beta-slow N",     "YaRN: high correction dim or alpha (default: %.1f)", (double)params.yarn_beta_slow });
    options.push_back({ "*",           "       --yarn-beta-fast N",     "YaRN: low correction dim or beta (default: %.1f)", (double)params.yarn_beta_fast });
    options.push_back({ "*",           "-gan,  --grp-attn-n N",         "group-attention factor (default: %d)", params.grp_attn_n });
    options.push_back({ "*",           "-gaw,  --grp-attn-w N",         "group-attention width (default: %.1f)", (double)params.grp_attn_w });
    options.push_back({ "*",           "-dkvc, --dump-kv-cache",        "verbose print of the KV cache" });
    options.push_back({ "*",           "-nkvo, --no-kv-offload",        "disable KV offload" });
    options.push_back({ "*",           "-ctk,  --cache-type-k TYPE",    "KV cache data type for K (default: %s)", params.cache_type_k.c_str() });
    options.push_back({ "*",           "-ictk, --indexer-cache-type-k TYPE", "indexer K-cache data type (default: %s)", params.indexer_cache_type_k.c_str() });
    options.push_back({ "*",           "-ctv,  --cache-type-v TYPE",    "KV cache data type for V (default: %s)", params.cache_type_v.c_str() });
    options.push_back({ "*",           "-ctk-first, --cache-type-k-first TYPE,N", "KV cache data type for the first N layers of K (default: %s,-1)", params.type_k_first.c_str() });
    options.push_back({ "*",           "-ctk-last,  --cache-type-k-last  TYPE,N", "KV cache data type for the last N layers of K  (default: %s,-1)", params.type_k_last.c_str() });
    options.push_back({ "*",           "-ctv-first, --cache-type-v-first TYPE,N", "KV cache data type for the first N layers of V (default: %s,-1)", params.type_v_first.c_str() });
    options.push_back({ "*",           "-ctv-last,  --cache-type-v-last  TYPE,N", "KV cache data type for the last N layers of V  (default: %s,-1)", params.type_v_last.c_str() });
    options.push_back({ "*",           "-mtprot, --mtp-requantize-output-tensor type", "Use output requantized to type for MTP (default: %s)", params.extra_output_type.c_str() });
    options.push_back({ "*",           "-ctkd, --cache-type-k-draft TYPE", "KV cache data type for K for the draft model" });
    options.push_back({ "*",           "-ctvd, --cache-type-v-draft TYPE", "KV cache data type for V for the draft model" });

    options.push_back({ "perplexity" });
    options.push_back({ "perplexity",  "       --all-logits",           "return logits for all tokens in the batch (default: %s)", params.logits_all ? "true" : "false" });
    options.push_back({ "perplexity",  "       --hellaswag",            "compute HellaSwag score over random tasks from datafile supplied with -f" });
    options.push_back({ "perplexity",  "       --hellaswag-tasks N",    "number of tasks to use when computing the HellaSwag score (default: %zu)", params.hellaswag_tasks });
    options.push_back({ "perplexity",  "       --winogrande",           "compute Winogrande score over random tasks from datafile supplied with -f" });
    options.push_back({ "perplexity",  "       --winogrande-tasks N",   "number of tasks to use when computing the Winogrande score (default: %zu)", params.winogrande_tasks });
    options.push_back({ "perplexity",  "       --multiple-choice",      "compute multiple choice score over random tasks from datafile supplied with -f" });
    options.push_back({ "perplexity",  "       --multiple-choice-tasks N",
                                                                        "number of tasks to use when computing the multiple choice score (default: %zu)", params.multiple_choice_tasks });
    options.push_back({ "perplexity",  "       --kl-divergence",        "computes KL-divergence to logits provided via --kl-divergence-base" });
    options.push_back({ "perplexity",  "       --kl-divergence-base FNAME, --save-all-logits FNAME",
                                                                        "set the logits file used to save or read logits for KL-divergence calculation" });
    options.push_back({ "perplexity",  "       --ppl-stride N",         "stride for perplexity calculation (default: %d)", params.ppl_stride });
    options.push_back({ "perplexity",  "       --ppl-output-type {0,1}",
                                                                        "output type for perplexity calculation (default: %d)", params.ppl_output_type });
    options.push_back({ "perplexity",  "   -ppl-run, --ppl-run-params S", "additional test run on the same loaded model (repeatable); S is a comma-separated list of overrides, e.g. \"ctx=4096,experts=8\" or \"file=french.txt\" or \"file=arc.bin,mode=mc\" or \"ctk=q8_0,ctv=q8_0,khad=1,vhad=1\" (keys: ctx, experts, file, mode, k_cache/ctk, v_cache/ctv, k_hadamard/khad, v_hadamard/vhad, ctk_first, ctk_last, ctv_first, ctv_last; the first/last keys take TYPE,N layer ranges)" });

    options.push_back({ "parallel" });
    options.push_back({ "*",           "-dt,   --defrag-thold N",       "KV cache defragmentation threshold (default: %.1f, < 0 - disabled)", (double)params.defrag_thold });
    options.push_back({ "*",           "-mea,  --max-extra-alloc",      "Max extra VRAM allocation per GPU (default: %d)", params.max_extra_alloc_MiB});
    options.push_back({ "*",           "-np,   --parallel N",           "number of parallel sequences to decode (default: %d)", params.n_parallel });
    options.push_back({ "*",           "-ns,   --sequences N",          "number of sequences to decode (default: %d)", params.n_sequences });
    options.push_back({ "*",           "-cb,   --cont-batching",        "enable continuous batching (a.k.a dynamic batching) (default: %s)", params.cont_batching ? "enabled" : "disabled" });
    options.push_back({ "*",           "-nocb, --no-cont-batching",     "disable continuous batching" });

    options.push_back({ "multi-modality" });
    options.push_back({ "*",           "-mm,   --mmproj FILE",          "path to a multimodal projector file. see examples/mtmd/README.md" });
    options.push_back({ "*",           "       --image FILE",           "path to an image file. use with multimodal models. Specify multiple times for batching" });
    options.push_back({ "*",           "       --audio FILE",           "path to an audio file for multimodal models. Specify multiple times for batching" });
    options.push_back({ "*",           "-mmu,  --mmproj-url URL",       "URL to download the multimodal projector file" });
    options.push_back({ "*",           "       --no-mmproj-offload",    "do not offload multimodal projector to GPU (default: offload enabled)" });
    options.push_back({ "*",           "       --image-min-tokens N",   "minimum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model)"});
    options.push_back({ "*",           "       --image-max-tokens N",   "maximum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model)" });
    options.push_back({ "*",           "       --mtmd-kq-type TYPE",    "data type for multimodality K*Q (default: %s)", params.mtmd_kq_type.c_str() });
    options.push_back({ "*",           "       --no-context-shift",     "disable context-shift." });
    options.push_back({ "*",           "--context-shift (auto|on|off|0|1)", "set context-shift (default: %s)", params.ctx_shift ? "on" : "off" });
    options.push_back({ "backend" });
    options.push_back({ "*",           "       --rpc SERVERS",          "comma-separated list of RPC servers" });
    options.push_back({ "*",           "-cuda, --cuda-params",          "comma-separated list of cuda parameters" });
    options.push_back({ "*",           "-draft, --draft-params",        "comma-separated list of draft model parameters (--cpu-affinity pins the draft to E-cores on Intel hybrid CPUs, -cr LIST picks CPUs)" });
    options.push_back({ "win32",       "--shark [N[,N,...]]",                "enable GPU clock elevation via external gpu_poller.exe (interval(s) in ms, per-WDDM-GPU; bare = 25 ms, default off)" });
    options.push_back({ "win32",       "-p-nv, --poller-nvapi [N[,N,...]] (alias -piranha)",              "in-process NVAPI poller: temps + P-state forcing + skip mask (per-WDDM-GPU interval(s) ms, 0 = off for a GPU; bare = 50 ms, default off)" });
    options.push_back({ "win32",       "-p-temps, --poller-temps [PAUSE[,RESUME]] (alias -pt)", "per-card heat protection thresholds in C (pause at PAUSE, resume below RESUME; single N = resume N-10; bare = 85,75; default off)" });
    options.push_back({ "win32",       "-p-warm-fma, --poller-warmup-fma [FMA1,FMA2,...] (alias -orca)",            "enable CUDA heartbeat warmup with per-GPU FMA length (non-TCC order, 0 disables a GPU; bare = 32768, scales down as the prompt fills the context, default off)" });
    options.push_back({ "win32",       "-p-warm-mma, --poller-warmup-mma [MMA1,MMA2,...] (alias -kraken)",          "tensor-core warmup like --poller-warmup-fma but with HMMA (~1000x FLOPs per instruction, denser pulse; 0 disables a GPU; bare = 8192, scales down as the prompt fills the context, default off)" });
    options.push_back({ "win32",       "-p-warm-i, --poller-warmup-interval [N1,N2,...] (alias -warmstream)",      "per-GPU token interval between warmup bursts, applies to all three warmups (mma/fma/mem): each GPU fires on every N-th TG batch (0 disables a GPU; bare = 1 = every batch, default)" });
    options.push_back({ "win32",       "-p-warm-s, --poller-warmup-start [N1,N2,...] (alias -streamsource)",     "per-GPU first TG token at which the warmup burst fires, applies to all three warmups (mma/fma/mem): each GPU first fires on the N-th TG batch of a phase (0 never fires; bare = 2 = second token, default)" });
    options.push_back({ "win32",       "-p-fma-o, --poller-fma-occupancy [N1,N2,...] (alias -fishpit)",      "per-GPU occupancy % of the poller FMA kernels, direct 0..100 (0 = disabled, 100 = full grid): scales the burst grid so fewer SMs are engaged during the pulse, leaving more room for TG compute (bare = 50, default; missing = default 50 whenever any FMA poller is used; applies to warmup/activity/ping)" });
    options.push_back({ "win32",       "-p-mma-o, --poller-mma-occupancy [N1,N2,...] (alias -abyss)",       "per-GPU occupancy % of the poller MMA kernels, direct 0..100 (0 = disabled, 100 = full grid): scales the burst grid so fewer SMs / tensor-core warps are engaged during the pulse (bare = 50, default; missing = default 50 whenever any MMA poller is used; applies to warmup/activity/ping)" });
    options.push_back({ "win32",       "-p-mem-o, --poller-mem-occupancy [N1,N2,...] (alias -snakepit)",     "per-GPU L2 occupancy % of the poller mem companion, direct 0..100 (0 = disabled, 100 = full 2 MiB buffer): scales the slots streamed per pass (the L2 footprint, multiplied by the burst count) so it leaves more L2 for TG compute (bare = 25, default; missing = default 25 whenever any mem poller is used; applies to warmup/activity/ping)" });
    options.push_back({ "win32",       "-p-ping-fma-a, --poller-ping-fma-amplitude [FMA1,FMA2,...] (alias -orca-ping)",       "per-GPU FMA ping strength for --poller-ping-fma, shorter than the warmup (0 disables a GPU; bare = 8192, scales down as the prompt fills the context, default off)" });
    options.push_back({ "win32",       "-p-ping-mma-a, --poller-ping-mma-amplitude [MMA1,MMA2,...] (alias -kraken-ping)",     "per-GPU MMA ping strength for --poller-ping-mma, tensor-core half of the ping (~1000x FLOPs per instruction, denser pulse; 0 disables a GPU; bare = 8192, scales down as the prompt fills the context, default off)" });
    options.push_back({ "win32",       "-p-warm-mem, --poller-warmup-mem [N1,N2,...] (alias -cobra)",           "decode-gated mem-clock companion: mem-only burst at every TG batch (per-WDDM-GPU number of 2 MiB passes, 0 = off for a GPU; bare = 1, default off)" });
    options.push_back({ "win32",       "-p-act-fma, --poller-activity-fma [FMA1,FMA2,...] (alias -fisherman)",       "decode-solicited FMA probe: short burst when a GPU is actually given work in the TG batch (per-WDDM-GPU FMA length, 0 = off for a GPU; bare = 8192, default off)" });
    options.push_back({ "win32",       "-p-act-mma, --poller-activity-mma [MMA1,MMA2,...] (alias -harpoon)",          "decode-solicited HMMA probe like --poller-activity-fma but on tensor cores (~1000x FLOPs per instruction, denser pulse; per-WDDM-GPU length, 0 = off for a GPU; bare = 8192, default off)" });
    options.push_back({ "win32",       "-p-act-mem, --poller-activity-mem [N1,N2,...] (alias -spear)",       "decode-solicited mem burst like --poller-activity-fma but for the mem clock (per-WDDM-GPU 2 MiB burst count, 0 = off for a GPU; bare = 1, default off)" });
    options.push_back({ "win32",       "-p-sync, --poller-sync [N[,N,...]] (alias -hb)",                  "per-device event record+sync every N ms (cheap WDDM keep-alive, 0 = off for a GPU; bare = 25 ms, default off)" });
    options.push_back({ "win32",       "-p-ping-mem, --poller-ping-mem [N[,N,...]] (alias -barracuda)",             "autonomous mem-clock stream on WDDM GPUs (per-GPU interval(s) ms, 0 = off for a GPU; bare = 200 ms, default off)" });
    options.push_back({ "win32",       "-p-ping-mem-a, --poller-ping-mem-amplitude [N1,N2,...] (alias -cobra-ping)",        "per-GPU number of 2 MiB bursts for each --poller-ping-mem cycle (0 = off for a GPU; bare = 1, default off)" });
    options.push_back({ "win32",       "-p-ping-fma, --poller-ping-fma [N[,N,...]] (alias -perch)",                "autonomous FMA ping on WDDM GPUs (per-GPU interval(s) ms, core-clock FMA half, 0 = off for a GPU; bare = 100 ms, default off)" });
    options.push_back({ "win32",       "-p-ping-mma, --poller-ping-mma [N[,N,...]] (alias -megalodon)",               "autonomous tensor-core (HMMA) ping on WDDM GPUs (per-GPU interval(s) ms, core-clock MMA half sharing the --poller-ping-fma thread, 0 = off for a GPU; bare = 100 ms, default off)" });
    options.push_back({ "win32",       "--shark-path PATH",             "path to gpu_poller executable (default: %s)", params.shark_path.c_str() });
    options.push_back({ "win32",       "--shark-arg ARG",               "additional argument passed to gpu_poller (can be repeated)" });
    if (llama_supports_mlock()) {
        options.push_back({ "*",           "       --mlock",                "force system to keep model in RAM rather than swapping or compressing" });
    }
    if (llama_supports_mmap()) {
        options.push_back({ "*",       "-nmm,   --no-mmap",               "do not memory-map model (slower load but may reduce pageouts if not using mlock)" });
    }
    options.push_back({ "*",           "-rtr,   --run-time-repack [r16]", "repack tensors if interleaved variant is available (optional r16: IQ4_XS->IQ4_XS_R16 instead of R8)"});
    options.push_back({ "*",           "-rtr16p, --run-time-repack-16-path", "repack tensors + Q8_K_R16 fast path on VNNI256 (preferred over -rtr)"});
    options.push_back({ "*",           "-rtrd,  --run-time-repack-direct", "repack tensors + direct repacked GEMM (no R4/R8->Q8 convert, restores cdd2c9f+02f6f91 behaviour)"});
    options.push_back({ "*",           "-cmoe,  --cpu-moe",              "keep all MoE weights in CPU memory (dense models: all FFN weights)"});
    options.push_back({ "*",           "-ncmoe, --n-cpu-moe N",          "keep MoE weights of the highest-numbered N MoE layers in CPU memory (dense models: FFN weights of the highest-numbered N layers)"});
    options.push_back({ "*",           "       --moe-cache-mib N",       "Total GPU cache budget in MiB for CPU-resident MoE experts, split across GPUs by -ts (default: 0, disabled)"});
    options.push_back({ "*",           "       --moe-cache-layers N",    "Total number of CPU-resident MoE layers to cache on GPUs, split across GPUs (default: 0, disabled)"});
    options.push_back({ "*",           "       --moe-cache-policy NAME", "MoE cache replacement policy: lru (default) or classlru (async always uses lru)"});
    options.push_back({ "*",           "       --moe-cache-cpu-share N", "fixed fraction of unique MoE cache misses assigned to CPU (default: 0, range: 0..1; ignored with async)"});
    options.push_back({ "*",           "-mca,  --moe-cache-async",       "Use asynchronous MoE cache fills; current misses execute on CPU (CUDA only; requires --moe-cache-mib or --moe-cache-layers; routed experts stay in their file layout)"});
    options.push_back({ "*",           "-thp,   --transparent-huge-pages", "use transparent huge pages on Linux"});
    options.push_back({ "*",           "-dexp,  --defer-experts",        "defer expert mmap residency on Linux to reduce model load time"});
    options.push_back({ "*",           "-dple,  --defer-ple",            "keep sparse tables (PLE, engram) on the file instead of resident in memory (Linux, Windows)"});
    options.push_back({ "*",           "       --ngram-file FNAME",      "load the n-gram tables (PLE, engram) from a separate GGUF (alias: --ple-file)"});
    options.push_back({ "*",           "-prexp, --prefetch-experts",     "stream mmap'd MoE expert weights into the page cache on Linux"});
    options.push_back({ "*",           "-prexp-t, --prefetch-experts-threads N",
                                                                        "number of expert prefetch workers, tune to drive speed/type (default: auto)"});
    options.push_back({ "*",           "-cm,   --cpu-mask MASK",         "opt-in: pin CPU worker threads to the logical CPUs set in MASK (hex or decimal bitmask, e.g. 0x55; 64 CPUs max, use --cpu-range for more)"});
    options.push_back({ "*",           "-cr,   --cpu-range LIST",        "opt-in: pin CPU worker threads to the given logical CPUs (e.g. 0-3,8,10-11)"});
    options.push_back({ "*",           "       --cpu-affinity",          "opt-in: alias of -ca, auto-pin CPU worker threads to physical P-cores"});
    options.push_back({ "*",           "-ca,   --cpu-affinity-auto",     "opt-in: auto-pin CPU worker threads to physical P-cores on hybrid CPUs"});
    options.push_back({ "*",           "       --no-cpu-affinity",       "disable CPU affinity pinning (default: disabled, kept for compat)"});
    options.push_back({ "*",           "-cp,    --cpu-power N",           "cap CPU clock to N%% (e.g. 60-70) to avoid thermal throttling and sustain max tokens/s on laptops; restores on exit/signals; SIGKILL leaves it set (llama-cpu-power reset); needs root; Linux only; 100 = reset"});
    options.push_back({ "*",           "-psl,   --power-sleep N",         "portable duty-cycle throttle for the CLI: sleep between decode calls so the CPU works N%% of the time (1..100; no root; 100 = off)"});
    options.push_back({ "*",           "       --fit-margin N",         "safety margin in MiB when auto-fitting model offloading"});
    options.push_back({ "*",           "-gfm,  --gpu-fit-margin N",     "per-layer GPU fit margin as layer_id,margin pairs, comma-separated" });
    options.push_back({ "*",           "-wgt, --worst-graph-tokens N",  "number of tokens to use for worst-case graph"});
    options.push_back({ "*",           "-fit,  --fit",                  "automatically determine which tensors to offload to the GPU(s)"});
    options.push_back({ "*",           "       --numa TYPE",            "attempt optimizations that help on some NUMA systems\n"
                                                                        "  - distribute: spread execution evenly over all nodes\n"
                                                                        "  - isolate: only spawn threads on CPUs on the node that execution started on\n"
                                                                        "  - numactl: use the CPU map provided by numactl\n"
#ifdef GGML_NUMA_SHARD
                                                                        "  - shard: split the large weights by rows between two NUMA nodes, each node computing its own\n"
                                                                        "           rows from local memory; small weights and the KV cache are copied to both. implies --no-mmap\n"
#endif
                                                                        "if run without this previously, it is recommended to drop the system page cache before using this\n"
                                                                        "see https://github.com/ggerganov/llama.cpp/issues/1437" });

    if (llama_supports_gpu_offload()) {
        options.push_back({ "*",           "-ngl,  --gpu-layers N",
                                                                        "number of layers to store in VRAM" });
        options.push_back({ "*",           "-ngld, --gpu-layers-draft N",
                                                                        "number of layers to store in VRAM for the draft model" });
        options.push_back({ "*",           "-sm,   --split-mode SPLIT_MODE",
                                                                        "how to split the model across multiple GPUs, one of:\n"
                                                                        "  - none: use one GPU only\n"
                                                                        "  - tenpar / graph: split model tensors and computation graph in parallel across GPUs\n"
                                                                        "  - attn: split self-attention computations across GPUs\n"
                                                                        "  - layer (default): split layers and KV across GPUs\n" });
        options.push_back({ "*",           "-ts,   --tensor-split SPLIT",
                                                                        "fraction of the model to offload to each GPU, comma-separated list of proportions, e.g. 3,1" });
        options.push_back({ "*",           "-tss,  --tensor-split-strict",
                                                                        "interpret -ts values as exact layer counts per GPU instead of proportions\n"
                                                                        "e.g. -ts 28,9,7 assigns layers 0-27 to GPU 0, 28-36 to GPU 1, 37-43 to GPU 2\n"
                                                                        "the counts must sum to the assigned layers (repeating + output; token_embd excluded)" });
        options.push_back({ "*",           "-dev,   --device dev1,dev2",
                                                                         "comma-separated list of devices to use for offloading (none = don't offload)\n"
                                                                         "Example: CUDA0,CUDA1,RPC[192.168.0.1:8080]\n" });
        options.push_back({ "*",           "-devd,   --device-draft dev1,dev2",
                                                                         "comma-separated list of devices to use for offloading for the draft model (none = don't offload)\n"
                                                                         "Example: CUDA0,CUDA1,RPC[192.168.0.1:8080]\n" });
        options.push_back({ "*",           "--kv-devices dev1,dev2",
                                                                         "restrict attention/KV placement to these devices in tensor-parallel split mode (subset of --device; empty = all selected). Other tensor-parallel compute still uses every selected device.\n"
                                                                         "Example: --kv-devices CUDA1,CUDA2 (keep KV off CUDA0)\n" });
        options.push_back({ "*",           "-op,   --offload-policy POLICY","set per-layer offload policy as layer_id,0|1 pairs, comma-separated" });
        options.push_back({ "*",           "-no-ooae, --no-offload-only-active-experts",
                                                                         "do not offload only active experts" });
        options.push_back({ "*",           "-mg,   --main-gpu i",       "the GPU to use for the model (with split-mode = none),\n"
                                                                        "or for intermediate results and KV (with split-mode = row) (default: %d)", params.main_gpu });
        options.push_back({ "*",           "-mgps, --max-gpu, --max-gpu-per-split i",        "max. number of GPUs to use at a time with split mode 'tensor parallel', (default: %d)", params.max_gpu_per_split });
        options.push_back({ "*",           "-sasf, --split-adjust-step-frequency f", "adjust every N layers (<1: legacy formula with 1/N, >=1: direct N) (default: %.1f)", params.split_adjust_step_frequency });
        options.push_back({ "*",           "-sava, --split-adjust-vram-aware", "use VRAM-aware selection in adjust_split (respects -ts and -sasf) (default: %s)", params.split_adjust_vram_aware ? "true" : "false" });
        options.push_back({ "*",           "-sanu, --split-adjust-not-used", "skip adjust_split entirely, rely on formula only (default: %s)", params.split_adjust_not_used ? "true" : "false" });
        options.push_back({ "*",           "-stpf, --split-tensor-split-factor f", "factor for proportional split (neutral: 1.0, you can test: 0.75)", params.split_tensor_split_factor });
        options.push_back({ "*",           "-svff, --split-vram-free-factor f", "factor for VRAM availability (neutral: 0.0, you can test: 0.75)", params.split_vram_free_factor });
        options.push_back({ "*",           "-supf, --split-usage-penalty-factor f", "factor for memory usage penalty (neutral: 0.0, you can test: 0.25)", params.split_usage_penalty_factor });
        options.push_back({ "*",           "-svrf, --split-vram-reserve-factor LIST", "per-GPU VRAM reserve factors, comma-separated (<1: fraction reserved, >1: direct limit %%, default: 0 = 12.5%%/6.25%% auto)" });
        options.push_back({ "*",           "-sg,   --split-granularity i", "round-up ceiling for base-16 FFN/output tensor-parallel split granularity (power of 2 recommended: 16=fine VRAM packing, 128=kernel efficiency) (default: %d)", params.split_granularity });
    }

    options.push_back({ "model" });
    options.push_back({ "*",           "       --check-tensors",        "check model tensor data for invalid values (default: %s)", params.check_tensors ? "true" : "false" });
    options.push_back({ "*",           "-ot,   --override-tensor NAME",  "override tensor buffer type as tensor_name=buft, comma-separated" });
    options.push_back({ "*",           "-okv,   --override-kv KEY=TYPE:VALUE",
                                                                         "advanced option to override model metadata by key. may be specified multiple times.\n"
                                                                         "types: int, float, bool, str. example: --override-kv tokenizer.ggml.add_bos_token=bool:false" });
    options.push_back({ "*",           "       --lora FNAME",           "apply LoRA adapter (can be repeated to use multiple adapters)" });
    options.push_back({ "*",           "       --lora-scaled FNAME S",  "apply LoRA adapter with user defined scaling S (can be repeated to use multiple adapters)" });
    options.push_back({ "*",           "-cv FNAME ,         --control-vector FNAME", "add a control vector\n"
                                                                        "note: this argument can be repeated to add multiple control vectors" });
    options.push_back({ "*",           "-cv-s FNAME SCALE , --control-vector-scaled FNAME SCALE",
                                                                        "add a control vector with user defined scaling SCALE\n"
                                                                        "note: this argument can be repeated to add multiple scaled control vectors" });
    options.push_back({ "*",           "-cv-lr START END ,  --control-vector-layer-range START END",
                                                                        "layer range to apply the control vector(s) to, start and end inclusive" });
    options.push_back({ "*",           "-m,    --model FNAME",          "model path (default: models/$filename with filename from --hf-file\n"
                                                                        "or --model-url if set, otherwise %s)", DEFAULT_MODEL_PATH });
    options.push_back({ "*",           "-tokembed, --token-embeddings FNAME", "GGUF file overriding token_embd.weight (may hold only that single tensor)" });
    options.push_back({ "*",           "-outweight, --output-weight FNAME",   "GGUF file overriding output.weight (may hold only that single tensor)" });
    options.push_back({ "*",           "-md,   --model-draft FNAME",    "draft model for speculative decoding (default: unused)" });
    options.push_back({ "*",           "-mu,   --model-url MODEL_URL",  "model download url (default: unused)" });
    options.push_back({ "*",           "-hf, -hfr, --hf-repo REPO",     "Hugging Face model repository (default: unused)" });
    options.push_back({ "*",           "-hff,  --hf-file FILE",         "Hugging Face model file (default: unused)" });
    options.push_back({ "*",           "-hft,  --hf-token TOKEN",       "Hugging Face access token (default: value from HF_TOKEN environment variable)" });
    options.push_back({ "*",           "-a,    --alias STRING",         "model alias (default: unknown)" });
    options.push_back({ "*", "--spec-ckpt-mode MODE",         "checkpoint strategy for speculative decoding\n"
                                                              "  auto         auto-select: per-step if CUDA full-GPU, gpu-fallback otherwise (default)\n"
                                                              "  per-step     save architecture state per draft step; no re-decode on rejection\n"
                                                              "  gpu-fallback copy architecture state to a device buffer; re-decode on rejection\n"
                                                              "  cpu          serialise architecture state via host storage; re-decode on rejection\n"
                                                              "  --recurrent-ckpt-mode remains as a deprecated alias" });
    options.push_back({ "*", "--spec-type SPEC[:k=v,...]",      "canonical speculative stage entry; repeat for a supported two-stage chain.\n"
                                                              "types: none, draft, dflash, dspark, mtp, ngram-cache, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, suffix\n"
                                                              "canonical keys: n_max,n_min,p_min,heads,ngram_size_n,ngram_size_m,ngram_min_hits,suffix_min_match_len,suffix_max_depth,suffix_corpus\n"
                                                              "MTP heads: heads=1 is the default; heads>1 and heads=0 (all model heads) are experimental\n"
                                                              "for comma-bearing string values, quote the value inside the stage payload for normal shell use\n"
                                                              "if argv is passed directly without shell unescaping, the parser also accepts escaped commas as \\,\n"
                                                              "examples: --spec-type mtp:n_max=1,p_min=0.0\n"
                                                              "          --model-draft draft.gguf --spec-type dflash:n_max=4\n"
                                                              "          --model-draft dflash2.gguf --spec-type dflash:n_max=7,p_min=auto\n"
                                                              "          --spec-type ngram-mod:n_max=64,n_min=2,ngram_size_n=8 --spec-type mtp:n_max=1,p_min=0.0\n"
                                                              "          --spec-type \"suffix:n_max=16,n_min=2,suffix_min_match_len=5,suffix_max_depth=64,suffix_corpus='/tmp/spec,type-corpus.json'\"\n"
                                                              "legacy --spec-stage, --draft-*, --spec-ngram-*, --suffix-* and -mtp flags are rejected" });
    options.push_back({ "*", "--spec-autotune",          "automatically tune speculative params to maximize tokens/sec" });
    options.push_back({ "*", "--spec-max-loss F",        "for p_min=auto (DFlash2): budget for the time that drafting may lose against decoding without it, as a fraction, plus one draft call for each request; the first 8 draft calls are not gated (default: 0.01)" });

    options.push_back({ "retrieval" });
    options.push_back({ "retrieval",   "       --context-file FNAME",   "file to load context from (repeat to specify multiple files)" });
    options.push_back({ "retrieval",   "       --chunk-size N",         "minimum length of embedded text chunks (default: %d)", params.chunk_size });
    options.push_back({ "retrieval",   "       --chunk-separator STRING",
                                                                        "separator between chunks (default: '%s')", params.chunk_separator.c_str() });

    options.push_back({ "passkey" });
    options.push_back({ "passkey",     "       --junk N",               "number of times to repeat the junk text (default: %d)", params.n_junk });
    options.push_back({ "passkey",     "       --pos N",                "position of the passkey in the junk text (default: %d)", params.i_pos });

    options.push_back({ "imatrix" });
    options.push_back({ "imatrix",     "-o,    --output FNAME",         "output file (default: '%s')", params.out_file.c_str() });
    options.push_back({ "imatrix",     "       --output-draft FNAME",   "paired draft output file (default: derived from --output)" });
    options.push_back({ "imatrix",     "-ofreq, --output-frequency N",   "output the imatrix every N iterations (default: %d)", params.n_out_freq });
    options.push_back({ "imatrix",     "       --save-frequency N",     "save an imatrix copy every N iterations (default: %d)", params.n_save_freq });
    options.push_back({ "imatrix",     "       --process-output",       "collect data for the output tensor (default: %s)", params.process_output ? "true" : "false" });
    options.push_back({ "imatrix",     "       --no-ppl",               "do not compute perplexity (default: %s)", params.compute_ppl ? "true" : "false" });
    options.push_back({ "imatrix",     "       --chunk N",              "start processing the input from chunk N (default: %d)", params.i_chunk });
    options.push_back({ "imatrix",     "       --output-tensor-name FNAME", "output tensor name for imatrix data (default: '%s')", params.output_tensor_name.c_str() });

    options.push_back({ "bench" });
    options.push_back({ "bench",       "-pps",                          "is the prompt shared across parallel sequences (default: %s)", params.is_pp_shared ? "true" : "false" });
    options.push_back({ "bench",       "-npp n0,n1,...",                "number of prompt tokens" });
    options.push_back({ "bench",       "-ntg n0,n1,...",                "number of text generation tokens" });
    options.push_back({ "bench",       "-npl n0,n1,...",                "number of parallel prompts" });
    options.push_back({ "bench",       "-nrep,  --n-repetitions N",     "number of repetitions (default: %d)", params.nrep });
    if (params.sweep_bench) {
        options.push_back({ "bench",   "        --sweep-stride N",       "measure every Nth sweep row (default: %d)", params.sweep_stride });
        options.push_back({ "bench",   "        --sweep-memory",         "report RSS high-water and sampled VRAM delta" });
    }
    options.push_back({ "bench",       "-wb,    --warmup-batch",         "run a warmup batch before measurement" });
    options.push_back({ "*",          "--threadpool",              "use a persistent threadpool for CPU graph compute instead of OpenMP fork-join (equiv --tpool 1, overrides --tpool)" });
    options.push_back({ "*",          "--tpool [N]",               "threadpool for batches with n_tokens >= N (default 32); smaller batches keep gbtt/OpenMP" });
    options.push_back({ "bench",       "       --output-format FORMAT",  "output format: md (Markdown table, default) or jsonl" });

    options.push_back({ "server" });
    options.push_back({ "server",      "       --host HOST",            "ip address to listen (default: %s)", params.hostname.c_str() });
    options.push_back({ "server",      "       --port PORT",            "port to listen (default: %d)", params.port });
    options.push_back({ "server",      "       --path PATH",            "path to serve static files from (default: %s)", params.public_path.c_str() });
    options.push_back({ "server",      "       --embedding, --embeddings", "restrict to only support embedding use case; use only with dedicated embedding models (default: %s)", params.embedding ? "enabled" : "disabled" });
    options.push_back({ "server",        "       --webui NAME",
                                                             "controls which webui to server:\n"
                                                            "- none: disable webui\n"
                                                            "- auto: default webui \n"
                                                            "- llamacpp: llamacpp webui \n"
                                                            "(default: auto)", });
    options.push_back({ "server",      "       --ui-mcp-proxy, --webui-mcp-proxy",          "experimental: whether to enable MCP CORS proxy - do not enable in untrusted environments (default: disabled)" });
    options.push_back({ "server",      "       --api-key KEY",          "API key to use for authentication (default: none)" });
    options.push_back({ "server",      "       --api-key-file FNAME",   "path to file containing API keys (default: none)" });
    options.push_back({ "server",      "       --ssl-key-file FNAME",   "path to file a PEM-encoded SSL private key" });
    options.push_back({ "server",      "       --ssl-cert-file FNAME",  "path to file a PEM-encoded SSL certificate" });
    options.push_back({ "server",      "-to,    --timeout N",            "server read/write timeout in seconds (default: %d)", params.timeout_read });
    options.push_back({ "server",      "       --threads-http N",       "number of threads used to process HTTP requests (default: %d)", params.n_threads_http });
    options.push_back({ "server",      "-spf,   --system-prompt-file FNAME",
                                                                         "set a file to load a system prompt (initial prompt of all slots), this is useful for chat applications" });
    options.push_back({ "server",      "       --log-format {text,json}",
                                                                        "log output format: json or text (default: text)" });
    options.push_back({ "server",      "       --metrics",              "enable prometheus compatible metrics endpoint (default: %s)", params.endpoint_metrics ? "enabled" : "disabled" });
    options.push_back({ "server",      "       --memory",               "enable the /memory endpoint reporting per-device memory use (default: %s)", params.endpoint_memory ? "enabled" : "disabled" });
    options.push_back({ "server",      "       --no-slots",             "disables slots monitoring endpoint (default: %s)", params.endpoint_slots ? "enabled" : "disabled" });
    options.push_back({ "server",      "       --slot-save-path PATH",  "path to save slot kv cache (default: disabled)" });
    options.push_back({ "server",      "       --chat-template JINJA_TEMPLATE",
                                                                        "set custom jinja chat template (default: template taken from model's metadata)\n"
                                                                        "only commonly used templates are accepted:\n"
                                                                        "https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template" });
    options.push_back({ "server",      "-sps,  --slot-prompt-similarity SIMILARITY",
                                                                        "how much the prompt of a request must match the prompt of a slot in order to use that slot (default: %.2f, 0.0 = disabled)\n", params.slot_prompt_similarity });
    options.push_back({ "server",      "       --lora-init-without-apply",     "load LoRA adapters without applying them (apply later via POST /lora-adapters) (default: %s)", params.lora_init_without_apply ? "enabled" : "disabled"});
    options.push_back({ "server",      "       --lora-alias NAME=ID[:SCALE][,...]", "requests with \"model\": NAME use these LoRA adapters (ids in --lora order, scale 1 by default;\n"
                                                                        "empty list = no adapter); can be repeated; an explicit \"lora\" field in the request wins" });
    options.push_back({ "server",      "       --send-done",                 "send 'done' signal to the client when generation is complete" });
    options.push_back({ "server",      "       --sql-save-file FNAME",       "save chat history to a SQLite database" });
    options.push_back({ "server",      "       --sqlite-zstd-ext-file FNAME",     "path to SQLite ZSTD extension for compression" });

#ifndef LOG_DISABLE_LOGS
    options.push_back({ "logging" });
    options.push_back({ "*",           "       --simple-io",            "use basic IO for better compatibility in subprocesses and limited consoles" });
    options.push_back({ "*",           "-ld,   --logdir LOGDIR",        "path under which to save YAML logs (no logging if unset)" });
    options.push_back({ "logging",     "       --log-test",             "Run simple logging test" });
    options.push_back({ "logging",     "       --log-disable",          "Disable trace logs" });
    options.push_back({ "logging",     "       --log-enable",           "Enable trace logs" });
    options.push_back({ "logging",     "       --log-file FNAME",       "Specify a log filename (without extension)" });
    options.push_back({ "logging",     "       --log-new",              "Create a separate new log file on start. "
                                                                        "Each log file will have unique name: \"<name>.<ID>.log\"" });
    options.push_back({ "logging",     "       --log-append",           "Don't truncate the old log file." });
#endif // LOG_DISABLE_LOGS

    options.push_back({ "cvector" });
    options.push_back({ "cvector",     "-o,    --output FNAME",         "output file (default: '%s')", params.cvector_outfile.c_str() });
    options.push_back({ "cvector",     "       --positive-file FNAME",  "positive prompts file, one prompt per line (default: '%s')", params.cvector_positive_file.c_str() });
    options.push_back({ "cvector",     "       --negative-file FNAME",  "negative prompts file, one prompt per line (default: '%s')", params.cvector_negative_file.c_str() });
    options.push_back({ "cvector",     "       --pca-batch N",          "batch size used for PCA. Larger batch runs faster, but uses more memory (default: %d)", params.n_pca_batch });
    options.push_back({ "cvector",     "       --pca-iter N",           "number of iterations used for PCA (default: %d)", params.n_pca_iterations });
    options.push_back({ "cvector",     "       --method {pca,mean}",    "dimensionality reduction method to be used (default: pca)" });

    options.push_back({ "export-lora" });
    options.push_back({ "export-lora", "-m,    --model",                "model path from which to load base model (default '%s')", params.model.c_str() });
    options.push_back({ "export-lora", "       --lora FNAME",           "path to LoRA adapter  (can be repeated to use multiple adapters)" });
    options.push_back({ "export-lora", "       --lora-scaled FNAME S",  "path to LoRA adapter with user defined scaling S  (can be repeated to use multiple adapters)" });
    options.push_back({ "export-lora", "-o,    --output FNAME",         "output file (default: '%s')", params.lora_outfile.c_str() });

    printf("usage: %s [options]\n", argv[0]);

    for (const auto & o : options) {
        if (!o.grp.empty()) {
            printf("\n%s:\n\n", o.grp.c_str());
            continue;
        }
        printf("  %-32s", o.args.c_str());
        if (o.args.length() > 30) {
            printf("\n%34s", "");
        }

        const auto desc = o.desc;
        size_t start = 0;
        size_t end = desc.find('\n');
        while (end != std::string::npos) {
            printf("%s\n%34s", desc.substr(start, end - start).c_str(), "");
            start = end + 1;
            end = desc.find('\n', start);
        }

        printf("%s\n", desc.substr(start).c_str());
    }
    printf("\n");
    if (!params.error_message.empty()) {
        fprintf(stderr, "%s\n", params.error_message.c_str());
    }
}

std::string gpt_params_get_system_info(const gpt_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.n_threads;
    if (params.n_threads_batch != -1) {
        os << " (n_threads_batch = " << params.n_threads_batch << ")";
    }
    if (params.n_threads_mtmd != -1) {
        os << " (n_threads_mtmd = " << params.n_threads_mtmd << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif
    os << " | OMP: " << common_omp_env_snapshot();
    os << " | OMP runtime: " << common_openmp_runtime_info();
    os << " | GGML CPU: " << common_ggml_cpu_env_snapshot();
    os << " | GGML CUDA: " << common_ggml_cuda_env_snapshot();

    return os.str();
}

static void common_minilog_callback(ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    // never suppress warnings or errors (CONT carries no level: still filter it, error
    // continuations rarely match the load-table patterns below)
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) {
        LOG_TEE("%s", text);
        return;
    }
    const char * skip_patterns[] = {
        "Setting default device in layer",
        "llama_model_loader: Dumping metadata",
        "llama_model_loader: - kv  ",
        "validate_override:",
        "load: printing all EOG",
        "load:   - ",
        "load: special tokens cache",
        "load: special_",
        "load: token to piece cache",
        "llm_load_print_meta:",
        "print_info:",
        "------------------- Layer sizes",
        "-------------------------------",
        // "llm_load_tensors:",
        "==========================",
        "merging up/gate in layer",
        "llama_concatenate_up_gate_exps:",
        "model has unused ",
        "Setting default ",
        "buffer type overriden to CPU",
    };
    for (const char * pat : skip_patterns) {
        if (strstr(text, pat) != nullptr) {
            return;
        }
    }
    int i = 0;
    while (text[i] == ' ' || text[i] == '\t') {
        i++;
    }
    // anchored at line start: only the load-table lines begin with these words,
    // error text merely mentioning them elsewhere still shows
    const char * skip_prefixes[] = {
        "Layer ",
        "Tensor ",
        "GPU ",
    };
    for (const char * pat : skip_prefixes) {
        if (strncmp(text + i, pat, strlen(pat)) == 0) {
            return;
        }
    }
    if (text[i] == ',' || text[i] == '(' || text[i] == ')'|| (text[i] >= '0' && text[i] <= '9')) {
        return;
    }
    LOG_TEE("%s", text);
}

void common_params_minilog(const gpt_params & params) {
    if (params.minilog) {
        llama_log_set(common_minilog_callback, nullptr);
    }
}

// ----------------------------------------------------------------------------
// token generation speed limiter (approximate, 0.25s quantum for fluid streaming)
// ----------------------------------------------------------------------------
void common_token_rate_limiter::consume(int n) {
    if (tps <= 0.0 || n <= 0) {
        return;
    }
    if (t_start_us == 0) {
        t_start_us = ggml_time_us();
        n_tokens = 0;
    }
    for (int k = 0; k < n; ++k) {
        ++n_tokens;
        const double expected_us = n_tokens * 1e6 / tps;
        const int64_t now = ggml_time_us();
        const int64_t elapsed = now - t_start_us;
        int64_t need = (int64_t) expected_us - elapsed;
        if (need > 0) {
            // sleep in up to 250 ms chunks so the limiter is updated every 0.25s
            while (need > 0) {
                const int64_t chunk = std::min<int64_t>(need, 250'000);
                std::this_thread::sleep_for(std::chrono::microseconds(chunk));
                need -= chunk;
            }
        }
    }
}

//
// String utils
//

std::string string_format(const char* fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string regex_escape(const std::string& s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$0");
}

std::string string_join(const std::vector<std::string>& values, const std::string& separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}


std::vector<std::string> string_split(const std::string& str, const std::string& delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::vector<std::string> string_split(const std::string& str, char delim) {
    std::vector<std::string> values;
    std::istringstream str_stream(str);
    std::string token;
    while (std::getline(str_stream, token, delim)) {
        std::string value;
        std::istringstream token_stream(token);
        token_stream >> value;
        values.push_back(value);
    }
    return values;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

static bool is_utf8_whitespace(uint8_t c) {
    // Basic ASCII whitespace
    if (c <= 0x7F) return isspace(c);
    // Else: Not whitespace (or you'd need a full Unicode table)
    return false;
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && is_utf8_whitespace(str[start])) {
        start++;
    }
    while (end > start && is_utf8_whitespace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

// could be improved to support more languages
std::string string_lower(const std::string& str) {
    std::string result = str;
    for (char& c : result) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c + ('a' - 'A'));
        }
    }
    return result;
}


void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return; // Avoid infinite loop if 'search' is an empty string
    }
    size_t pos = 0;
    while ((pos = s.find(search, pos)) != std::string::npos) {
        s.replace(pos, search.length(), replace);
        pos += replace.length();
    }
}

bool string_ends_with(const std::string_view& str, const std::string_view& suffix) {
    return str.size() >= suffix.size() && str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}
size_t string_find_partial_stop(const std::string_view& str, const std::string_view& stop) {
    if (!str.empty() && !stop.empty()) {
        const char text_last_char = str.back();
        for (int64_t char_index = stop.size() - 1; char_index >= 0; char_index--) {
            if (stop[char_index] == text_last_char) {
                const auto current_partial = stop.substr(0, char_index + 1);
                if (string_ends_with(str, current_partial)) {
                    return str.size() - char_index - 1;
                }
            }
        }
    }

    return std::string::npos;
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

std::string string_unescape(const std::string& str) {
    std::string result;
    result.reserve(2 * str.length());
    for (const auto c: str) {
        switch (c) {
        case '\n':
            result.append("\\n");
            break;
        case '\t':
            result.append("\\t");
            break;
        case '\r':
            result.append("\\r");
            break;
        default:
            result.append(1, c);
            break;
        }
    }
    return result;
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        fprintf(stderr, "%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            fprintf(stderr, "%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            fprintf(stderr, "%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        fprintf(stderr, "%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

std::vector<std::string> string_extract(const std::string& str, const char c, std::vector<size_t>& posi) {
    std::vector<std::string> extracts;
    auto pos = str.find(c);
    size_t count = 0;
    while (pos != std::string::npos) {
        if (count % 2 == 0) {
            // opening c
            posi.push_back(pos);
            ++count;
        } else {
            // closing c must be unescaped
            auto esc_pos = pos;
            size_t n_esc = 0;
            while ((esc_pos > 0) && (str[--esc_pos] == '\\')) {
                ++n_esc;
            }
            if (n_esc % 2 == 0) {
                extracts.push_back(str.substr(posi.back() + 1, pos - posi.back() - 1));
                string_process_escapes(extracts.back());
                posi.push_back(pos);
                ++count;
            }
        }
        pos = str.find(c, pos + 1);
    }
    return extracts;
}

bool string_is_found(const std::string& window, const std::string& str, size_t& pos) {
    if (str.empty()) {
        return false;
    }
    pos = window.find(str);
    return pos != std::string::npos;
}

void string_assign_append(std::string& dst, const std::string_view& sv, const std::string& str, const int32_t pos) {
    const int32_t margin = SSIZE(sv) - pos;
    if (margin > 0) {
        dst.assign(sv, pos).append(str);
    } else {
        dst.assign(str, -margin);
    }
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    std::u32string filename_utf32;
    try {
#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> converter;
#if defined(__clang__)
#    pragma clang diagnostic pop
#elif defined(__GNUC__)
#    pragma GCC diagnostic pop
#endif
        filename_utf32 = converter.from_bytes(filename);

        // If the reverse conversion mismatches, it means overlong UTF-8 sequences were used,
        // or invalid encodings were encountered. Reject such attempts
        std::string filename_reencoded = converter.to_bytes(filename_utf32);
        if (filename_reencoded != filename) {
            return false;
        }
    } catch (const std::exception &) {
        return false;
    }

    // Check for forbidden codepoints:
    // - Control characters
    // - Unicode equivalents of illegal characters
    // - UTF-16 surrogate pairs
    // - UTF-8 replacement character
    // - Byte order mark (BOM)
    // - Illegal characters: / \ : * ? " < > |
    for (char32_t c : filename_utf32) {
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == '/' || c == '\\' || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#ifdef _WIN32
static std::wstring utf8_to_wstring(const std::string& str) {
    if (str.empty()) {
        return std::wstring();
    }

    int size = MultiByteToWideChar(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0);

    if (size <= 0) {
        return std::wstring();
    }

    std::wstring wstr(size, 0);
    MultiByteToWideChar(CP_UTF8, 0, str.c_str(), (int)str.size(), &wstr[0], size);

    return wstr;
}
#endif

// returns true if successful, false otherwise
bool fs_create_directory_with_parents(const std::string & path) {
#ifdef _WIN32
    std::wstring wpath = utf8_to_wstring(path);

    // if the path already exists, check whether it's a directory
    const DWORD attributes = GetFileAttributesW(wpath.c_str());
    if ((attributes != INVALID_FILE_ATTRIBUTES) && (attributes & FILE_ATTRIBUTE_DIRECTORY)) {
        return true;
    }

    size_t pos_slash = 0;

    // process path from front to back, procedurally creating directories
    while ((pos_slash = path.find('\\', pos_slash)) != std::string::npos) {
        const std::wstring subpath = wpath.substr(0, pos_slash);
        const wchar_t * test = subpath.c_str();

        const bool success = CreateDirectoryW(test, NULL);
        if (!success) {
            const DWORD error = GetLastError();

            // if the path already exists, ensure that it's a directory
            if (error == ERROR_ALREADY_EXISTS) {
                const DWORD attributes = GetFileAttributesW(subpath.c_str());
                if (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY)) {
                    return false;
                }
            } else {
                return false;
            }
        }

        pos_slash += 1;
    }

    return true;
#else
    // if the path already exists, check whether it's a directory
    struct stat info;
    if (stat(path.c_str(), &info) == 0) {
        return S_ISDIR(info.st_mode);
    }

    size_t pos_slash = 1; // skip leading slashes for directory creation

    // process path from front to back, procedurally creating directories
    while ((pos_slash = path.find('/', pos_slash)) != std::string::npos) {
        const std::string subpath = path.substr(0, pos_slash);
        struct stat info;

        // if the path already exists, ensure that it's a directory
        if (stat(subpath.c_str(), &info) == 0) {
            if (!S_ISDIR(info.st_mode)) {
                return false;
            }
        } else {
            // create parent directories
            const int ret = mkdir(subpath.c_str(), 0755);
            if (ret != 0) {
                return false;
            }
        }

        pos_slash += 1;
    }

    return true;
#endif // _WIN32
}

std::string fs_get_cache_directory() {
    std::string cache_directory = "";
    auto ensure_trailing_slash = [](std::string p) {
        // Make sure to add trailing slash
        if (p.back() != DIRECTORY_SEPARATOR) {
            p += DIRECTORY_SEPARATOR;
        }
        return p;
    };
    if (getenv("LLAMA_CACHE")) {
        cache_directory = std::getenv("LLAMA_CACHE");
    } else {
#ifdef __linux__
        if (std::getenv("XDG_CACHE_HOME")) {
            cache_directory = std::getenv("XDG_CACHE_HOME");
        } else {
            cache_directory = std::getenv("HOME") + std::string("/.cache/");
        }
#elif defined(__APPLE__)
        cache_directory = std::getenv("HOME") + std::string("/Library/Caches/");
#elif defined(_WIN32)
        cache_directory = std::getenv("LOCALAPPDATA");
#endif // __linux__
        cache_directory = ensure_trailing_slash(cache_directory);
        cache_directory += "llama.cpp";
    }
    return ensure_trailing_slash(cache_directory);
}

std::string fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    std::string cache_directory = fs_get_cache_directory();
    const bool success = fs_create_directory_with_parents(cache_directory);
    if (!success) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory);
    }
    return cache_directory + filename;
}


// apply "general.sampling.*" GGUF metadata as defaults for sampling params the
// user did not explicitly set on the command line (same behavior as mainline)
static void llama_init_sampler_from_model(const llama_model * model, common_params_sampling & sparams) {
    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }
        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }
        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    if (!(config & COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, "general.sampling.sequence", buf, sizeof(buf)) > 0) {
            const auto sampler_names = string_split(std::string(buf), ";");
            if (!sampler_names.empty()) {
                sparams.samplers_sequence = llama_sampling_types_from_names(sampler_names, true);
            }
        }
    }

    get_int32("general.sampling.top_k",            sparams.top_k,           COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float("general.sampling.top_p",            sparams.top_p,           COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float("general.sampling.min_p",            sparams.min_p,           COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float("general.sampling.xtc_probability",  sparams.xtc_probability, COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float("general.sampling.xtc_threshold",    sparams.xtc_threshold,   COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float("general.sampling.temp",             sparams.temp,            COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32("general.sampling.penalty_last_n",   sparams.penalty_last_n,  COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float("general.sampling.penalty_repeat",   sparams.penalty_repeat,  COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32("general.sampling.mirostat",         sparams.mirostat,        COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float("general.sampling.mirostat_tau",     sparams.mirostat_tau,    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float("general.sampling.mirostat_eta",     sparams.mirostat_eta,    COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

void fp8_auto_warning(const llama_model * model, llama_fp8_precision precision) {
    if (precision == LLAMA_FP8_PRECISION_AUTO && llama_model_fp8_w8a8(model)) {
        fprintf(stderr, "warning: --fp8-precision auto: this file declares 8-bit activations or has FP8 input scales, so its FP8 tensors use W8A8 where a fast path exists. Use --fp8-precision w8a16 for exact-mode results\n");
    }
}

struct llama_context * common_create_context(struct llama_model * model, const gpt_params & params) {
    auto cparams = common_context_params_to_llama(params);

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (lctx == NULL) {
        fprintf(stderr, "%s: error: failed to create context with model '%s'\n", __func__, params.model.c_str());
        return nullptr;
    }

    for (auto [op, on_off] : params.offload_policy) {
        llama_set_offload_policy(lctx, op, on_off);
    }

    if (!params.reasoning_effort.empty() &&
            !llama_set_reasoning_effort(lctx, 0, params.reasoning_effort.c_str())) {
        fprintf(stderr, "%s: error: unsupported reasoning effort '%s'\n", __func__, params.reasoning_effort.c_str());
        llama_free(lctx);
        return nullptr;
    }

    if (!params.control_vectors.empty()) {
        LOG("================ Control vectors are being used to affect the model output!\n");
        const int32_t layer_start = params.control_vector_layer_start <= 0 ? 1 : params.control_vector_layer_start;
        const int32_t layer_end   = params.control_vector_layer_end   <= 0 ? llama_n_layer(model) : params.control_vector_layer_end;

        const auto cvec = llama_control_vector_load(params.control_vectors);
        if (cvec.n_embd == -1) {
            fprintf(stderr, "%s: error: failed to load control vectors\n", __func__);
            llama_free(lctx);
            return nullptr;
        }

        const int err = llama_control_vector_apply(lctx,
                                                   cvec.data.data(),
                                                   cvec.data.size(),
                                                   cvec.n_embd,
                                                   layer_start,
                                                   layer_end);
        if (err) {
            fprintf(stderr, "%s: error: failed to apply control vectors\n", __func__);
            llama_free(lctx);
            return nullptr;
        }
    }

    return lctx;
}

struct llama_init_result llama_init_from_gpt_params(gpt_params & params) {
    llama_init_result iparams;
#ifdef GGML_NUMA_SHARD

    if (params.numa == GGML_NUMA_STRATEGY_SHARD && ggml_numa_node_count() != 2) {
        fprintf(stderr, "%s: --numa shard supports exactly 2 NUMA nodes (found %d with allowed CPUs and memory); "
                "on a larger system, restrict the process to two nodes, e.g. numactl --cpunodebind=2,3\n",
                __func__, ggml_numa_node_count());
        return iparams;
    }
#endif

    if (params.cpu_power_set) {
        const cpu_power_info info = cpu_power_apply(params.cpu_affinity, { params.cpu_power_cap });
        if (info.applied) {
            LOG_INF("%s: CPU power %d%% -> %lld MHz on %d CPUs (%s)\n", __func__,
                    params.cpu_power_cap, (long long) info.target_mhz, info.n_cpus, info.backend.c_str());
        } else {
            LOG_WRN("%s: CPU power not applied: %s\n", __func__, info.message.c_str());
        }
    }

    auto mparams = common_model_params_to_llama(params);

    llama_model * model = nullptr;

    // CLI-managed OMP env must land before the first OpenMP parallel region
    common_apply_omp_env(params);
    // CLI-managed GGML CPU env must land before backend init / model load
    // (several vars are consumed once into statics)
    common_apply_ggml_cpu_env(params);
    // CLI-managed GGML CUDA env: device order must precede the first CUDA call
    common_apply_ggml_cuda_env(params);
    ggml_set_batch_thread_threshold(params.ggml_batch_thread_thresh.c_str());
    if (!params.hf_repo.empty() && !params.hf_file.empty()) {
        model = llama_load_model_from_hf(params.hf_repo.c_str(), params.hf_file.c_str(), params.model.c_str(), params.hf_token.c_str(), mparams);
    } else if (!params.model_url.empty()) {
        model = llama_load_model_from_url(params.model_url.c_str(), params.model.c_str(), params.hf_token.c_str(), mparams);
    } else {
        model = llama_model_load_from_file(params.model.c_str(), mparams);
    }

    if (model == NULL) {
        fprintf(stderr, "%s: error: failed to load model '%s'\n", __func__, params.model.c_str());
        return iparams;
    }

    llama_init_sampler_from_model(model, params.sparams);

    // a predictor-only MTP GGUF has no main blocks, so it cannot be the target model
    if (llama_model_mtp_package(model) == LLAMA_MTP_PACKAGE_COMPANION) {
        fprintf(stderr, "%s: error: '%s' is an MTP companion, pass it with -md instead\n",
                __func__, params.model.c_str());
        llama_free_model(model);
        return iparams;
    }

    const int32_t orig_n_batch  = params.n_batch;
    const int32_t orig_n_ubatch = params.n_ubatch;
    llama_context * lctx = common_create_context(model, params);
    if (lctx == NULL && common_oom_recovery_enabled(params)) {
        // Retry with smaller batch sizes so the compute buffers need less GPU memory.
        for (int attempt = 0; attempt < 128 && lctx == NULL; ++attempt) {
            const int32_t next_batch  = common_next_batch_size(params.n_batch);
            const int32_t next_ubatch = common_next_batch_size(params.n_ubatch);
            if (next_batch == 0 && next_ubatch == 0) {
                break;
            }
            if (next_batch > 0)  params.n_batch  = next_batch;
            if (next_ubatch > 0) params.n_ubatch = next_ubatch;
            fprintf(stderr, "%s: context creation failed, retrying with n_batch=%d n_ubatch=%d\n",
                    __func__, params.n_batch, params.n_ubatch);
            lctx = common_create_context(model, params);
        }
    }
    if (lctx == NULL) {
        fprintf(stderr, "%s: error: failed to create context with model '%s'\n", __func__, params.model.c_str());
        llama_free_model(model);
        return iparams;
    }
    llama_set_restore_batch(lctx, orig_n_batch, orig_n_ubatch);

    // opt-in pinning: -cm/-cr, or -ca resolved at parse into params.cpu_affinity
    common_cpu_affinity_apply(lctx, params.cpu_affinity, __func__);

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_lora_adapter_container loaded_la;
        loaded_la.path = la.path;
        loaded_la.scale = la.scale;
        loaded_la.adapter = llama_lora_adapter_init(model, la.path.c_str());
        if (loaded_la.adapter == nullptr) {
            fprintf(stderr, "%s: error: failed to apply lora adapter '%s'\n", __func__, la.path.c_str());
            llama_free(lctx);
            llama_free_model(model);
            return iparams;
        }
        iparams.lora_adapters.push_back(loaded_la); // copy to list of loaded adapters
    }
    if (!params.lora_init_without_apply) {
        llama_lora_adapters_apply(lctx, iparams.lora_adapters);
    }

    if (params.ignore_eos) {
        params.sparams.logit_bias[llama_token_eos(model)] = -INFINITY;
    }

    if (params.sparams.dry_penalty_last_n == -1) {
        LOG("%s: setting dry_penalty_last_n to ctx_size = %d\n", __func__, llama_n_ctx(lctx));
        params.sparams.dry_penalty_last_n = llama_n_ctx(lctx);
    }

    if (params.warmup) {
        LOG("warming up the model with an empty run\n");

        llama_set_warmup(lctx, true);

        std::vector<llama_token> tmp;
        llama_token bos = llama_token_bos(model);
        llama_token eos = llama_token_eos(model);
        // some models (e.g. T5) don't have a BOS token
        if (bos != -1) {
            tmp.push_back(bos);
        } else {
            tmp.push_back(eos);
        }
        if (llama_model_has_encoder(model)) {
            llama_encode(lctx, llama_batch_get_one(tmp.data(), tmp.size(), 0, 0));
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            llama_decode(lctx, llama_batch_get_one(tmp.data(), std::min(tmp.size(), (size_t) params.n_batch), 0, 0));
        }
        llama_kv_cache_clear(lctx);
        llama_synchronize(lctx);
        llama_reset_timings(lctx);
        llama_set_warmup(lctx, false);
    }

    iparams.model   = model;
    iparams.context = lctx;
    return iparams;
}

void llama_lora_adapters_apply(struct llama_context * ctx, std::vector<llama_lora_adapter_container> & lora_adapters) {
    llama_lora_adapter_clear(ctx);
    for (auto & la : lora_adapters) {
        if (la.scale != 0.0f) {
            llama_lora_adapter_set(ctx, la.adapter, la.scale);
        }
    }
}

static ggml_type kv_cache_type_from_str(const std::string & s) {
    if (s == "f32") {
        return GGML_TYPE_F32;
    }
    if (s == "f16") {
        return GGML_TYPE_F16;
    }
    if (s == "bf16") {
        return GGML_TYPE_BF16;
    }
    if (s == "q8_0") {
        return GGML_TYPE_Q8_0;
    }
    if (s == "q4_0") {
        return GGML_TYPE_Q4_0;
    }
    if (s == "q4_1") {
        return GGML_TYPE_Q4_1;
    }
    if (s == "iq4_nl") {
        return GGML_TYPE_IQ4_NL;
    }
    if (s == "q5_0") {
        return GGML_TYPE_Q5_0;
    }
    if (s == "q5_1") {
        return GGML_TYPE_Q5_1;
    }
    if (s == "q6_0") {
        return GGML_TYPE_Q6_0;
    }
    if (s == "q6_1") {
        return GGML_TYPE_Q6_1;
    }
    if (s == "q8_KV") {
        return GGML_TYPE_Q8_KV;
    }

    throw std::runtime_error("Invalid cache type: " + s);
}

static std::pair<int, int> get_batch_ubatch(const gpt_params & params) {
    int n_batch = params.n_batch;
    int n_ubatch = params.n_ubatch;
    if (params.n_ctx > 0) {
        n_batch = std::min(n_batch, params.n_ctx);
    }
    n_ubatch = std::min(n_batch, n_ubatch);
    return {n_batch, n_ubatch};
}

static ggml_type parse_ggml_type(const char * arg) {
    for (int j = 0; j < GGML_TYPE_COUNT; ++j) {
        auto type = ggml_type(j);
        const auto * name = ggml_type_name(type);
        if (name && strcmp(arg, name) == 0) {
            return type;
        }
    }
    return GGML_TYPE_COUNT;
}

struct llama_model_params common_model_params_to_llama(const gpt_params & params) {
    auto mparams = llama_model_default_params();
    mparams.devices = params.devices.c_str();
    mparams.kv_devices = params.kv_devices.c_str();

#if defined(GGML_USE_CUDA)
    // Apply --poller-warmup-fma / --poller-ping-fma-amplitude per-GPU FMA arrays BEFORE the FMA warmup is
    // enabled in the context params below, so set_poller_warmup_fma(true) logs the effective
    // values (previously it logged the defaults because the sync tickle ran first).
    if (!params.poller_warmup_fma_strength.empty()) {
        ggml_backend_cuda_set_poller_warmup_fma_strength(params.poller_warmup_fma_strength.data(), params.poller_warmup_fma_strength.size());
    }
    if (!params.poller_ping_fma_amplitude.empty()) {
        ggml_backend_cuda_set_poller_ping_fma_amplitude(params.poller_ping_fma_amplitude.data(), params.poller_ping_fma_amplitude.size());
    }
    if (!params.poller_ping_mma_amplitude.empty()) {
        ggml_backend_cuda_set_poller_ping_mma_amplitude(params.poller_ping_mma_amplitude.data(), params.poller_ping_mma_amplitude.size());
    }
    if (!params.poller_ping_mem_amplitude.empty()) {
        ggml_backend_cuda_set_poller_ping_mem_amplitude(params.poller_ping_mem_amplitude.data(), params.poller_ping_mem_amplitude.size());
    }
    // Apply --poller-sync per-GPU intervals (the event-tickle cuda-param was removed in favor of
    // this flag). poller-sync: per-device event record+sync interval(s) in ms (0 = off).
    // Decoupled from shark/poller-warmup-fma/poller-nvapi: it only runs the lightweight tickle
    // thread, it does not enable the heartbeat warmup (that is --poller-warmup-fma's job).
    if (!params.poller_sync_interval_ms.empty()) {
        ggml_backend_cuda_set_poller_sync(params.poller_sync_interval_ms.data(), (int) params.poller_sync_interval_ms.size());
    }
#endif

    if (params.n_gpu_layers != -1) {
        mparams.n_gpu_layers = params.n_gpu_layers;
    }
    mparams.mla             = params.mla_attn;
    mparams.dry_run         = params.dry_run;
    mparams.rpc_servers     = params.rpc_servers.c_str();
    mparams.main_gpu        = params.main_gpu;
    mparams.max_gpu_per_split = params.max_gpu_per_split;
    mparams.split_adjust_step_frequency = params.split_adjust_step_frequency;
    mparams.split_adjust_vram_aware = params.split_adjust_vram_aware;
    mparams.split_adjust_not_used = params.split_adjust_not_used;
    mparams.split_tensor_split_factor = params.split_tensor_split_factor;
    mparams.split_vram_free_factor = params.split_vram_free_factor;
    mparams.split_usage_penalty_factor = params.split_usage_penalty_factor;
    mparams.split_vram_reserve_factor = params.split_vram_reserve_factor;
    mparams.split_granularity = params.split_granularity;
    mparams.ncmoe           = params.ncmoe;
    mparams.fit             = params.fit;
    mparams.fit_margin      = params.fit_margin;
    mparams.worst_graph_tokens = params.worst_graph_tokens;
    mparams.type_k          = kv_cache_type_from_str(params.cache_type_k);
    mparams.type_v          = kv_cache_type_from_str(params.cache_type_v);
    mparams.idx_type_k      = kv_cache_type_from_str(params.indexer_cache_type_k);
    mparams.type_k_first    = kv_cache_type_from_str(params.type_k_first);
    mparams.type_k_last     = kv_cache_type_from_str(params.type_k_last );
    mparams.type_v_first    = kv_cache_type_from_str(params.type_v_first);
    mparams.type_v_last     = kv_cache_type_from_str(params.type_v_last );
    if (!params.extra_output_type.empty()) {
        mparams.extra_output_type = parse_ggml_type(params.extra_output_type.c_str());
    }
    mparams.n_k_first       = params.n_k_first;
    mparams.n_k_last        = params.n_k_last;
    mparams.n_v_first       = params.n_v_first;
    mparams.n_v_last        = params.n_v_last;
    mparams.max_ctx_size    = params.n_ctx;
    mparams.offload_kqv     = !params.no_kv_offload;
    mparams.n_seq_max       = params.n_parallel;
    mparams.n_ubatch        = get_batch_ubatch(params).second;
    mparams.amb             = params.attn_max_batch;
    mparams.split_mode      = params.split_mode;
    mparams.tensor_split    = params.tensor_split;
    mparams.tensor_split_strict = params.tensor_split_strict;
    mparams.use_mmap        = params.use_mmap;
    mparams.use_mlock       = params.use_mlock;
    mparams.check_tensors   = params.check_tensors;
    mparams.repack_tensors  = params.repack_tensors;
    mparams.moe_cache_async = params.moe_cache_async;
    if (params.repack_tensors && params.moe_cache_async) {
        LLAMA_LOG_WARN("gpt_params: --moe-cache-async keeps routed expert tensors in their file layout; -rtr still repacks other host tensors\n");
    }
    mparams.split_output_tensor = params.split_output_tensor;
    mparams.split_output_tensor_subset = params.split_output_tensor_subset < 0 ? params.split_output_tensor : params.split_output_tensor_subset;
    if (params.split_output_tensor_subset != 0 && params.split_output_tensor == 0) {
        LLAMA_LOG_WARN("gpt_params: -sot-s requires -sot, disabling the output logits subset split\n");
        mparams.split_output_tensor_subset = 0;
    }
    mparams.output_subset_host = params.output_subset_host;
    if (params.output_subset_host && !params.allow_subset) {
        LLAMA_LOG_WARN("gpt_params: -soh requires the allowlist output logits subset, ignoring -soh (pass --allowlist-subset)\n");
        mparams.output_subset_host = false;
    }
    mparams.use_thp         = params.use_thp;
    mparams.validate_quants = params.validate_quants;
    mparams.merge_qkv       = params.merge_qkv;
    mparams.merge_up_gate_exps = params.merge_up_gate_exps;
    mparams.mtp             = params.has_mtp || params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
    mparams.dsa             = params.dsa;
    mparams.nvfp4_precision = params.nvfp4_precision;
    mparams.fp8_precision = params.fp8_precision;
    mparams.flash_attn      = params.flash_attn;
    mparams.defer_experts   = params.defer_experts;
    mparams.defer_ple       = params.defer_ple;
    mparams.ngram_file      = params.ngram_file.empty() ? nullptr : params.ngram_file.c_str();
    mparams.swa_compress    = params.swa_compress;
    mparams.token_embd_path    = params.token_embd_path.empty()    ? nullptr : params.token_embd_path.c_str();
    mparams.output_weight_path = params.output_weight_path.empty() ? nullptr : params.output_weight_path.c_str();
    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }
    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }
    if (!mparams.flash_attn && ggml_is_quantized(mparams.type_v)) {
        throw std::runtime_error("Quantized V cache cannot be used without flash attention");
    }
    if (!params.fit_margin_array.empty()) {
        GGML_ASSERT(params.fit_margin_array.size() % 2 == 0 && "Fit margin array does not have even number of elements");
        GGML_ASSERT(params.fit_margin_array[params.fit_margin_array.size()-2] == -1 && "Fit margin array is not correctly terminated");
        mparams.fit_margin_array = params.fit_margin_array.data();
    }

    return mparams;
}

static ggml_type ggml_type_from_str(const std::string & s) {
    if (s == "f32") {
        return GGML_TYPE_F32;
    }
    if (s == "f16") {
        return GGML_TYPE_F16;
    }
    if (s == "bf16") {
        return GGML_TYPE_BF16;
    }
    if (s == "q8_0") {
        return GGML_TYPE_Q8_0;
    }
    throw std::runtime_error("Invalid graph reduce type: " + s);
}

void common_check_v_cache_types(const llama_context_params & cparams) {
    if (cparams.flash_attn) {
        return;
    }
    if (ggml_is_quantized(cparams.type_v) ||
        (ggml_is_quantized(cparams.type_v_first) && cparams.n_v_first > 0) ||
        (ggml_is_quantized(cparams.type_v_last)  && cparams.n_v_last  > 0)) {
        throw std::runtime_error("Quantized V cache cannot be used without flash attention");
    }
}

bool common_oom_recovery_enabled(const gpt_params & params) {
#ifdef GGML_USE_CUDA
    return ggml_backend_cuda_oom_recovery_enabled(params.cuda_params.empty() ? nullptr : params.cuda_params.c_str());
#else
    (void) params;
    return false;
#endif
}

static ggml_type checkpoint_state_type_from_str(const std::string & s) {
    if (s == "f32") {
        return GGML_TYPE_F32;
    }
    if (s == "bf16") {
        return GGML_TYPE_BF16;
    }
    if (s == "f16") {
        return GGML_TYPE_F16;
    }
    if (s == "q8_0") {
        return GGML_TYPE_Q8_0;
    }
    throw std::runtime_error("Invalid checkpoint state type: " + s);
}

struct llama_context_params common_context_params_to_llama(const gpt_params & params) {
    auto cparams = llama_context_default_params();

    auto [n_batch, n_ubatch] = get_batch_ubatch(params);

    cparams.n_ctx             = params.n_ctx;
    cparams.moe_cache_size    = params.moe_cache_size;
    cparams.moe_cache_layers  = params.moe_cache_layers;
    cparams.moe_cache_policy  = params.moe_cache_policy;
    cparams.moe_cache_cpu_share = (float) params.moe_cache_cpu_share;
    cparams.moe_cache_async   = params.moe_cache_async;
    if (cparams.moe_cache_async) {
        // the async hybrid executor always uses the plain LRU bank and runs
        // current misses on the CPU, so classlru and CPU-share slots are void
        llama_moe_cache_policy_detail::normalize_async_cache_options(
                cparams.moe_cache_policy, cparams.moe_cache_cpu_share);
    }
    cparams.n_seq_max         = params.n_parallel;
    cparams.n_batch           = n_batch;
    cparams.n_ubatch          = n_ubatch;
    cparams.n_threads         = params.n_threads;
    cparams.n_threads_batch   = params.n_threads_batch == -1 ? params.n_threads : params.n_threads_batch;
    cparams.cpu_affinity      = params.cpu_affinity.empty() ? nullptr : params.cpu_affinity.data();
    cparams.n_cpu_affinity    = (int32_t) params.cpu_affinity.size();
    cparams.seed              = params.seed;
    cparams.logits_all        = params.logits_all;
    cparams.embeddings        = params.embedding;
    cparams.worst_case_tokens = params.worst_graph_tokens;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.defrag_thold      = params.defrag_thold;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.flash_attn        = params.flash_attn;
    cparams.mla_attn          = params.mla_attn;
    cparams.attn_max_batch    = params.attn_max_batch;
    cparams.fused_moe_up_gate = params.fused_moe_up_gate;
    cparams.grouped_expert_routing = params.grouped_expert_routing;
    cparams.fused_up_gate     = params.fused_up_gate;
    cparams.fused_mmad        = params.fused_mmad;
    cparams.rope_cache        = params.rope_cache;
    cparams.graph_reuse       = params.graph_reuse;
    cparams.dsa               = params.dsa;
    cparams.fused_idx_topk    = params.fused_idx_topk;
    cparams.swa_compress      = params.swa_compress;
    cparams.swa_split         = params.swa_split;
    cparams.force_experts_offload_device = params.feod;
    cparams.dsv41_replay_keep = params.dsv41_replay_keep;
    cparams.dsv4_legacy_state = params.dsv4_legacy_state;
    cparams.dsa_top_k         = params.dsa_top_k;
    cparams.k_cache_hadamard  = params.k_cache_hadamard;
    cparams.v_cache_hadamard  = params.v_cache_hadamard;
    cparams.split_mode_tensor_parallel_scheduling = params.split_mode_tensor_parallel_scheduling;
    //cparams.split_mode_f16    = params.split_mode_f16;
    cparams.scheduler_async   = params.scheduler_async;
    cparams.sched_max_copies  = params.sched_max_copies;
    cparams.threadpool        = params.threadpool;
    cparams.tpool_threshold   = params.threadpool ? 1 : params.tpool_threshold;
    cparams.min_experts       = params.min_experts;
    cparams.thresh_experts    = params.thresh_experts;
    cparams.only_active_experts = params.only_active_exps;
    cparams.prefetch_experts  = params.prefetch_experts;
    cparams.prefetch_experts_threads = params.prefetch_experts_threads;
    cparams.max_extra_alloc   = params.max_extra_alloc_MiB;
    cparams.mtp               = params.has_mtp || params.speculative.has_stage_type(COMMON_SPECULATIVE_TYPE_MTP);
    cparams.mtp_op_type      = MTP_OP_NONE;

    cparams.type_k = kv_cache_type_from_str(params.cache_type_k);
    cparams.type_v = kv_cache_type_from_str(params.cache_type_v);
    cparams.idx_type_k = kv_cache_type_from_str(params.indexer_cache_type_k);
    cparams.type_reduce = ggml_type_from_str(params.reduce_type);
    cparams.type_graph_attn = ggml_type_from_str(params.graph_attn_precision);
    cparams.checkpoint_state_type = checkpoint_state_type_from_str(params.ctx_checkpoint_type);
    cparams.type_k_first    = kv_cache_type_from_str(params.type_k_first);
    cparams.type_k_last     = kv_cache_type_from_str(params.type_k_last );
    cparams.type_v_first    = kv_cache_type_from_str(params.type_v_first);
    cparams.type_v_last     = kv_cache_type_from_str(params.type_v_last );
    cparams.n_k_first       = params.n_k_first;
    cparams.n_k_last        = params.n_k_last;
    cparams.n_v_first       = params.n_v_first;
    cparams.n_v_last        = params.n_v_last;
    common_check_v_cache_types(cparams);

    if (!params.offload_policy.empty()) cparams.offload_policy = (void *)&params.offload_policy;
    if (!params.cuda_params.empty()) {
        cparams.cuda_params = (void *)params.cuda_params.data();
#if defined(GGML_USE_CUDA)
        // Set CUDA_SCALE_LAUNCH_QUEUES before buffer type init (must be called before ggml_backend_cuda_buffer_type)
        size_t pos = params.cuda_params.find("cslq=");
        if (pos != std::string::npos) {
            size_t start = pos + 5;
            size_t end = params.cuda_params.find(",", start);
            std::string cslq = params.cuda_params.substr(start, end - start);
            if (!cslq.empty()) {
                ggml_backend_cuda_set_cslq(cslq.c_str());
            }
        }
#endif
    }

    // Legacy GPU clock elevation via external gpu_poller.exe (Windows only, --shark)
    // In-process NVAPI poller is independent and gated by --poller-nvapi.
#if defined(_WIN32) && defined(GGML_USE_CUDA)
    if (params.shark_enable) {
        g_shark_path = params.shark_path;
        g_shark_args = params.shark_args;
        g_shark_interval_ms = params.shark_interval_ms;
        g_shark_temp_limit  = params.shark_temp_limit;
        // Decide the temp guard once here, before any decode: keeps the
        // NVAPI query off the token-generation path entirely.
        g_shark_temp_ok = check_gpu_temp_ok();
        if (!g_shark_temp_ok) {
            fprintf(stderr, "shark: GPU temperature too high, not launching poller\n");
        }
        cparams.shark_callback = common_shark_callback;
        cparams.shark_callback_data = nullptr; // uses globals
    }
    // Resolve --poller-temps into (pause, resume). Empty => defaults 85,75; a
    // single value N => pause = N, resume = N - 10 (hysteresis); two values =>
    // pause,resume verbatim. A 0 pause temp disables heat protection.
    int poller_pause_temp  = 85;
    int poller_resume_temp = 75;
    if (params.poller_temps.size() == 1) {
        poller_pause_temp  = params.poller_temps[0];
        poller_resume_temp = params.poller_temps[0] - 10;
    } else if (params.poller_temps.size() >= 2) {
        poller_pause_temp  = params.poller_temps[0];
        poller_resume_temp = params.poller_temps[1];
    }
    if (params.poller_nvapi_enable) {
        llama_nvapi_poller_set_interval(params.poller_nvapi_interval_ms.data(), (int) params.poller_nvapi_interval_ms.size());
        // Per-card heat protection thresholds (--poller-temps): the poller
        // self-pauses to protect the cards during long generations.
        llama_nvapi_poller_set_temp_limits(poller_pause_temp, poller_resume_temp);
        llama_nvapi_poller_set_monitor_only(false);
        bool any = false;
        for (int v : params.poller_nvapi_interval_ms) {
            if (v > 0) any = true;
        }
        if (any) {
            llama_nvapi_poller_set_enabled(true);
        } else {
            // --poller-nvapi 0: all intervals off, poller disabled.
            llama_nvapi_poller_set_enabled(false);
            fprintf(stderr, "poller-nvapi: all intervals are 0, poller disabled\n");
        }
    } else if (!params.poller_warmup_fma_strength.empty() || !params.poller_warmup_mma_strength.empty() || !params.poller_activity_mma_strength.empty() ||
               !params.poller_activity_fma_strength.empty() || !params.poller_warmup_mem_bursts.empty() ||
               !params.poller_activity_mem_bursts.empty() || !params.poller_ping_mem_amplitude.empty() || !params.poller_ping_mma_amplitude.empty() ||
               !params.poller_sync_interval_ms.empty() || !params.poller_ping_mem_interval_ms.empty() || !params.poller_ping_fma_interval_ms.empty() ||
               !params.poller_ping_mma_interval_ms.empty()) {
        // Clock-elevation flags without --poller-nvapi: run the poller in monitor-only
        // mode so the warmup / probe / tickle / ping threads consume the published
        // per-card heat state as their skip mask (every launch path honors
        // ggml_cuda_poller_skip: warmup-fma, warmup-mma, warmup-mem, activity-fma,
        // activity-mma, poller-sync, and the ping-mem/ping-fma ping threads).
        llama_nvapi_poller_set_interval(params.poller_nvapi_interval_ms.data(), (int) params.poller_nvapi_interval_ms.size());
        llama_nvapi_poller_set_temp_limits(poller_pause_temp, poller_resume_temp);
        llama_nvapi_poller_set_monitor_only(true);
        llama_nvapi_poller_set_enabled(true);
    }
    if (!params.poller_warmup_fma_strength.empty()) {
        // Enable the CUDA heartbeat warmup (--poller-warmup-fma). Decoupled from --poller-sync: that flag
        // only drives the event tickle, this alone starts the FMA warmup.
        ggml_backend_cuda_set_poller_warmup_fma(true); // logs each WDDM GPU with its effective FMA
    }
    if (!params.poller_warmup_interval.empty()) {
        // Token interval between warmup bursts (--poller-warmup-interval). Applies to all three
        // warmups (mma/fma/mem): each GPU fires on every N-th TG batch instead of every batch.
        ggml_backend_cuda_set_poller_warmup_interval(params.poller_warmup_interval.data(), (int) params.poller_warmup_interval.size());
    }
    if (!params.poller_warmup_start.empty()) {
        // First TG token at which the warmup burst fires (--poller-warmup-start). Applies to all
        // three warmups (mma/fma/mem): each GPU first fires on the N-th TG batch of a phase.
        ggml_backend_cuda_set_poller_warmup_start(params.poller_warmup_start.data(), (int) params.poller_warmup_start.size());
    }
    if (!params.poller_warmup_fma_strength.empty() || !params.poller_activity_fma_strength.empty() || !params.poller_ping_fma_interval_ms.empty()) {
        // Occupancy % of the poller FMA kernels (--poller-fma-occupancy): direct percentage
        // 0..100 (0 = disabled, 100 = full grid). Any FMA poller (warmup / activity / ping)
        // uses the default 50 unless the flag is given explicitly.
        ggml_backend_cuda_set_poller_fma_occupancy(params.poller_fma_occupancy.data(), (int) params.poller_fma_occupancy.size(), GGML_POLLER_FMA_OCCUPANCY_DEFAULT);
    }
    if (!params.poller_warmup_mma_strength.empty() || !params.poller_activity_mma_strength.empty() || !params.poller_ping_mma_interval_ms.empty()) {
        // Occupancy % of the poller MMA kernels (--poller-mma-occupancy): direct percentage
        // 0..100 (0 = disabled, 100 = full grid). Any MMA poller (warmup / activity / ping)
        // uses the default 50 unless the flag is given explicitly.
        ggml_backend_cuda_set_poller_mma_occupancy(params.poller_mma_occupancy.data(), (int) params.poller_mma_occupancy.size(), GGML_POLLER_MMA_OCCUPANCY_DEFAULT);
    }
    if (!params.poller_warmup_mem_bursts.empty() || !params.poller_activity_mem_bursts.empty() || !params.poller_ping_mem_interval_ms.empty()) {
        // L2 occupancy % of the poller mem companion (--poller-mem-occupancy): direct
        // percentage 0..100 (0 = disabled, 100 = full 2 MiB buffer). Any mem poller
        // (warmup / activity / ping) uses the default 25 unless the flag is given explicitly.
        ggml_backend_cuda_set_poller_mem_occupancy(params.poller_mem_occupancy.data(), (int) params.poller_mem_occupancy.size(), GGML_POLLER_MEM_OCCUPANCY_DEFAULT);
    }
    if (!params.poller_warmup_mem_bursts.empty()) {
        // Decode-gated mem-clock companion (--poller-warmup-mem): fires the mem burst on each
        // enabled WDDM GPU at every TG batch, mirroring the warmup-fma cadence.
        ggml_backend_cuda_set_poller_warmup_mem(params.poller_warmup_mem_bursts.data(), (int) params.poller_warmup_mem_bursts.size());
    }
    if (!params.poller_activity_fma_strength.empty()) {
        // Decode-solicited FMA probe (--poller-activity-fma): fires a short burst on each
        // WDDM GPU that actually receives compute in the current TG batch.
        ggml_backend_cuda_set_poller_activity_fma(params.poller_activity_fma_strength.data(), (int) params.poller_activity_fma_strength.size());
    }
    if (!params.poller_warmup_mma_strength.empty()) {
        // Tensor-core HMMA warmup (--poller-warmup-mma): same decode-gated cadence as --poller-warmup-fma
        // but with tensor-core MMA instructions (~1000x FLOPs per instruction), so
        // the same wall-clock burst is a far denser power pulse. Pre-Volta cards
        // fall back to scalar FFMA inside the kernel.
        ggml_backend_cuda_set_poller_warmup_mma(params.poller_warmup_mma_strength.data(), (int) params.poller_warmup_mma_strength.size());
    }
    if (!params.poller_activity_mma_strength.empty()) {
        // Decode-solicited HMMA probe (--poller-activity-mma): fires a short tensor-core burst
        // on each WDDM GPU that actually receives compute in the current TG batch
        // (like --poller-activity-fma, but ~1000x denser per ms).
        ggml_backend_cuda_set_poller_activity_mma(params.poller_activity_mma_strength.data(), (int) params.poller_activity_mma_strength.size());
    }
    if (!params.poller_activity_mem_bursts.empty()) {
        // Decode-solicited mem burst (--poller-activity-mem): fires a short mem-clock burst on each
        // WDDM GPU that actually receives compute in the current TG batch (mem companion to
        // --poller-activity-fma).
        ggml_backend_cuda_set_poller_activity_mem(params.poller_activity_mem_bursts.data(), (int) params.poller_activity_mem_bursts.size());
    }
    if (!params.poller_ping_mem_interval_ms.empty()) {
        // Autonomous mem-clock stream (--poller-ping-mem). Decoupled from --poller-nvapi: that
        // poller only does NVAPI temps + P-state forcing, this supplies the load.
        ggml_backend_cuda_set_poller_ping_mem(params.poller_ping_mem_interval_ms.data(), (int) params.poller_ping_mem_interval_ms.size());
    }
    if (!params.poller_ping_fma_interval_ms.empty()) {
        // Autonomous FMA ping (--poller-ping-fma), the core-clock FMA half of the ping load.
        ggml_backend_cuda_set_poller_ping_fma(params.poller_ping_fma_interval_ms.data(), (int) params.poller_ping_fma_interval_ms.size());
    }
    if (!params.poller_ping_mma_interval_ms.empty()) {
        // Autonomous tensor-core (HMMA) ping (--poller-ping-mma), the core-clock MMA half of
        // the ping load; shares the --poller-ping-fma thread.
        ggml_backend_cuda_set_poller_ping_mma(params.poller_ping_mma_interval_ms.data(), (int) params.poller_ping_mma_interval_ms.size());
    }
#endif

    return cparams;
}

#ifdef LLAMA_USE_CURL

static bool starts_with(const std::string & str, const std::string & prefix) {
    // While we wait for C++20's std::string::starts_with...
    return str.rfind(prefix, 0) == 0;
}

static bool llama_download_file(const std::string & url, const std::string & path, const std::string & hf_token) {

    // Initialize libcurl
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), &curl_easy_cleanup);
    if (!curl) {
        fprintf(stderr, "%s: error initializing libcurl\n", __func__);
        return false;
    }

    bool force_download = false;

    // Set the URL, allow to follow http redirection
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);

    // Check if hf-token or bearer-token was specified
    if (!hf_token.empty()) {
      std::string auth_header = "Authorization: Bearer ";
      auth_header += hf_token.c_str();
      struct curl_slist *http_headers = NULL;
      http_headers = curl_slist_append(http_headers, auth_header.c_str());
      curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, http_headers);
    }

#if defined(_WIN32)
    // CURLSSLOPT_NATIVE_CA tells libcurl to use standard certificate store of
    //   operating system. Currently implemented under MS-Windows.
    curl_easy_setopt(curl.get(), CURLOPT_SSL_OPTIONS, CURLSSLOPT_NATIVE_CA);
#endif

    // Check if the file already exists locally
    struct stat model_file_info;
    auto file_exists = (stat(path.c_str(), &model_file_info) == 0);

    // If the file exists, check its JSON metadata companion file.
    std::string metadata_path = path + ".json";
    nlohmann::json metadata;
    std::string etag;
    std::string last_modified;

    if (file_exists) {
        // Try and read the JSON metadata file (note: stream autoclosed upon exiting this block).
        std::ifstream metadata_in(metadata_path);
        if (metadata_in.good()) {
            try {
                metadata_in >> metadata;
                fprintf(stderr, "%s: previous metadata file found %s: %s\n", __func__, metadata_path.c_str(), metadata.dump().c_str());
                if (metadata.contains("url") && metadata.at("url").is_string()) {
                    auto previous_url = metadata.at("url").get<std::string>();
                    if (previous_url != url) {
                        fprintf(stderr, "%s: Model URL mismatch: %s != %s\n", __func__, url.c_str(), previous_url.c_str());
                        return false;
                    }
                }
                if (metadata.contains("etag") && metadata.at("etag").is_string()) {
                    etag = metadata.at("etag");
                }
                if (metadata.contains("lastModified") && metadata.at("lastModified").is_string()) {
                    last_modified = metadata.at("lastModified");
                }
            } catch (const nlohmann::json::exception & e) {
                fprintf(stderr, "%s: error reading metadata file %s: %s\n", __func__, metadata_path.c_str(), e.what());
                return false;
            }
        }
    } else {
        fprintf(stderr, "%s: no previous model file found %s\n", __func__, path.c_str());
    }

    // Send a HEAD request to retrieve the etag and last-modified headers
    struct llama_load_model_from_url_headers {
        std::string etag;
        std::string last_modified;
    };
    llama_load_model_from_url_headers headers;
    {
        typedef size_t(*CURLOPT_HEADERFUNCTION_PTR)(char *, size_t, size_t, void *);
        auto header_callback = [](char * buffer, size_t /*size*/, size_t n_items, void * userdata) -> size_t {
            llama_load_model_from_url_headers *headers = (llama_load_model_from_url_headers *) userdata;

            static std::regex header_regex("([^:]+): (.*)\r\n");
            static std::regex etag_regex("ETag", std::regex_constants::icase);
            static std::regex last_modified_regex("Last-Modified", std::regex_constants::icase);

            std::string header(buffer, n_items);
            std::smatch match;
            if (std::regex_match(header, match, header_regex)) {
                const std::string & key = match[1];
                const std::string & value = match[2];
                if (std::regex_match(key, match, etag_regex)) {
                    headers->etag = value;
                } else if (std::regex_match(key, match, last_modified_regex)) {
                    headers->last_modified = value;
                }
            }
            return n_items;
        };

        curl_easy_setopt(curl.get(), CURLOPT_NOBODY, 1L); // will trigger the HEAD verb
        curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 1L); // hide head request progress
        curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION, static_cast<CURLOPT_HEADERFUNCTION_PTR>(header_callback));
        curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &headers);

        CURLcode res = curl_easy_perform(curl.get());
        if (res != CURLE_OK) {
            fprintf(stderr, "%s: curl_easy_perform() failed: %s\n", __func__, curl_easy_strerror(res));
            return false;
        }

        long http_code = 0;
        curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
        if (http_code != 200) {
            // HEAD not supported, we don't know if the file has changed
            // force trigger downloading
            force_download = true;
            fprintf(stderr, "%s: HEAD invalid http status code received: %ld\n", __func__, http_code);
        }
    }

    bool should_download = !file_exists || force_download;
    if (!should_download) {
        if (!etag.empty() && etag != headers.etag) {
            fprintf(stderr, "%s: ETag header is different (%s != %s): triggering a new download\n", __func__, etag.c_str(), headers.etag.c_str());
            should_download = true;
        } else if (!last_modified.empty() && last_modified != headers.last_modified) {
            fprintf(stderr, "%s: Last-Modified header is different (%s != %s): triggering a new download\n", __func__, last_modified.c_str(), headers.last_modified.c_str());
            should_download = true;
        }
    }
    if (should_download) {
        std::string path_temporary = path + ".downloadInProgress";
        if (file_exists) {
            fprintf(stderr, "%s: deleting previous downloaded file: %s\n", __func__, path.c_str());
            if (remove(path.c_str()) != 0) {
                fprintf(stderr, "%s: unable to delete file: %s\n", __func__, path.c_str());
                return false;
            }
        }

        // Set the output file

        struct FILE_deleter {
            void operator()(FILE * f) const {
                fclose(f);
            }
        };

        std::unique_ptr<FILE, FILE_deleter> outfile(fopen(path_temporary.c_str(), "wb"));
        if (!outfile) {
            fprintf(stderr, "%s: error opening local file for writing: %s\n", __func__, path.c_str());
            return false;
        }

        typedef size_t(*CURLOPT_WRITEFUNCTION_PTR)(void * data, size_t size, size_t nmemb, void * fd);
        auto write_callback = [](void * data, size_t size, size_t nmemb, void * fd) -> size_t {
            return fwrite(data, size, nmemb, (FILE *)fd);
        };
        curl_easy_setopt(curl.get(), CURLOPT_NOBODY, 0L);
        curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, static_cast<CURLOPT_WRITEFUNCTION_PTR>(write_callback));
        curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, outfile.get());

        //  display download progress
        curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);

        // helper function to hide password in URL
        auto llama_download_hide_password_in_url = [](const std::string & url) -> std::string {
            std::size_t protocol_pos = url.find("://");
            if (protocol_pos == std::string::npos) {
                return url;  // Malformed URL
            }

            std::size_t at_pos = url.find('@', protocol_pos + 3);
            if (at_pos == std::string::npos) {
                return url;  // No password in URL
            }

            return url.substr(0, protocol_pos + 3) + "********" + url.substr(at_pos);
        };

        // start the download
        fprintf(stderr, "%s: downloading from %s to %s (server_etag:%s, server_last_modified:%s)...\n", __func__,
                llama_download_hide_password_in_url(url).c_str(), path.c_str(), headers.etag.c_str(), headers.last_modified.c_str());
        auto res = curl_easy_perform(curl.get());
        if (res != CURLE_OK) {
            fprintf(stderr, "%s: curl_easy_perform() failed: %s\n", __func__, curl_easy_strerror(res));
            return false;
        }

        long http_code = 0;
        curl_easy_getinfo (curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
        if (http_code < 200 || http_code >= 400) {
            fprintf(stderr, "%s: invalid http status code received: %ld\n", __func__, http_code);
            return false;
        }

        // Causes file to be closed explicitly here before we rename it.
        outfile.reset();

        // Write the updated JSON metadata file.
        metadata.update({
            {"url", url},
            {"etag", headers.etag},
            {"lastModified", headers.last_modified}
        });
        std::ofstream(metadata_path) << metadata.dump(4);
        fprintf(stderr, "%s: file metadata saved: %s\n", __func__, metadata_path.c_str());

        if (rename(path_temporary.c_str(), path.c_str()) != 0) {
            fprintf(stderr, "%s: unable to rename file: %s to %s\n", __func__, path_temporary.c_str(), path.c_str());
            return false;
        }
    }

    return true;
}

struct llama_model * llama_load_model_from_url(
        const char * model_url,
        const char * path_model,
        const char * hf_token,
        const struct llama_model_params & params) {
    // Basic validation of the model_url
    if (!model_url || strlen(model_url) == 0) {
        fprintf(stderr, "%s: invalid model_url\n", __func__);
        return NULL;
    }

    if (!llama_download_file(model_url, path_model, hf_token)) {
        return NULL;
    }

    // check for additional GGUFs split to download
    int n_split = 0;
    {
        struct gguf_init_params gguf_params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ NULL,
        };
        auto * ctx_gguf = gguf_init_from_file(path_model, gguf_params);
        if (!ctx_gguf) {
            fprintf(stderr, "\n%s:  failed to load input GGUF from %s\n", __func__, path_model);
            return NULL;
        }

        auto key_n_split = gguf_find_key(ctx_gguf, LLM_KV_SPLIT_COUNT);
        if (key_n_split >= 0) {
            n_split = gguf_get_val_u16(ctx_gguf, key_n_split);
        }

        gguf_free(ctx_gguf);
    }

    if (n_split > 1) {
        char split_prefix[PATH_MAX] = {0};
        char split_url_prefix[LLAMA_CURL_MAX_URL_LENGTH] = {0};

        // Verify the first split file format
        // and extract split URL and PATH prefixes
        {
            if (!llama_split_prefix(split_prefix, sizeof(split_prefix), path_model, 0, n_split)) {
                fprintf(stderr, "\n%s: unexpected model file name: %s"
                                " n_split=%d\n", __func__, path_model, n_split);
                return NULL;
            }

            if (!llama_split_prefix(split_url_prefix, sizeof(split_url_prefix), model_url, 0, n_split)) {
                fprintf(stderr, "\n%s: unexpected model url: %s"
                                " n_split=%d\n", __func__, model_url, n_split);
                return NULL;
            }
        }

        // Prepare download in parallel
        std::vector<std::future<bool>> futures_download;
        for (int idx = 1; idx < n_split; idx++) {
            futures_download.push_back(std::async(std::launch::async, [&split_prefix, &split_url_prefix, &n_split, hf_token](int download_idx) -> bool {
                char split_path[PATH_MAX] = {0};
                llama_split_path(split_path, sizeof(split_path), split_prefix, download_idx, n_split);

                char split_url[LLAMA_CURL_MAX_URL_LENGTH] = {0};
                llama_split_path(split_url, sizeof(split_url), split_url_prefix, download_idx, n_split);

                return llama_download_file(split_url, split_path, hf_token);
            }, idx));
        }

        // Wait for all downloads to complete
        for (auto & f : futures_download) {
            if (!f.get()) {
                return NULL;
            }
        }
    }

    return llama_model_load_from_file(path_model, params);
}

struct llama_model * llama_load_model_from_hf(
        const char * repo,
        const char * model,
        const char * path_model,
        const char * hf_token,
        const struct llama_model_params & params) {
    // construct hugging face model url:
    //
    //  --repo ggml-org/models --file tinyllama-1.1b/ggml-model-f16.gguf
    //    https://huggingface.co/ggml-org/models/resolve/main/tinyllama-1.1b/ggml-model-f16.gguf
    //
    //  --repo TheBloke/Mixtral-8x7B-v0.1-GGUF --file mixtral-8x7b-v0.1.Q4_K_M.gguf
    //    https://huggingface.co/TheBloke/Mixtral-8x7B-v0.1-GGUF/resolve/main/mixtral-8x7b-v0.1.Q4_K_M.gguf
    //

    std::string model_url = "https://huggingface.co/";
    model_url += repo;
    model_url += "/resolve/main/";
    model_url += model;

    return llama_load_model_from_url(model_url.c_str(), path_model, hf_token, params);
}

#else

struct llama_model * llama_load_model_from_url(
        const char * /*model_url*/,
        const char * /*path_model*/,
        const char * /*hf_token*/,
        const struct llama_model_params & /*params*/) {
    fprintf(stderr, "%s: llama.cpp built without libcurl, downloading from an url not supported.\n", __func__);
    return nullptr;
}

struct llama_model * llama_load_model_from_hf(
        const char * /*repo*/,
        const char * /*model*/,
        const char * /*path_model*/,
        const char * /*hf_token*/,
        const struct llama_model_params & /*params*/) {
    fprintf(stderr, "%s: llama.cpp built without libcurl, downloading from Hugging Face not supported.\n", __func__);
    return nullptr;
}

#endif // LLAMA_USE_CURL

//
// Batch utils
//

void common_batch_clear(struct llama_batch & batch) {
    batch.n_tokens = 0;
}

void common_batch_add(
                 struct llama_batch & batch,
                        llama_token   id,
                          llama_pos   pos,
    const std::vector<llama_seq_id> & seq_ids,
                               bool   logits) {
    GGML_ASSERT(batch.seq_id[batch.n_tokens] && "llama_batch size exceeded");
    batch.token   [batch.n_tokens] = id;
    batch.pos     [batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = seq_ids.size();
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        batch.seq_id[batch.n_tokens][i] = seq_ids[i];
    }
    batch.logits  [batch.n_tokens] = logits;

    batch.n_tokens++;
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    return common_tokenize(llama_get_model(ctx), text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_model * model,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(model, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(model, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::vector<llama_token> llama_tokenize(
    const struct llama_vocab* vocab,
    const std::string& text,
    bool   add_special,
    bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_vocab_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_vocab_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    }
    else {
        result.resize(n_tokens);
    }
    return result;
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
    const std::string & text,
    bool   add_special,
    bool   parse_special){

    return llama_tokenize(vocab, text, add_special, parse_special);
}

std::vector<float> common_allowlist_set_bias(
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> & rules) {
    const int32_t n_vocab = (int32_t) vocab_pieces.size();
    std::vector<float> biases(n_vocab);

    std::vector<uint32_t> cpts;
    std::vector<std::string> scripts;
    for (int32_t id = 0; id < n_vocab; ++id) {
        const size_t n_cpt = llama_fill_from_utf8((void *) &vocab_pieces[id], &cpts, &scripts);
        float bias = -INFINITY;

        // each codepoint must be found in at least one rule
        for (size_t j = 0; j < n_cpt; ++j) {
            bool in_rule = false;
            for (const auto & rule: rules) {
                const bool in_range = (std::get<0>(rule) <= cpts[j]) && (cpts[j] <= std::get<1>(rule));
                in_rule = in_range && ((std::get<2>(rule) == "*") || std::get<2>(rule) == scripts[j]);
                if (in_rule) {
                    // earlier rule has higher priority
                    bias = std::max(bias, std::get<3>(rule));
                    break;
                }
            }
            if (!in_rule) {
                if ((scripts[j] == "common") || (scripts[j] == "inherited")) {
                    // for common or inherited codepoints (e.g. whitespace), defer to other codepoints in the token
                    continue;
                }

                // to shadow realm
                bias = -INFINITY;
                break;
            }
        }
        biases[id] = bias;
    }
    return biases;
}

std::vector<bool> common_disallowlist_banned_ids(
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> & rules) {
    const int32_t n_vocab = (int32_t) vocab_pieces.size();
    std::vector<bool> banned(n_vocab, false);

    std::vector<uint32_t> cpts;
    std::vector<std::string> scripts;
    for (int32_t id = 0; id < n_vocab; ++id) {
        const size_t n_cpt = llama_fill_from_utf8((void *) &vocab_pieces[id], &cpts, &scripts);
        for (size_t j = 0; j < n_cpt; ++j) {
            // common/inherited codepoints (e.g. whitespace) never trigger a ban on their own
            if ((scripts[j] == "common") || (scripts[j] == "inherited")) {
                continue;
            }
            for (const auto & rule: rules) {
                const bool in_range = (std::get<0>(rule) <= cpts[j]) && (cpts[j] <= std::get<1>(rule));
                if (in_range && ((std::get<2>(rule) == "*") || std::get<2>(rule) == scripts[j])) {
                    banned[id] = true;
                    break;
                }
            }
            if (banned[id]) {
                break;
            }
        }
    }
    return banned;
}

std::vector<bool> common_disallow_emdash_banned_ids(
        const std::vector<std::string> & vocab_pieces) {
    const int32_t n_vocab = (int32_t) vocab_pieces.size();
    std::vector<bool> banned(n_vocab, false);

    std::vector<uint32_t> cpts;
    std::vector<std::string> scripts;  // unused, required by the fill call
    for (int32_t id = 0; id < n_vocab; ++id) {
        // raw codepoint scan, script-blind on purpose: U+2014/U+2013 are 'common' script and
        // common codepoints never trigger rule bans, so no unicode rule can reach these tokens.
        // lone bytes decode to U+FFFD and never match, so byte-fallback tokens are untouched.
        // the space+hyphen pair looks at the previous codepoint, which also spares the lone
        // '-' token and mid-word hyphens (only space-led hyphen phrases are banned).
        // runs of 2+ hyphens are dividers/separators/arrows (only the lone '-' survives)
        llama_fill_from_utf8((void *) &vocab_pieces[id], &cpts, &scripts);
        for (size_t k = 0, hyphen_run = 0; k < cpts.size(); ++k) {
            if (cpts[k] == 0x2014 || cpts[k] == 0x2013 ||
                (cpts[k] == 0x002D && k > 0 && cpts[k - 1] == 0x0020)) {
                banned[id] = true;
                break;
            }
            // runs of 3+ hyphens (---, ----, ...): dividers and separators; '--' survives
            hyphen_run = (cpts[k] == 0x002D) ? hyphen_run + 1 : 0;
            if (hyphen_run >= 2) {
                banned[id] = true;
                break;
            }
        }
    }
    return banned;
}

std::vector<llama_token> common_disallow_piece_ids(
        const struct llama_model * model,
        const std::string & piece) {
    std::vector<llama_token> ids;
    const int32_t n_vocab = llama_n_vocab(model);
    // ';' separates independent entries (copy-pasted tokens); each entry is either a
    // comma-separated token-id list (plain integers in vocabulary range, whitespace ignored)
    // or a single text piece, tokenized like --allowlist-pieces (';' segments are used verbatim,
    // so leading/trailing spaces stay significant)
    for (const auto & seg : string_split(piece, ';')) {
        if (seg.empty()) {
            continue;
        }
        std::vector<llama_token> seg_ids;
        bool all_ids = true;
        for (const auto & part : string_split(seg, ',')) {
            const auto num = string_strip(part);
            if (num.empty() || !std::all_of(num.begin(), num.end(), [](char c) { return std::isdigit((unsigned char) c); })) {
                all_ids = false;
                break;
            }
            try {
                const unsigned long id = std::stoul(num);
                if (id >= (unsigned long) n_vocab) {
                    all_ids = false;
                    break;
                }
                seg_ids.push_back((llama_token) id);
            } catch (const std::exception &) {
                all_ids = false;
                break;
            }
        }
        if (all_ids && !seg_ids.empty()) {
            ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
        } else {
            const auto tokens = common_tokenize(model, seg, false, true);
            ids.insert(ids.end(), tokens.begin(), tokens.end());
        }
    }
    return ids;
}

void common_log_disallow_pieces(
        const struct llama_model * model,
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::string> & disallow_pieces) {
    // escape non-ASCII bytes: raw UTF-8 pieces render as mojibake on non-UTF-8 log sinks
    const auto escape = [](const std::string & piece) {
        std::string out;
        for (const unsigned char c : piece) {
            if (c >= 0x20 && c < 0x7F && c != '\'' && c != '\\') {
                out += (char) c;
            } else {
                char buf[5];
                snprintf(buf, sizeof(buf), "\\x%02X", c);
                out += buf;
            }
        }
        return out;
    };
    const int32_t n_vocab = (int32_t) vocab_pieces.size();
    for (const auto & piece : disallow_pieces) {
        std::string detail;
        for (const auto token : common_disallow_piece_ids(model, piece)) {
            if (token < 0 || token >= n_vocab) {
                continue;
            }
            if (!detail.empty()) {
                detail += ", ";
            }
            detail += std::to_string(token) + " '" + escape(vocab_pieces[(size_t) token]) + "'";
        }
        LLAMA_LOG_INFO("%s: --disallowlist-pieces '%s' bans %s\n",
                __func__, escape(piece).c_str(), detail.empty() ? "(nothing)" : detail.c_str());
    }
}

std::vector<int32_t> common_allowlist_union_ids(
        const struct llama_model * model,
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::vector<std::tuple<uint32_t, uint32_t, std::string, float>>> & rules,
        const std::vector<std::string> & allow_pieces,
        const std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> & disallow_rules,
        const std::vector<std::string> & disallow_pieces,
        bool disallow_emdash) {
    const int32_t n_vocab = (int32_t) vocab_pieces.size();
    // without allow rules everything starts allowed; with allow rules only the union is allowed
    std::vector<bool> allowed(n_vocab, rules.empty());

    for (const auto & piece: allow_pieces) {
        for (const auto token: common_tokenize(model, piece, false, true)) {
            if (token >= 0 && token < n_vocab) {
                allowed[token] = true;
            }
        }
    }
    for (const auto & set: rules) {
        const auto biases = common_allowlist_set_bias(vocab_pieces, set);
        for (int32_t id = 0; id < n_vocab; ++id) {
            if (biases[id] != -INFINITY) {
                allowed[id] = true;
            }
        }
    }

    // disallow wins: subtract every disallowed row from the union
    if (!disallow_rules.empty()) {
        const auto banned = common_disallowlist_banned_ids(vocab_pieces, disallow_rules);
        for (int32_t id = 0; id < n_vocab; ++id) {
            if (banned[id]) {
                allowed[id] = false;
            }
        }
    }
    for (const auto & piece: disallow_pieces) {
        for (const auto token: common_disallow_piece_ids(model, piece)) {
            if (token >= 0 && token < n_vocab) {
                allowed[token] = false;
            }
        }
    }
    if (disallow_emdash) {
        const auto emdash_banned = common_disallow_emdash_banned_ids(vocab_pieces);
        for (int32_t id = 0; id < n_vocab; ++id) {
            if (emdash_banned[id]) {
                allowed[id] = false;
            }
        }
    }

    std::vector<int32_t> ids;
    ids.reserve(n_vocab);
    for (int32_t id = 0; id < n_vocab; ++id) {
        if (allowed[id]) {
            ids.push_back(id);
        }
    }
    return ids;
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(llama_get_model(ctx), token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(llama_get_model(ctx), token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string llama_token_to_piece(const struct llama_model* model, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(model, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(model, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece_vocab(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece_vocab(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    } else {
        piece.resize(n_chars);
    }

    return piece;
}

bool llama_should_add_bos_token(const llama_model * model) {
    const int add_bos = llama_add_bos_token(model);
    const llama_vocab * vocab = llama_get_model_vocab(model);
    return add_bos != -1 ? bool(add_bos) : (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM);
}


//
// KV cache utils
//

void llama_kv_cache_dump_view(const llama_kv_cache_view & view, int row_size) {
    static const char slot_chars[] = ".123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+";

    printf("=== Dumping KV cache. total cells %d, max sequences per cell %d, populated cells %d, total tokens in cache %d, largest empty slot=%d @ %d",
        view.n_cells, view.n_seq_max, view.used_cells, view.token_count, view.max_contiguous, view.max_contiguous_idx);

    llama_kv_cache_view_cell * c_curr = view.cells;
    llama_seq_id * cs_curr = view.cells_sequences;

    for (int i = 0; i < view.n_cells; i++, c_curr++, cs_curr += view.n_seq_max) {
        if (i % row_size == 0) {
            printf("\n%5d: ", i);
        }
        int seq_count = 0;
        for (int j = 0; j < view.n_seq_max; j++) {
            if (cs_curr[j] >= 0) { seq_count++; }
        }
        putchar(slot_chars[std::min(sizeof(slot_chars) - 2, size_t(seq_count))]);
    }

    printf("\n=== Done dumping\n");
}

void llama_kv_cache_dump_view_seqs(const llama_kv_cache_view & view, int row_size) {
    static const char slot_chars[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    printf("=== Dumping KV cache. total cells %d, max sequences per cell %d, populated cells %d, total tokens in cache %d, largest empty slot=%d @ %d\n",
        view.n_cells, view.n_seq_max, view.used_cells, view.token_count, view.max_contiguous, view.max_contiguous_idx);

    std::unordered_map<llama_seq_id, size_t> seqs;
    llama_kv_cache_view_cell * c_curr = view.cells;
    llama_seq_id * cs_curr = view.cells_sequences;

    for (int i = 0; i < view.n_cells; i++, c_curr++, cs_curr += view.n_seq_max) {
        for (int j = 0; j < view.n_seq_max; j++) {
            if (cs_curr[j] < 0) { continue; }
            if (seqs.find(cs_curr[j]) == seqs.end()) {
                if (seqs.size() + 1 >= sizeof(slot_chars)) { break; }
                const size_t sz = seqs.size();
                seqs[cs_curr[j]] = sz;
            }
        }
        if (seqs.size() + 1 >= sizeof(slot_chars)) { break; }
    }

    printf("=== Sequence legend: ");
    for (const auto & it : seqs) {
        printf("%zu=%d, ", it.second, it.first);
    }
    printf("'+'=other sequence ids");

    c_curr = view.cells;
    cs_curr = view.cells_sequences;
    for (int i = 0; i < view.n_cells; i++, c_curr++, cs_curr += view.n_seq_max) {
        if (i % row_size == 0) {
            printf("\n%5d: ", i);
        }
        for (int j = 0; j < view.n_seq_max; j++) {
            if (cs_curr[j] >= 0) {
                const auto & it = seqs.find(cs_curr[j]);
                putchar(it != seqs.end() ? int(slot_chars[it->second]) : '+');
            } else {
                putchar('.');
            }
        }
        putchar(' ');
    }

    printf("\n=== Done dumping\n");
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalization
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) sum = std::abs(inp[i]);
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static llama_control_vector_data llama_control_vector_load_one(const llama_control_vector_load_info & load_info) {
    llama_control_vector_data result = { -1, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to load control vector file from %s\n", __func__, load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        fprintf(stderr, "%s: no direction tensors found in %s\n", __func__, load_info.fname.c_str());
    }

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            fprintf(stderr, "%s: invalid/unparsable direction tensor layer index in %s\n", __func__, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            fprintf(stderr, "%s: invalid (zero) direction tensor layer index in %s\n", __func__, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            fprintf(stderr, "%s: invalid (non-F32) direction tensor type in %s\n", __func__, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        if (ggml_n_dims(tensor) != 1) {
            fprintf(stderr, "%s: invalid (non-1D) direction tensor shape in %s\n", __func__, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result.n_embd = ggml_nelements(tensor);
        } else if (ggml_nelements(tensor) != result.n_embd) {
            fprintf(stderr, "%s: direction tensor in %s does not match previous dimensions\n", __func__, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        // extend if necessary - do not store data for layer 0 (it's not used)
        result.data.resize(std::max(result.data.size(), static_cast<size_t>(result.n_embd * layer_idx)), 0.0f);

        const float * src = (const float *) tensor->data;
        float * dst = result.data.data() + result.n_embd * (layer_idx - 1);  // layer 1 at [0]
        for (int j = 0; j < result.n_embd; j++) {
            dst[j] += src[j] * load_info.strength;  // allows multiple directions for same layer in same file
        }

    }

    if (result.n_embd == -1) {
        fprintf(stderr, "%s: skipping %s due to invalid direction tensors\n", __func__, load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

llama_control_vector_data llama_control_vector_load(const std::vector<llama_control_vector_load_info> & load_infos) {
    llama_control_vector_data result = { -1, {} };

    for (const auto & info : load_infos) {
        auto cur = llama_control_vector_load_one(info);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            fprintf(stderr, "%s: control vectors in %s does not match previous dimensions\n", __func__, info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        }
    }

    if (result.n_embd == -1) {
        fprintf(stderr, "%s: no valid control vector files passed\n", __func__);
        result.data.clear();
    }

    return result;
}

//
// Memory utils
//

double common_rss_hwm_mib() {
#ifdef _WIN32
    return -1.0;
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return -1.0;
    }
#ifdef __APPLE__
    return usage.ru_maxrss / (1024.0 * 1024.0);
#else
    return usage.ru_maxrss / 1024.0;
#endif
#endif
}

void common_vram_tracker::start() {
#ifdef GGML_USE_CUDA
    const int count = ggml_backend_cuda_get_device_count();
    baseline.resize(count);
    for (int device = 0; device < count; ++device) {
        size_t free;
        size_t total;
        ggml_backend_cuda_get_device_memory(device, &free, &total);
        baseline[device] = free;
    }
#endif
}

double common_vram_tracker::sample() const {
#ifdef GGML_USE_CUDA
    if (baseline.empty()) {
        return -1.0;
    }
    size_t used = 0;
    for (int device = 0; device < (int) baseline.size(); ++device) {
        size_t free;
        size_t total;
        ggml_backend_cuda_get_device_memory(device, &free, &total);
        used += baseline[device] > free ? baseline[device] - free : 0;
    }
    return used / (1024.0 * 1024.0);
#else
    return -1.0;
#endif
}

//
// YAML utils
//

void yaml_dump_vector_float(FILE * stream, const char * prop_name, const std::vector<float> & data) {
    if (data.empty()) {
        fprintf(stream, "%s:\n", prop_name);
        return;
    }

    fprintf(stream, "%s: [", prop_name);
    for (size_t i = 0; i < data.size() - 1; ++i) {
        fprintf(stream, "%e, ", data[i]);
    }
    fprintf(stream, "%e]\n", data.back());
}

void yaml_dump_vector_int(FILE * stream, const char * prop_name, const std::vector<int> & data) {
    if (data.empty()) {
        fprintf(stream, "%s:\n", prop_name);
        return;
    }

    fprintf(stream, "%s: [", prop_name);
    for (size_t i = 0; i < data.size() - 1; ++i) {
        fprintf(stream, "%d, ", data[i]);
    }
    fprintf(stream, "%d]\n", data.back());
}

// double-quote and escape a string for a YAML flow/block sequence item
static std::string yaml_quote_string(const std::string & data) {
    std::string out = "\"";
    for (unsigned char c : data) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\x%02x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    out += '"';
    return out;
}

static void yaml_dump_vector_string(FILE * stream, const char * prop_name, const std::vector<std::string> & data) {
    if (data.empty()) {
        fprintf(stream, "%s:\n", prop_name);
        return;
    }

    // a block sequence keeps the output valid YAML even when an item contains
    // commas or flow indicators ([, ], {, }, etc.)
    fprintf(stream, "%s:\n", prop_name);
    for (const auto & item : data) {
        fprintf(stream, "  - %s\n", yaml_quote_string(item).c_str());
    }
}

void yaml_dump_string_multiline(FILE * stream, const char * prop_name, const char * data) {
    std::string data_str(data == NULL ? "" : data);

    if (data_str.empty()) {
        fprintf(stream, "%s:\n", prop_name);
        return;
    }

    size_t pos_start = 0;
    size_t pos_found = 0;

    if (std::isspace(data_str[0]) || std::isspace(data_str.back())) {
        data_str = std::regex_replace(data_str, std::regex("\n"), "\\n");
        data_str = std::regex_replace(data_str, std::regex("\""), "\\\"");
        data_str = std::regex_replace(data_str, std::regex(R"(\\[^n"])"), R"(\$&)");
        data_str = "\"" + data_str + "\"";
        fprintf(stream, "%s: %s\n", prop_name, data_str.c_str());
        return;
    }

    if (data_str.find('\n') == std::string::npos) {
        fprintf(stream, "%s: %s\n", prop_name, data_str.c_str());
        return;
    }

    fprintf(stream, "%s: |\n", prop_name);
    while ((pos_found = data_str.find('\n', pos_start)) != std::string::npos) {
        fprintf(stream, "  %s\n", data_str.substr(pos_start, pos_found-pos_start).c_str());
        pos_start = pos_found + 1;
    }
}

void yaml_dump_non_result_info(FILE * stream, const gpt_params & params, const llama_context * lctx,
                               const std::string & timestamp, const std::vector<int> & prompt_tokens, const char * model_desc) {
    const common_params_sampling & sparams = params.sparams;

    fprintf(stream, "build_commit: %s\n",        LLAMA_COMMIT);
    fprintf(stream, "build_number: %d\n",        LLAMA_BUILD_NUMBER);
    fprintf(stream, "cpu_has_arm_fma: %s\n",     ggml_cpu_has_arm_fma()     ? "true" : "false");
    fprintf(stream, "cpu_has_avx: %s\n",         ggml_cpu_has_avx()         ? "true" : "false");
    fprintf(stream, "cpu_has_avx_vnni: %s\n",    ggml_cpu_has_avx_vnni()    ? "true" : "false");
    fprintf(stream, "cpu_has_avx2: %s\n",        ggml_cpu_has_avx2()        ? "true" : "false");
    fprintf(stream, "cpu_has_avx512: %s\n",      ggml_cpu_has_avx512()      ? "true" : "false");
    fprintf(stream, "cpu_has_avx512_vbmi: %s\n", ggml_cpu_has_avx512_vbmi() ? "true" : "false");
    fprintf(stream, "cpu_has_avx512_vnni: %s\n", ggml_cpu_has_avx512_vnni() ? "true" : "false");
    fprintf(stream, "cpu_has_cuda: %s\n",        ggml_cpu_has_cuda()        ? "true" : "false");
    fprintf(stream, "cpu_has_vulkan: %s\n",      ggml_cpu_has_vulkan()      ? "true" : "false");
    fprintf(stream, "cpu_has_fma: %s\n",         ggml_cpu_has_fma()         ? "true" : "false");
    fprintf(stream, "cpu_has_gpublas: %s\n",     ggml_cpu_has_gpublas()     ? "true" : "false");
    fprintf(stream, "cpu_has_neon: %s\n",        ggml_cpu_has_neon()        ? "true" : "false");
    fprintf(stream, "cpu_has_sve: %s\n",         ggml_cpu_has_sve()         ? "true" : "false");
    fprintf(stream, "cpu_has_f16c: %s\n",        ggml_cpu_has_f16c()        ? "true" : "false");
    fprintf(stream, "cpu_has_fp16_va: %s\n",     ggml_cpu_has_fp16_va()     ? "true" : "false");
    fprintf(stream, "cpu_has_wasm_simd: %s\n",   ggml_cpu_has_wasm_simd()   ? "true" : "false");
    fprintf(stream, "cpu_has_blas: %s\n",        ggml_cpu_has_blas()        ? "true" : "false");
    fprintf(stream, "cpu_has_sse3: %s\n",        ggml_cpu_has_sse3()        ? "true" : "false");
    fprintf(stream, "cpu_has_vsx: %s\n",         ggml_cpu_has_vsx()         ? "true" : "false");
    fprintf(stream, "cpu_has_matmul_int8: %s\n", ggml_cpu_has_matmul_int8() ? "true" : "false");

#ifdef NDEBUG
    fprintf(stream, "debug: false\n");
#else
    fprintf(stream, "debug: true\n");
#endif // NDEBUG

    fprintf(stream, "model_desc: %s\n", model_desc);
    fprintf(stream, "n_vocab: %d  # output size of the final layer, 32001 for some models\n", llama_n_vocab(llama_get_model(lctx)));

#ifdef __OPTIMIZE__
    fprintf(stream, "optimize: true\n");
#else
    fprintf(stream, "optimize: false\n");
#endif // __OPTIMIZE__

    fprintf(stream, "time: %s\n", timestamp.c_str());

    fprintf(stream, "\n");
    fprintf(stream, "###############\n");
    fprintf(stream, "# User Inputs #\n");
    fprintf(stream, "###############\n");
    fprintf(stream, "\n");

    fprintf(stream, "alias: %s # default: unknown\n", params.model_alias.c_str());
    fprintf(stream, "batch_size: %d # default: 512\n", params.n_batch);
    yaml_dump_string_multiline(stream, "cfg_negative_prompt", sparams.cfg_negative_prompt.c_str());
    fprintf(stream, "cfg_scale: %f # default: 1.0\n", sparams.cfg_scale);
    fprintf(stream, "chunks: %d # default: -1 (unlimited)\n", params.n_chunks);
    fprintf(stream, "color: %s # default: false\n", params.use_color ? "true" : "false");
    fprintf(stream, "ctx_size: %d # default: 512\n", params.n_ctx);
    fprintf(stream, "dry_allowed_length: %d # default: 2\n", sparams.dry_allowed_length);
    fprintf(stream, "dry_base: %.2f # default: 1.75\n", sparams.dry_base);
    fprintf(stream, "dry_multiplier: %.1f # default: 0.0\n", sparams.dry_multiplier);
    fprintf(stream, "dry_penalty_last_n: %d # default: -1 (0 = disable, -1 = context size)\n", sparams.dry_penalty_last_n);
    fprintf(stream, "escape: %s # default: false\n", params.escape ? "true" : "false");
    fprintf(stream, "eos_token_probability: %f # default: 1.0\n", sparams.eos_token_probability);
    yaml_dump_vector_string(stream, "special_eosg_token", sparams.special_eosg_tokens);
    fprintf(stream, "file: # never logged, see prompt instead. Can still be specified for input.\n");
    fprintf(stream, "frequency_penalty: %f # default: 0.0 \n", sparams.penalty_freq);
    yaml_dump_string_multiline(stream, "grammar", sparams.grammar.grammar.c_str());
    fprintf(stream, "grammar-file: # never logged, see grammar instead. Can still be specified for input.\n");
    fprintf(stream, "hellaswag: %s # default: false\n", params.hellaswag ? "true" : "false");
    fprintf(stream, "hellaswag_tasks: %zu # default: 400\n", params.hellaswag_tasks);

    const auto logit_bias_eos = sparams.logit_bias.find(llama_token_eos(llama_get_model(lctx)));
    const bool ignore_eos = logit_bias_eos != sparams.logit_bias.end() && logit_bias_eos->second == -INFINITY;
    fprintf(stream, "ignore_eos: %s # default: false\n", ignore_eos ? "true" : "false");

    yaml_dump_string_multiline(stream, "in_prefix", params.input_prefix.c_str());
    fprintf(stream, "in_prefix_bos: %s # default: false\n", params.input_prefix_bos ? "true" : "false");
    yaml_dump_string_multiline(stream, "in_suffix", params.input_suffix.c_str());
    fprintf(stream, "interactive: %s # default: false\n", params.interactive ? "true" : "false");
    fprintf(stream, "interactive_first: %s # default: false\n", params.interactive_first ? "true" : "false");
    fprintf(stream, "keep: %d # default: 0\n", params.n_keep);
    fprintf(stream, "logdir: %s # default: unset (no logging)\n", params.logdir.c_str());

    fprintf(stream, "logit_bias:\n");
    for (std::pair<llama_token, float> lb : sparams.logit_bias) {
        if (ignore_eos && lb.first == logit_bias_eos->first) {
            continue;
        }
        fprintf(stream, "  %d: %f", lb.first, lb.second);
    }

    fprintf(stream, "lora:\n");
    for (auto & la : params.lora_adapters) {
        if (la.scale == 1.0f) {
            fprintf(stream, "  - %s\n", la.path.c_str());
        }
    }
    fprintf(stream, "lora_scaled:\n");
    for (auto & la : params.lora_adapters) {
        if (la.scale != 1.0f) {
            fprintf(stream, "  - %s: %f\n", la.path.c_str(), la.scale);
        }
    }
    fprintf(stream, "lora_init_without_apply: %s # default: false\n", params.lora_init_without_apply ? "true" : "false");
    fprintf(stream, "main_gpu: %d # default: 0\n", params.main_gpu);
    fprintf(stream, "max_gpu_per_split: %d # default: 0\n", params.max_gpu_per_split);
    fprintf(stream, "split_adjust_step_frequency: %.1f # default: 0.5 (<1: legacy formula, >=1: direct layer count)\n", params.split_adjust_step_frequency);
    fprintf(stream, "split_adjust_vram_aware: %s # default: false\n", params.split_adjust_vram_aware ? "true" : "false");
    fprintf(stream, "split_adjust_not_used: %s # default: false\n", params.split_adjust_not_used ? "true" : "false");
    fprintf(stream, "split_tensor_split_factor: %.1f # default: 1.0 (neutral), ventilation: 2.0\n", params.split_tensor_split_factor);
    fprintf(stream, "split_vram_free_factor: %.1f # default: 0.0 (neutral), ventilation: 0.6\n", params.split_vram_free_factor);
    fprintf(stream, "split_usage_penalty_factor: %.1f # default: 0.0 (neutral), ventilation: 1.0\n", params.split_usage_penalty_factor);
    {
        const std::vector<float> svrf_vector(params.split_vram_reserve_factor, params.split_vram_reserve_factor + llama_max_devices());
        yaml_dump_vector_float(stream, "split_vram_reserve_factor", svrf_vector);
    }
    fprintf(stream, "split_granularity: %d # default: 32 (round-up ceiling for base-16 FFN/output TP split granularity, power of 2 recommended)\n", params.split_granularity);
    fprintf(stream, "ncmoe: %d # default: 0\n", params.ncmoe);
    fprintf(stream, "fit: %d # default: false\n", params.fit);
    fprintf(stream, "fit_margin: %d # default: 0\n", params.fit_margin);
    fprintf(stream, "worst_graph_tokens: %d # default: 0\n", params.worst_graph_tokens);
    fprintf(stream, "min_keep: %d # default: 0 (disabled)\n", sparams.min_keep);
    fprintf(stream, "mirostat: %d # default: 0 (disabled)\n", sparams.mirostat);
    fprintf(stream, "mirostat_ent: %f # default: 5.0\n", sparams.mirostat_tau);
    fprintf(stream, "mirostat_lr: %f # default: 0.1\n", sparams.mirostat_eta);
    fprintf(stream, "xtc_probability: %f # default: 0.0\n", sparams.xtc_probability);
    fprintf(stream, "xtc_threshold: %f # default: 0.0\n", sparams.xtc_threshold);
    fprintf(stream, "top_n_sigma: %f # default: 0.0\n", sparams.top_n_sigma);
    fprintf(stream, "mlock: %s # default: false\n", params.use_mlock ? "true" : "false");
    fprintf(stream, "model: %s # default: %s\n", params.model.c_str(), DEFAULT_MODEL_PATH);
    fprintf(stream, "model_draft: %s # default:\n", params.speculative.model.c_str());
    fprintf(stream, "multiline_input: %s # default: false\n", params.multiline_input ? "true" : "false");
    fprintf(stream, "n_gpu_layers: %d # default: -1\n", params.n_gpu_layers);
    fprintf(stream, "n_predict: %d # default: -1 (unlimited)\n", params.n_predict);
    fprintf(stream, "n_probs: %d # only used by server binary, default: 0\n", sparams.n_probs);
    fprintf(stream, "no_mmap: %s # default: false\n", !params.use_mmap ? "true" : "false");
    fprintf(stream, "repack: %s # default: false\n", params.repack_tensors ? "true" : "false");
    fprintf(stream, "r16_path: %s # default: false\n", iqk_get_r16_path() ? "true" : "false");
    fprintf(stream, "direct_repacked: %s # default: false\n", iqk_get_direct_repacked() ? "true" : "false");
    fprintf(stream, "repack_iq4_xs_r16: %s # default: false\n", iqk_get_repack_iq4_xs_r16() ? "true" : "false");
    fprintf(stream, "use_thp: %s # default: false\n", params.use_thp ? "true" : "false");
    fprintf(stream, "validate_quants: %s # default: false\n", params.validate_quants ? "true" : "false");
    fprintf(stream, "merge_qkv: %s # default: false\n", params.merge_qkv ? "true" : "false");
    fprintf(stream, "merge_up_gate_exps: %s # default: false\n", params.merge_up_gate_exps ? "true" : "false");
    fprintf(stream, "defer_experts: %s # default: false\n", params.defer_experts ? "true" : "false");
    fprintf(stream, "defer_ple: %s # default: false\n", params.defer_ple ? "true" : "false");
    fprintf(stream, "ngram_file: %s # default:\n", params.ngram_file.c_str());
    fprintf(stream, "prefetch_experts: %s # default: false\n", params.prefetch_experts ? "true" : "false");
    fprintf(stream, "prefetch_experts_threads: %d # default: 0 (auto)\n", params.prefetch_experts_threads);
    fprintf(stream, "max_extra_alloc: %d # default: 256\n", params.max_extra_alloc_MiB);
    fprintf(stream, "penalize_nl: %s # default: false\n", sparams.penalize_nl ? "true" : "false");
    fprintf(stream, "no_space_after_quote: %s # default: false\n", sparams.no_space_after_quote ? "true" : "false");
    fprintf(stream, "boost_space_after_quote: %f # default: 0.0\n", sparams.boost_space_after_quote);
    fprintf(stream, "break_endless_sentences: %f # default: 0.0\n", sparams.break_endless_sentences);
    fprintf(stream, "antislop_coding: %f # default: 0.0\n", sparams.antislop_coding);
    fprintf(stream, "ppl_output_type: %d # default: 0\n", params.ppl_output_type);
    fprintf(stream, "ppl_stride: %d # default: 0\n", params.ppl_stride);
    for (const auto & spec : params.ppl_run_params) {
        fprintf(stream, "ppl_run_params: %s\n", spec.c_str());
    }
    fprintf(stream, "presence_penalty: %f # default: 0.0\n", sparams.penalty_present);
    yaml_dump_string_multiline(stream, "prompt", params.prompt.c_str());
    fprintf(stream, "prompt_cache: %s\n", params.path_prompt_cache.c_str());
    fprintf(stream, "prompt_cache_all: %s # default: false\n", params.prompt_cache_all ? "true" : "false");
    fprintf(stream, "prompt_cache_ro: %s # default: false\n", params.prompt_cache_ro ? "true" : "false");
    yaml_dump_vector_int(stream, "prompt_tokens", prompt_tokens);
    fprintf(stream, "repeat_penalty: %f # default: 1.1\n", sparams.penalty_repeat);

    fprintf(stream, "reverse_prompt:\n");
    for (std::string ap : params.antiprompt) {
        size_t pos = 0;
        while ((pos = ap.find('\n', pos)) != std::string::npos) {
            ap.replace(pos, 1, "\\n");
            pos += 1;
        }

        fprintf(stream, "  - %s\n", ap.c_str());
    }

    fprintf(stream, "rope_freq_base: %f # default: 10000.0\n", params.rope_freq_base);
    fprintf(stream, "rope_freq_scale: %f # default: 1.0\n", params.rope_freq_scale);
    fprintf(stream, "seed: %u # default: -1 (random seed)\n", params.seed);
    fprintf(stream, "simple_io: %s # default: false\n", params.simple_io ? "true" : "false");
    fprintf(stream, "cont_batching: %s # default: false\n", params.cont_batching ? "true" : "false");
    fprintf(stream, "flash_attn: %s # default: false\n", params.flash_attn ? "true" : "false");
    fprintf(stream, "mla_attn: %d # default: 0\n", params.mla_attn);
    fprintf(stream, "attn_max_batch: %d # default: 0\n", params.attn_max_batch);
    fprintf(stream, "fused_moe: %s # default: false\n", params.fused_moe_up_gate ? "true" : "false");
    fprintf(stream, "grouped_expert_routing: %s # default: false\n", params.grouped_expert_routing ? "true" : "false");
    fprintf(stream, "fused_up_gate: %s # default: true\n", params.fused_up_gate ? "true" : "false");
    fprintf(stream, "fused_mmad: %s # default: true\n", params.fused_mmad ? "true" : "false");
    fprintf(stream, "rope_cache: %s # default: false\n", params.rope_cache ? "true" : "false");
    fprintf(stream, "graph_reuse: %s # default: false\n", params.graph_reuse ? "true" : "false");
    fprintf(stream, "k_cache_hadamard: %s # default: false\n", params.k_cache_hadamard ? "true" : "false");
    fprintf(stream, "v_cache_hadamard: %s # default: false\n", params.v_cache_hadamard ? "true" : "false");
    fprintf(stream, "split_mode_tensor_parallel_scheduling: %s # default: false\n", params.split_mode_tensor_parallel_scheduling ? "true" : "false");
    fprintf(stream, "split_output_tensor: %d # default: 0 (0=off, 1=all GPUs, N>1=top N GPUs)\n", params.split_output_tensor);
    fprintf(stream, "split_output_tensor_subset: %d # default: 0 (0=off, 1=all output GPUs, N>1=top N output GPUs)\n", params.split_output_tensor_subset);
    fprintf(stream, "output_subset_host: %d # default: 0 (keep the full output tensor in host memory once the output logits subset is set)\n", params.output_subset_host);
    //fprintf(stream, "split_mode_f16: %s # default: true\n", params.split_mode_f16 ? "true" : "false");
    fprintf(stream, "reduce_type: %s # default f16\n", params.reduce_type.c_str());
    fprintf(stream, "scheduler_async: %s # default: false\n", params.scheduler_async ? "true" : "false");
    fprintf(stream, "ser: %d,%g # default: -1,0\n", params.min_experts, params.thresh_experts);
    fprintf(stream, "temp: %f # default: 0.8\n", sparams.temp);
    fprintf(stream, "mtmd_flash_attn: %s # default: false\n", params.mtmd_flash_attn == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "true" : params.mtmd_flash_attn == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "false" : "auto");

    const std::vector<float> tensor_split_vector(params.tensor_split, params.tensor_split + llama_max_devices());
    yaml_dump_vector_float(stream, "tensor_split", tensor_split_vector);

    fprintf(stream, "tfs: %f # default: 1.0\n", sparams.tfs_z);
    fprintf(stream, "threads: %d # default: %u\n", params.n_threads, std::thread::hardware_concurrency());
    fprintf(stream, "top_k: %d # default: 40\n", sparams.top_k);
    fprintf(stream, "top_p: %f # default: 0.95\n", sparams.top_p);
    fprintf(stream, "min_p: %f # default: 0.0\n", sparams.min_p);
    fprintf(stream, "typical_p: %f # default: 1.0\n", sparams.typical_p);
    fprintf(stream, "adaptive_target: %f # default: -1.0\n", sparams.adaptive_target);
    fprintf(stream, "adaptive_decay: %f # default: 0.9\n", sparams.adaptive_decay);
    fprintf(stream, "adaptive_updt_w_cur: %s # default: false\n", sparams.adaptive_updt_w_cur ? "true" : "false");
    fprintf(stream, "verbose_prompt: %s # default: false\n", params.verbose_prompt ? "true" : "false");
    fprintf(stream, "display_prompt: %s # default: true\n", params.display_prompt ? "true" : "false");
}

//
// Argparse utils
//

std::tuple<uint32_t, uint32_t, std::string, float> argparse_allowlist_unicode_rule(std::string argstr) {
    // format:
    //   LOWER..UPPER,SCRIPT:BIAS

    auto subs = string_split(argstr, ":");
    float bias = subs.size() == 1 ? 0 : std::stof(subs[1]);

    subs = string_split(subs[0], ",");
    // a script or subset name is a field of letters/digits/underscores that contains at least one
    // letter (e.g. 'latin_diacritics_viet', 'old_south_arabian'); a pure codepoint range such as
    // '192..591' or '0..127' stays numeric and gets script "*"
    std::string script = "*";
    const auto & name = subs.back();
    if (std::any_of(name.begin(), name.end(), [](char c) { return std::isalpha(c); }) &&
        std::all_of(name.begin(), name.end(), [](char c) { return std::isalnum(c) || c == '_'; })) {
        script = string_lower(name);
    }
    if (script == "ascii") {
        return { 0x000000, 0x00007F, "*", bias };
    }

    uint32_t first = 0;
    uint32_t last = -1;
    if ((script == "*") || (subs.size() > 1)) {
        subs = string_split(subs.front(), ".");
        if (!subs.front().empty()) {
            first = std::stoul(subs.front());
        }
        if (!subs.back().empty()) {
            last = std::stoul(subs.back());
        }
    }

    return { std::min(first, last), std::max(first, last), script, bias };
}

// named script subsets, expandable in allowlist/disallowlist rules
static const std::map<std::string, std::vector<std::string>> unicode_script_subsets = {
    // languages written with ideograms/logographs (CJK and related)
    { "ideographic", { "han", "hiragana", "katakana", "hangul", "bopomofo", "yi", "tangut", "nushu" } },
    // modern Indic (South Asian, Brahmic-derived) scripts
    { "indic", { "devanagari", "bengali", "gujarati", "gurmukhi", "kannada", "malayalam", "oriya", "tamil", "telugu", "sinhala" } },
    // Persian/Iranian scripts (incl. Arabic script, used for modern Farsi/Dari/Urdu)
    { "persic", { "arabic", "old_persian", "avestan", "inscriptional_pahlavi", "psalter_pahlavi", "manichaean", "sogdian", "old_sogdian", "chorasmian" } },
    // Semitic language scripts: Hebrew, Arabic, the Aramaic/Syriac family, Ethiopic (Ge'ez/Amharic/
    // Tigrinya), and the ancient Semitic scripts. note: `arabic` overlaps with `persic`.
    { "semitic", { "hebrew", "arabic", "syriac", "samaritan", "mandaic", "ethiopic", "phoenician", "imperial_aramaic", "old_south_arabian", "old_north_arabian", "ugaritic", "hatran", "palmyrene", "nabataean", "elymaic" } },
    // Caucasian scripts with indigenous writing systems (not transliterated into latin/cyrillic/greek:
    // Abkhaz, Chechen, Ossetian, etc. use cyrillic and are excluded)
    { "caucasian", { "armenian", "georgian", "caucasian_albanian" } },
    // African scripts with indigenous writing systems (the numerous African languages written with
    // latin/arabic/cyrillic are excluded). `ethiopic` overlaps with `semitic`.
    { "african", { "adlam", "bamum", "bassa_vah", "coptic", "egyptian_hieroglyphs", "ethiopic", "garay", "medefaidrin", "mende_kikakui", "meroitic_cursive", "meroitic_hieroglyphs", "nko", "tifinagh", "vai" } },
    // Indigenous scripts of the Americas (most native American languages use latin and are excluded;
    // Mayan hieroglyphs are not encoded in Unicode)
    { "amerindian", { "canadian_aboriginal", "cherokee", "osage" } },
    // Austronesian scripts of insular Southeast Asia and the Pacific (Oceania): the many Austronesian
    // languages written with latin (Malay, Tagalog, Hawaiian, Maori, etc.) are excluded
    { "austronesian", { "balinese", "batak", "buginese", "buhid", "cham", "hanunoo", "javanese", "kawi", "makasar", "rejang", "sundanese", "tagalog", "tagbanwa" } },
    // scripts of mainland Southeast Asia and the Himalayas: the Tai-Kadai scripts (thai, lao,
    // tai_le, tai_tham, tai_viet, new_tai_lue), Khmer, Burmese (myanmar) and Tibetan
    { "southeast_asian", { "thai", "lao", "khmer", "myanmar", "tibetan",
                           "tai_le", "tai_tham", "tai_viet", "new_tai_lue" } },
    // cuneiform and other scripts of ancient Mesopotamia
    { "mesopotamic", { "cuneiform", "old_persian", "ugaritic", "hatran", "imperial_aramaic" } },
    // indigenous scripts of the Turkic and Mongolic peoples, predating their latinisation/cyrillisation:
    // the Orkhon runes of the Gokturks and the classical Mongolian script (plus Soyombo and Phags-pa,
    // invented for the Mongol empire). modern Turkic languages (Turkish, Uyghur, Kazakh, etc.) write
    // in latin/cyrillic/arabic scripts and are covered elsewhere.
    { "turko_mongol", { "old_turkic", "mongolian", "soyombo", "phags_pa" } },
    // indigenous scripts of the Finno-Ugric/Uralic peoples, predating their latinisation/cyrillisation:
    // the Hungarian runes are the only one (Finnish, Estonian, Sami and the Russian Uralic languages
    // — Mordvin, Mari, Udmurt, Komi, Khanty, Mansi, Nenets — write in latin/cyrillic).
    { "finno_ugric_uralic", { "old_hungarian" } },
    // ancient European scripts predating the adoption of greek/latin/cyrillic: the Aegean scripts
    // (Linear A/B, Cypriot syllabary), the Anatolian scripts (Carian, Lycian, Lydian, Luwian
    // hieroglyphs), Old Italic (Etruscan/Oscan/Umbrian), Germanic runes, Irish Ogham, Old Church
    // Slavonic Glagolitic, Hungarian runes (overlaps finno_ugric_uralic) and the Gothic alphabet.
    { "ancient_european", { "linear_a", "linear_b", "cypro_minoan", "cypriot", "anatolian_hieroglyphs",
                            "carian", "lycian", "lydian", "old_italic", "runic", "ogham",
                            "glagolitic", "old_hungarian", "gothic" } },
    // every script covered by the other named subsets: the union of ideographic, indic, persic,
    // semitic, caucasian, african, amerindian, austronesian, southeast_asian, mesopotamic,
    // turko_mongol, finno_ugric_uralic and ancient_european (deduplicated).
    // effectively "all indigenous writing systems outside the latin/greek/cyrillic world".
    { "exotic", { "han", "hiragana", "katakana", "hangul", "bopomofo", "yi", "tangut", "nushu",
                  "devanagari", "bengali", "gujarati", "gurmukhi", "kannada", "malayalam", "oriya", "tamil", "telugu", "sinhala",
                  "arabic", "old_persian", "avestan", "inscriptional_pahlavi", "psalter_pahlavi", "manichaean", "sogdian", "old_sogdian", "chorasmian",
                  "hebrew", "syriac", "samaritan", "mandaic", "ethiopic", "phoenician", "imperial_aramaic", "old_south_arabian", "old_north_arabian", "ugaritic", "hatran", "palmyrene", "nabataean", "elymaic",
                  "armenian", "georgian", "caucasian_albanian",
                  "adlam", "bamum", "bassa_vah", "coptic", "egyptian_hieroglyphs", "garay", "medefaidrin", "mende_kikakui", "meroitic_cursive", "meroitic_hieroglyphs", "nko", "tifinagh", "vai",
                  "canadian_aboriginal", "cherokee", "osage",
                  "balinese", "batak", "buginese", "buhid", "cham", "hanunoo", "javanese", "kawi", "makasar", "rejang", "sundanese", "tagalog", "tagbanwa",
                  "thai", "lao", "khmer", "myanmar", "tibetan", "tai_le", "tai_tham", "tai_viet", "new_tai_lue",
                  "cuneiform",
                  "old_turkic", "mongolian", "soyombo", "phags_pa",
                  "old_hungarian",
                  "linear_a", "linear_b", "cypro_minoan", "cypriot", "anatolian_hieroglyphs", "carian", "lycian", "lydian", "old_italic", "runic", "ogham", "glagolitic", "gothic" } },
};

// named codepoint-range subsets: like unicode_script_subsets, but for ranges of codepoints
// within a single script (e.g. the accented letters of `latin`), which script names cannot
// express. each entry is (first, last, script): a codepoint matches if it falls in the range
// and belongs to the script (or any script, if the script is "*").
static const std::map<std::string, std::vector<std::tuple<uint32_t, uint32_t, std::string>>> unicode_range_subsets = {
    // precomposed Vietnamese letters: the entire Latin Extended Additional block is a contiguous
    // range of accented latin codepoints (a, a-macron-breve-tone, o-u circumflex/tone, etc.)
    { "latin_diacritics_viet", { { 0x1E00, 0x1EFF, "latin" } } },
    // precomposed Western European letters: the accented half of Latin-1 Supplement (U+00C0-U+00FF),
    // excluding the two math symbols U+00D7 (multiplication) and U+00F7 (division)
    { "latin_diacritics_western", { { 0x00C0, 0x00D6, "latin" }, { 0x00D8, 0x00FF, "latin" } } },
    // all accented latin letters: the union of latin_diacritics_viet and latin_diacritics_western
    { "latin_diacritics", { { 0x00C0, 0x00D6, "latin" }, { 0x00D8, 0x00FF, "latin" }, { 0x1E00, 0x1EFF, "latin" } } },
};

std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> argparse_allowlist_unicode_rules(std::string argstr) {
    // parse a single rule, expanding a named script subset into one rule per component script
    auto rule = argparse_allowlist_unicode_rule(argstr);

    const auto subset = unicode_script_subsets.find(std::get<2>(rule));
    if (subset == unicode_script_subsets.end()) {
        const auto rsubset = unicode_range_subsets.find(std::get<2>(rule));
        if (rsubset == unicode_range_subsets.end()) {
            return { std::move(rule) };
        }

        std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> rules;
        rules.reserve(rsubset->second.size());
        for (const auto & [first, last, script] : rsubset->second) {
            rules.emplace_back(first, last, script, std::get<3>(rule));
        }
        return rules;
    }

    std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> rules;
    rules.reserve(subset->second.size());
    for (const auto& s : subset->second) {
        rules.emplace_back(std::get<0>(rule), std::get<1>(rule), s, std::get<3>(rule));
    }
    return rules;
}

void argparse_expiring_logit_bias(const std::string& content, common_params_sampling& sparams) {
    auto elb_params = sparams.elb_params;
    elb_params.push_back({ { }, "", "" });
    auto entries = elb_params[0].entries;

    const auto lines = string_split(content, "\n");
    for (size_t i = 0; i < lines.size(); ++i) {
        auto line = string_strip(lines[i]);
        const char c0 = line.empty() ? '#' : line[0];
        if (c0 == '#') {
            LLAMA_LOG_DEBUG("%s: line %zu: comment or empty\n", __func__, i);
            continue;   // next line
        }

        // (... "EXTRACT" ... "EXTRACT" ...)
        std::vector<size_t> qq_posi = { 0 };
        auto extracts = string_extract(line, '"', qq_posi);
        qq_posi.push_back(std::string::npos);
        for (int32_t j = 0; j < int32_t(qq_posi.size()) - 1; j += 2) {
            const auto pnd_pos = line.find('#', qq_posi[j]);
            if (pnd_pos < qq_posi[j + 1]) {
                LLAMA_LOG_DEBUG("%s: line %zu: inline comment @ %zu\n", __func__, i, pnd_pos);
                line = string_strip(line.substr(0, pnd_pos));
                qq_posi.resize(j + 2);
                qq_posi.back() = std::string::npos;
                extracts.resize(j / 2);
                break;
            }
        }
        const auto last_qq_pos = qq_posi[qq_posi.size() - 2];

        auto n_char = line.length();
        const char cE = line[n_char - 1];

        LLAMA_LOG_DEBUG("%s: line %zu: %s\n", __func__, i, line.c_str());
        if ('(' == c0 && cE == ')') {
            const bool is_nested = '(' == line[1] && line[n_char - 2] == ')';
            if (is_nested) {
                if (n_char == 4) {
                    // (())
                    entries.clear();
                    LLAMA_LOG_DEBUG("%s: line %zu: persistent entry clear\n", __func__, i);
                    continue;   // next line
                }
                n_char -= 2;
                line = line.substr(1, n_char);
                LLAMA_LOG_DEBUG("%s: line %zu: persistent entry\n", __func__, i);
            }

            // (DURATION : ...)
            int32_t duration = is_nested ? -1 : 1;
            const auto cln_pos = line.find(':');
            if ((cln_pos != std::string::npos) && (1 < cln_pos) && (cln_pos < qq_posi[1])) {
                duration = std::stoi(line.substr(1, cln_pos - 1));
            }
            if (duration == 0) {
                LLAMA_LOG_DEBUG("%s: line %zu: invalid duration\n", __func__, i);
                continue;   // next line
            }

            #undef X
            #define X(T, MEMBER, DV, PRECAST) #MEMBER,
            static const std::vector<std::string> names = { X_COMMON_PARAMS_SAMPLING };

            std::vector<float> addsubs(names.size(), 0.0f);
            bool is_epb = false;

            // (... : SPARAM ...)
            const auto window = line.substr(last_qq_pos + 1);
            for (int j = 0; j < names.size(); ++j) {
                const auto& name = names[j];
                auto pos = window.find(name);
                if (pos != std::string::npos) {
                    pos += name.length();
                    auto next_pos = window.find(",", pos + 1);
                    if (next_pos == std::string::npos) {
                        next_pos = n_char - 1;
                    }
                    auto sub = string_strip(window.substr(pos, next_pos - pos));
                    if (sub[0] == '~') {
                        addsubs[j] += std::stof(sub.substr(1));
                        is_epb = true;
                        LLAMA_LOG_DEBUG("%s: line %zu: bias = %f\n", __func__, i, addsubs[j]);
                    }
                }
            }

            auto& phrases = extracts;
            if (phrases.empty()) {
                if (is_epb) {
                    phrases.push_back("");
                } else {
                    continue;   // next line
                }
            }

            int32_t max_keyword_len = 0;
            const auto n_phrase = phrases.size();
            std::vector<float> biases;
            bool is_range = false;

            if (!is_epb) {
                // (... : BIAS ...)
                const auto cln_rpos = line.rfind(':');
                auto sub = line.substr(cln_rpos + 1, n_char - cln_rpos - 2);
                if (sub.find("~") != std::string::npos) {
                    // (... : BIAS ~ BIAS)
                    const auto splits = string_split(sub, '~');
                    biases.push_back(std::stof(splits.front()));
                    LLAMA_LOG_DEBUG("%s: line %zu: logit bias = %f\n", __func__, i, biases.back());
                    biases.push_back(std::stof(splits.back()));
                    LLAMA_LOG_DEBUG("%s: line %zu: logit bias = %f\n", __func__, i, biases.back());
                    is_range = true;
                } else {
                    // (... : BIAS, BIAS, ..., BIAS)
                    for (const auto& split: string_split(sub, ',')) {
                        if (!split.empty()) {
                            biases.push_back(std::stof(split));
                            LLAMA_LOG_DEBUG("%s: line %zu: logit bias = %f\n", __func__, i, biases.back());
                        }
                    }
                }
                if (biases.empty()) {
                    continue;   // next line
                }
            } else {
                for (const auto& keyword: phrases) {
                    LLAMA_LOG_DEBUG("%s: line %zu: keyword = \"%s\"\n", __func__, i, keyword.c_str());
                    max_keyword_len = std::max(SSIZE(keyword), max_keyword_len);
                }
                LLAMA_LOG_DEBUG("%s: line %zu: max_keyword_len = %d\n", __func__, i, max_keyword_len);
            }

            common_params_sampling::elb_param::elb_entry entry = {
                max_keyword_len,
                std::vector<int32_t>(n_phrase, 0),
                std::move(addsubs),
                std::vector<bool>(n_phrase, false),
                std::move(phrases),
                std::move(biases),
                duration,
                is_range
            };
            if (is_nested) {
                entries.push_back(entry);
            }
            elb_params.back().entries.push_back(std::move(entry));
            continue;   // next line
        }

        if (last_qq_pos > 0) {
            elb_params.back().op = string_strip(line.substr(last_qq_pos + 1));
        }

        auto& exitwords = extracts;
        if (exitwords.empty()) {
            string_process_escapes(line);
            exitwords.push_back(std::move(line));
        }

        // maybe support multiple exitwords in future
        elb_params.back().exitword = std::move(exitwords[0]);

        elb_params.push_back({ entries, "", "" });
    }

    sparams.elb_params = std::move(elb_params);
}
