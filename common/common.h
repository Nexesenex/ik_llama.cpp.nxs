//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

// Various helper functions and utilities

#pragma once

#include "llama.h"

#include "sampling.h"

#define LOG_NO_FILE_LINE_FUNCTION
#include "log.h"
#include <set>
#include <cmath>
#include <string>
#include <sstream>
#include <string_view>
#include <vector>
#include <random>
#include <thread>
#include <unordered_map>
#include <tuple>
#include <map>
#include <sstream>
#include <variant>

#ifdef _WIN32
#define DIRECTORY_SEPARATOR '\\'
#else
#define DIRECTORY_SEPARATOR '/'
#endif // _WIN32

// Reduce a batch size to the largest {1, 1.25, 1.5, 1.75} * 2^k value
// strictly below it, e.g. 384 -> 320 -> 256 -> 224 -> 192 -> 160 -> 128 ->
// 112 -> 96 -> ... -> 1 -> 0 (0 means no further reduction is possible).
static inline int32_t common_next_batch_size(int32_t n_batch) {
    if (n_batch <= 1) {
        return 0;
    }
    int64_t p = 1; // highest power of two <= n_batch
    while (p * 2 <= n_batch) {
        p *= 2;
    }
    const int64_t q = p / 4; // mantissa quarter-step within [p, 2p)
    int64_t next;
    if (n_batch > p) {
        if (n_batch > p + 3 * q) {
            next = p + 3 * q;
        } else if (n_batch > p + 2 * q) {
            next = p + 2 * q;
        } else if (n_batch > p + q) {
            next = p + q;
        } else {
            next = p;
        }
    } else {
        next = p - (p / 8 > 1 ? p / 8 : 1); // top of the octave below
    }
    return next > 0 ? (int32_t) next : 0;
}

#define die(msg)          do { fputs("error: " msg "\n", stderr);                exit(1); } while (0)
#define die_fmt(fmt, ...) do { fprintf(stderr, "error: " fmt "\n", __VA_ARGS__); exit(1); } while (0)

#define print_build_info() do {                                                                     \
    fprintf(stderr, "%s: build = %d (%s)\n",      __func__, LLAMA_BUILD_NUMBER, LLAMA_COMMIT);      \
    fprintf(stderr, "%s: built with %s for %s\n", __func__, LLAMA_COMPILER, LLAMA_BUILD_TARGET);    \
} while(0)

#define DEFAULT_MODEL_PATH "models/7B/ggml-model-f16.gguf"

// Duty-cycle throttle (CLI, single-threaded).
struct common_power_throttle {
    int32_t percent = 100;
    double  batch_avg_us = 0.0;
    double  token_avg_us = 0.0;
};

void    common_power_throttle_init(common_power_throttle & throttle, int32_t percent);
bool    common_power_throttle_enabled(const common_power_throttle * throttle);
int64_t common_power_sleep_us(double work_us, int32_t percent);
int     common_power_decode(llama_context * ctx, llama_batch batch, common_power_throttle * throttle);

struct common_time_meas {
    common_time_meas(int64_t & t_acc, bool disable = false);
    ~common_time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

struct llama_lora_adapter_info {
    std::string path;
    float scale;
};

struct llama_lora_adapter_container : llama_lora_adapter_info {
    struct llama_lora_adapter * adapter;
};

using llama_tokens = std::vector<llama_token>;

// build info
extern int LLAMA_BUILD_NUMBER;
extern int LLAMA_NEXES_COMMITS;
extern char const * LLAMA_COMMIT;
extern char const * LLAMA_COMPILER;
extern char const * LLAMA_BUILD_TARGET;
extern char const * LLAMA_BUILD_BRANCH;
extern char const * LLAMA_BUILD_DATE;
extern char const * LLAMA_BUILD_LAST_MERGED_PR;
extern char const * LLAMA_BUILD_CUDA_VERSION;
extern char const * LLAMA_BUILD_LAST_COMMIT;
extern char const * LLAMA_BUILD_GGML_CUDA;

struct llama_control_vector_load_info;

//
// CPU utils
//

int32_t cpu_get_num_physical_cores();
int32_t cpu_get_num_logical_cores();
int32_t cpu_get_num_math();

// P-cores, one thread per physical core (no E-cores, no SMT siblings)
// Linux: CPUID + thread_siblings_list. Windows: EfficiencyClass (highest=P),
// flat ids in RelationProcessorCore order, as in ggml.c. Empty = no hybrid/opt-out.
std::vector<int32_t> cpu_get_math_cpus();

// E-cores, one per physical core (Intel hybrid)
std::vector<int32_t> cpu_get_efficiency_cpus();

// explicit affinity, else auto-detected math CPUs
std::vector<int32_t> cpu_affinity_resolve(const std::vector<int32_t> & cpus, bool auto_detect);

// explicit affinity, else auto-detected E-cores
std::vector<int32_t> cpu_affinity_resolve_draft(const std::vector<int32_t> & cpus, bool auto_detect);

// resolve in place: explicit lists are filtered, auto selects P-cores; an
// empty auto result warns and leaves pinning disabled. Automatic pinning is
// also disabled when the batch thread count exceeds the P-core list, because
// stacking a large prompt pool on the P-cores collapses throughput.
void common_cpu_affinity_resolve(std::vector<int32_t> & cpus, bool auto_detect, int n_threads_batch = -1);

// install a resolved affinity on a context and log it
void common_cpu_affinity_apply(llama_context * ctx, const std::vector<int32_t> & cpus, const char * who);

bool cpu_affinity_parse_mask (const std::string & value, std::vector<int32_t> & cpus);
bool cpu_affinity_parse_range(const std::string & value, std::vector<int32_t> & cpus);

enum llama_example {
    LLAMA_EXAMPLE_COMMON,
    LLAMA_EXAMPLE_SPECULATIVE,
    LLAMA_EXAMPLE_MAIN,
    LLAMA_EXAMPLE_EMBEDDING,
    LLAMA_EXAMPLE_PERPLEXITY,
    LLAMA_EXAMPLE_RETRIEVAL,
    LLAMA_EXAMPLE_PASSKEY,
    LLAMA_EXAMPLE_IMATRIX,
    LLAMA_EXAMPLE_BENCH,
    LLAMA_EXAMPLE_SERVER,
    LLAMA_EXAMPLE_CVECTOR_GENERATOR,
    LLAMA_EXAMPLE_EXPORT_LORA,
    LLAMA_EXAMPLE_MTMD,
    LLAMA_EXAMPLE_LOOKUP,
    LLAMA_EXAMPLE_PARALLEL,
    LLAMA_EXAMPLE_TTS,
    LLAMA_EXAMPLE_DIFFUSION,
    LLAMA_EXAMPLE_FINETUNE,

    LLAMA_EXAMPLE_COUNT,
};

//
// CLI argument parsing
//

// dimensionality reduction methods, used by cvector-generator
enum dimre_method {
    DIMRE_METHOD_PCA,
    DIMRE_METHOD_MEAN,
};

// reasoning API response format (not to be confused as chat template's reasoning format)
enum common_reasoning_format {
    COMMON_REASONING_FORMAT_NONE,
    COMMON_REASONING_FORMAT_AUTO,
    COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY, // Extract thinking tag contents and return as `message.reasoning_content`, or leave inline in <think> tags in stream mode
    COMMON_REASONING_FORMAT_DEEPSEEK,        // Extract thinking tag contents and return as `message.reasoning_content`, including in streaming deltas.
};

enum common_webui {
    COMMON_WEBUI_NONE,
    COMMON_WEBUI_AUTO,
    COMMON_WEBUI_LLAMACPP,
};

enum common_checkpoint_eviction {
    COMMON_CHECKPOINT_EVICTION_FIFO,
    COMMON_CHECKPOINT_EVICTION_VARIANCE,
    COMMON_CHECKPOINT_EVICTION_LCP,
    COMMON_CHECKPOINT_EVICTION_STREAMLINED
};

common_webui common_webui_from_name(const std::string& format);

common_checkpoint_eviction common_checkpoint_eviction_from_name(const std::string & format);


struct thinking_tokens {
    bool exclude = true;
    std::string begin = "<think>";
    std::string end = "</think>";
};

thinking_tokens thinking_tokens_from_string(const std::string& format);

enum common_speculative_type {
    COMMON_SPECULATIVE_TYPE_NONE,          // no speculative decoding
    COMMON_SPECULATIVE_TYPE_DRAFT,         // draft model
    COMMON_SPECULATIVE_TYPE_DFLASH,        // DFlash draft model
    COMMON_SPECULATIVE_TYPE_DSPARK,
    COMMON_SPECULATIVE_TYPE_MTP,           // MTP model
    COMMON_SPECULATIVE_TYPE_EAGLE3,        // eagle draft model
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,  // simple self-speculative decoding
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,   // self-speculative decoding with n-gram keys only
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, // self-speculative decoding with n-gram keys and 4 m-gram values
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,   // self-speculative decoding with 3-level n-gram cache
    COMMON_SPECULATIVE_TYPE_SUFFIX,        // self-speculative suffix-decoding (arXiv:2411.04975)
    COMMON_SPECULATIVE_TYPE_COUNT          // number of types, unknown type
};

std::string common_speculative_type_name_str();
enum common_speculative_type common_speculative_type_from_name(const std::string & name);
std::string common_speculative_type_to_str(enum common_speculative_type type);
bool common_speculative_type_is_dflash_family(enum common_speculative_type type);
bool common_speculative_type_uses_target_features(enum common_speculative_type type);
bool common_speculative_type_is_self_spec(enum common_speculative_type type);

struct common_speculative_stage_params {
    common_speculative_type type = COMMON_SPECULATIVE_TYPE_NONE;

    int32_t n_max = -1;
    int32_t n_min = -1;
    float   p_min = -1.0f;
    bool    p_min_auto = false;
    int32_t mtp_heads = -1;

    uint16_t ngram_size_n = 0;
    uint16_t ngram_size_m = 0;
    uint16_t ngram_min_hits = 0;

    int32_t suffix_min_match_len = -1;
    int32_t suffix_max_depth = -1;
    std::string suffix_corpus;

    bool has_n_max_override() const { return n_max >= 0; }
    bool has_n_min_override() const { return n_min >= 0; }
    bool has_p_min_override() const { return p_min >= 0.0f; }
    bool has_p_min_auto() const { return has_p_min_override() && p_min_auto; }
    bool has_mtp_heads_override() const { return mtp_heads >= 0; }
    bool has_ngram_size_n_override() const { return ngram_size_n > 0; }
    bool has_ngram_size_m_override() const { return ngram_size_m > 0; }
    bool has_ngram_min_hits_override() const { return ngram_min_hits > 0; }
    bool has_suffix_min_match_len_override() const { return suffix_min_match_len >= 0; }
    bool has_suffix_max_depth_override() const { return suffix_max_depth >= 0; }
    bool has_suffix_corpus_override() const { return !suffix_corpus.empty(); }
};

struct common_params_model {
    std::string path        = ""; // model local path                                       // NOLINT
    std::string url         = ""; // model url to download                                  // NOLINT
    std::string hf_repo     = ""; // HF repo                                                // NOLINT
    std::string hf_file     = ""; // HF file                                                // NOLINT
    std::string docker_repo = ""; // Docker repo                                            // NOLINT
};

struct common_ngram_mod;

struct common_params_speculative {
    common_speculative_type type = COMMON_SPECULATIVE_TYPE_NONE; // type of speculative decoding

    // Generic speculative checkpoint mode, recurrent spelling is a compatibility alias.
    int spec_ckpt_mode = LLAMA_SPEC_CKPT_AUTO;

    std::string devices;
    std::string params;
    int32_t n_threads = -1;
    int32_t n_threads_batch = -1;

    int32_t n_max = 16; // number of tokens to draft during speculative decoding
    int32_t n_min = 0; // minimum number of tokens to draft during speculative decoding
    std::vector<common_speculative_stage_params> stages; // explicit stage chain for single-spec or self-spec + model fallback
    int32_t mtp_heads = 1; // MTP heads to use; 1 is the default, while >1 and 0 (all model heads) are experimental

    // Samplers for DFlash2
    float    draft_temperature = 0.0f;
    uint32_t draft_seed = LLAMA_DEFAULT_SEED;

    float   p_split = 0.1f; // speculative decoding split probability
    float   p_min = 0.75f; // minimum speculative decoding probability (greedy)

    // ngram-based speculative decoding

    uint16_t ngram_size_n = 12; // ngram size for lookup
    uint16_t ngram_size_m = 48; // mgram size for speculative tokens
    uint16_t ngram_min_hits = 1; // minimum hits at ngram/mgram lookup for mgram to be proposed

    std::shared_ptr<common_ngram_mod> ngram_mod;

    // suffix-decoding specific
    int32_t     suffix_min_match_len = 5;  // minimum context match length
    int32_t     suffix_max_depth     = 64; // suffix tree maximum depth
    std::string suffix_corpus;             // path to corpus file for offline pre-warming (.json or .bin)

    std::string lookup_cache_static;  // path of static ngram cache file for lookup decoding           // NOLINT
    std::string lookup_cache_dynamic; // path of dynamic ngram cache file for lookup decoding          // NOLINT

    // draft-model speculative decoding
    struct common_params_model mparams_dft;

    llama_model * model_dft = nullptr; // a llama_model that can be shared by multiple speculative contexts

    llama_context_params cparams_dft; // these are the parameters for the draft llama_context

    // storage for the pointers in cparams_dft
    std::string cuda_params;
    std::vector<std::pair<int,int>> offload_policy;

    // draft affinity from --draft-params; empty = inherit the target
    std::vector<int32_t> cpu_affinity;
    bool cpu_affinity_configured = false; // a draft affinity was requested
    std::vector<int32_t> cpu_affinity_inherited; // stable storage for inherited draft affinity

    int32_t n_ctx = 0;  // draft context size
    int32_t n_gpu_layers = -1; // number of layers to store in VRAM for the draft model (-1 - use default)

    std::string model = ""; // draft model for speculative decoding
    std::vector<std::pair<std::string, std::string>> replacements; // main to speculative model replacements
    std::string cache_type_k = ""; // KV cache data type for K for the draft model
    std::string cache_type_v = ""; // KV cache data type for V for the draft model

    bool autotune = false; // automatically optimize speculative params for max tokens/sec
    bool  p_min_auto = false;
    float max_loss = 0.01f; // p_min=auto: fraction of time that drafting may lose against decoding without it

    bool has_dft() const {
        // external draft model present only when -md is set
        return !model.empty();
    }

    std::vector<common_speculative_stage_params> get_resolved_stages() const;
    common_params_speculative with_stage_overrides(const common_speculative_stage_params & stage) const;
    bool has_stage_chain() const;
    bool has_stage_type(common_speculative_type stage_type) const;
    bool has_dflash_family_stage() const;
    bool uses_target_features() const;
    void remove_stage_type(common_speculative_type stage_type);
    bool has_composite_stage_chain() const;
    bool needs_dft_model() const;
    void clear_dft();
    int32_t get_max_stage_n_max() const;
    int32_t get_min_usable_stage_n_min() const;

};

bool common_speculative_validate_chain(const common_params_speculative & params, std::string * error = nullptr);
std::string common_speculative_stage_chain_to_str(const common_params_speculative & params);

struct gpt_params {
    std::string devices;
    std::string kv_devices; // --kv-devices: restrict attention/KV placement to these devices (empty = all in --device)
    uint32_t seed                 = LLAMA_DEFAULT_SEED; // RNG seed

    int32_t n_threads             = cpu_get_num_math();
    int32_t n_threads_batch       =      -1; // number of threads to use for batch processing (-1 = use n_threads)
    std::vector<int32_t> cpu_affinity;       // logical CPU ids to pin worker threads to, resolved at parse (empty = no pinning)
    bool    cpu_affinity_configured = false; // a CPU affinity option was given (tells --no-cpu-affinity apart from unset in --draft-params)
    bool    cpu_affinity_auto       = false; // --cpu-affinity/-ca: pick physical P-cores at parse
    int32_t cpu_power_cap         = 100;     // --cpu-power: N% of the hardware maximum
    bool    cpu_power_set         = false;   // --cpu-power was given (100 = reset)
    int32_t power_sleep           = 100;     // --power-sleep: duty cycle, 100 = off

    // IK_OPENMP: Sensible defaults for barrier strategy based on compiler
    // Clang: custom atomic barrier is ~2x faster for token gen
    // MSVC: OpenMP barrier is faster
    // Use -gbtt to override: ">N", "<N", ">=N", "<=N", "==N"

    // Param -gbtt	| TG (n_batch=1)	| MTP/PP (n_batch<32)	| Large PP (n_batch>32)
    // --------------------------------------------------------------------------------
    // <1			| OpenMP			| OpenMP				| OpenMP
    // <=1			| Custom			| OpenMP				| OpenMP
    // <32			| Custom			| Custom				| OpenMP
    // >1			| OpenMP			| Custom				| Custom
    // >=32			| OpenMP			| OpenMP				| Custom
    // >=1			| Custom			| Custom				| Custom

#if defined(__clang__)
    std::string ggml_batch_thread_thresh = ">=32"; // Clang: split barrier (OpenMP for TG, custom for PP).
#elif defined(_MSC_VER)
    std::string ggml_batch_thread_thresh = "<1";  // MSVC: Uses always OpenMP barrier
#else
    std::string ggml_batch_thread_thresh = ">=32";  // IK's switch: use OpenMP barrier for TG, custom barrier for PP
#endif

    // OMP runtime controls (empty = leave process env untouched).
    // Applied via common_apply_omp_env() BEFORE the first OpenMP parallel
    // region (i.e. before llama_backend_init / model load / ggml compute),
    // so bench scripts can sweep OMP options without relaunching manually.
    // NOTE: OMP_NUM_THREADS is deliberately NOT managed here: ggml uses
    // `#pragma omp parallel num_threads(n_threads)`, so -t/--threads wins.
    // Bench-measured defaults (Arrow Lake 265K / libomp 23.1.3): PASSIVE +
    // KMP_BLOCKTIME=200. An unset BLOCKTIME behaves like ~0 in libomp 23
    // (threads sleep immediately, TG collapses ~2x), so the default is set
    // explicitly. Override per-run via the typed flags; pass an empty value
    // (e.g. --omp-wait-policy "") to leave a var truly untouched.
    std::string omp_wait_policy  = "PASSIVE"; // ACTIVE | PASSIVE  (OMP_WAIT_POLICY)
    std::string omp_proc_bind    = ""; // false|true|master|close|spread (OMP_PROC_BIND)
    std::string omp_places       = ""; // e.g. cores | threads | sockets (OMP_PLACES)
    std::string omp_dynamic      = ""; // TRUE | FALSE (OMP_DYNAMIC)
    std::string omp_schedule     = ""; // e.g. static | dynamic,64 | guided | auto (OMP_SCHEDULE)
    std::string omp_thread_limit = ""; // e.g. 20 (OMP_THREAD_LIMIT)
    std::string omp_max_active_levels = ""; // e.g. 1 (OMP_MAX_ACTIVE_LEVELS; ggml uses no nesting, 1 guards nested libs)
    std::string omp_stacksize    = ""; // e.g. 8M (OMP_STACKSIZE)
    std::string omp_blocktime    = "200"; // ms to spin before sleeping, libomp/libiomp (KMP_BLOCKTIME)
    std::string omp_affinity     = ""; // libomp/libiomp affinity string (KMP_AFFINITY)
    std::vector<std::string> omp_env;  // generic repeatable passthrough: "VAR=VAL" (OMP_*/KMP_*/GOMP_*)
    bool        omp_display_env  = false; // OMP_DISPLAY_ENV=TRUE + OMP_DISPLAY_AFFINITY=TRUE

    // GGML CPU-backend env controls (same CLI pattern as OMP above).
    // Applied via common_apply_ggml_cpu_env() BEFORE backend init / model
    // load: several vars are read once into statics, so startup application
    // is required (mid-process changes have no effect).
    // Value vars: empty = untouched. Presence flags: 0 = untouched,
    // >0 = set VAR=1, <0 = force-remove VAR from the process env.
    std::string ggml_moe_prefetch_ahead = ""; // int, splits prefetched ahead (ggml default 3)
    std::string ggml_hybrid             = ""; // "0" disables hybrid P/E-core detection (e.g. Process Lasso)
    int         ggml_sched_debug        = 0;  // GGML_SCHED_DEBUG
    int         ggml_moe_prefetch_debug = 0;  // GGML_MOE_PREFETCH_DEBUG
    std::vector<std::string> ggml_env;        // generic repeatable passthrough: "VAR=VAL" (any GGML_*)

    // GGML CUDA-backend env controls (same CLI pattern as CPU above).
    // Applied via common_apply_ggml_cuda_env() BEFORE backend init / model
    // load: device order must land before the first CUDA call, and several
    // vars are read once into statics.
    // Value vars: empty = untouched. Presence flags: 0 = untouched,
    // >0 = set VAR=1, <0 = force-remove VAR from the process env
    // (--no- always removes, regardless of the var's polarity).
    std::string cuda_device_order   = ""; // FASTEST_FIRST | PCI_BUS_ID (ggml defaults to PCI_BUS_ID on Windows)
    std::string cuda_visible_devices = ""; // e.g. "0,1" (CUDA_VISIBLE_DEVICES, read by the CUDA runtime at init)
    std::string cuda_pinned_cap_gib = ""; // int GiB WDDM pinned-memory cap (GGML_CUDA_PINNED_CAP_GIB)
    std::string cuda_host_chunk_gib = ""; // int GiB host weight-buffer chunking (GGML_CUDA_HOST_CHUNK_GIB)
    int         cuda_enable_unified_memory = 0; // GGML_CUDA_ENABLE_UNIFIED_MEMORY
    int         cuda_no_pinned             = 0; // GGML_CUDA_NO_PINNED
    int         cuda_no_pinned_weights     = 0; // GGML_CUDA_NO_PINNED_WEIGHTS (mmap weights, pinned staging)
    int         cuda_host_malloc_thp       = 0; // GGML_CUDA_HOST_MALLOC_THP (Linux hugepages)
    int         cuda_disable_graphs        = 0; // GGML_CUDA_DISABLE_GRAPHS
    int         cuda_register_host         = 0; // GGML_CUDA_REGISTER_HOST

    int32_t n_predict             =      -1; // new tokens to predict
    int32_t n_ctx                 =       0; // context size
    int32_t n_batch               =    2048; // logical batch size for prompt processing (must be >=32 to use BLAS)
    int32_t n_ubatch              =     512; // physical batch size for prompt processing (must be >=32 to use BLAS)
    int32_t n_keep                =       0; // number of tokens to keep from initial prompt
    int32_t n_chunks              =      -1; // max number of chunks to process (-1 = unlimited)
    int32_t n_parallel            =       1; // number of parallel sequences to decode
    int32_t n_sequences           =       1; // number of sequences to decode
    float   p_split               =    0.1f; // speculative decoding split probability
    int32_t n_gpu_layers          =      -1; // number of layers to store in VRAM (-1 - use default)
    int32_t main_gpu              =       0; // the GPU that is used for scratch and small tensors
    int32_t max_gpu_per_split     =       0; // max number of GPUs to use at a time for split mode "graph" / "tenpar"
    float   split_adjust_step_frequency = 0.5f; // < 1: legacy formula (inverted), >= 1: direct layer count
    bool    split_adjust_vram_aware = false;    // use VRAM-aware selection in adjust_split
    bool    split_adjust_not_used = false;      // dismiss adjust_split entirely
    float   split_tensor_split_factor   = 1.0f; // factor for proportional split (neutral: 1.0, you can test: 0.75)
    float   split_vram_free_factor      = 0.0f; // factor for VRAM availability (neutral: 0.0, you can test: 0.75)
    float   split_usage_penalty_factor  = 0.0f; // factor for memory usage penalty (neutral: 0.0, you can test: 0.25)
    float   split_vram_reserve_factor[128] = {0}; // per-GPU VRAM reserve factor (<1: fraction reserved, >1: direct limit %)
    int32_t split_granularity           = 32;   // round-up ceiling for base-16 FFN/output TP split granularity (power of 2 recommended: 16=fine packing, 128=kernel efficiency)
    int32_t ncmoe                 =       0; // number of highest-numbered MoE layers kept in CPU memory
    size_t moe_cache_size         =       0; // total GPU cache budget in bytes for CPU-resident MoE experts
    int32_t moe_cache_layers      =       0; // total number of CPU-resident MoE expert layers to cache on GPUs
    enum llama_moe_cache_policy moe_cache_policy = LLAMA_MOE_CACHE_POLICY_LRU;
    double moe_cache_cpu_share   =     0.0; // fixed fraction of unique cache misses assigned to CPU
    bool    moe_cache_async       =   false; // use the CUDA hybrid MoE FFN executor
    int32_t fit_margin            =       0; // safety margin for auto-fit in MiB
    bool    fit                   =   false; // automatically fit model (for now just using MoE tensor overrides)
    int32_t worst_graph_tokens    =       0; // number of tokens to use when reserving the worst graph
    float   tensor_split[128]     =     {0}; // how split tensors should be distributed across GPUs
    bool    tensor_split_strict   =   false; // interpret -ts values as exact layer counts per GPU, not ratios
    int32_t grp_attn_n            =       1; // group-attention factor
    int32_t grp_attn_w            =     512; // group-attention width
    int32_t n_print               =      -1; // print token count every n tokens (-1 = disabled)
    float   rope_freq_base        =    0.0f; // RoPE base frequency
    float   rope_freq_scale       =    0.0f; // RoPE frequency scaling factor
    float   yarn_ext_factor       =   -1.0f; // YaRN extrapolation mix factor
    float   yarn_attn_factor      =   -1.0f; // YaRN magnitude scaling factor
    float   yarn_beta_fast        =   -1.0f; // YaRN low correction dim
    float   yarn_beta_slow        =   -1.0f; // YaRN high correction dim
    int32_t yarn_orig_ctx         =       0; // YaRN original context length
    float   defrag_thold          =   -1.0f; // KV cache defragmentation threshold
    float   ban_phrases_bias      = -999.0f; // logit bias applied to ban phrases
    int32_t max_extra_alloc_MiB   =     256; // additional VRAM per GPU the scheduler may allocate for more efficient compute graph evaluation
    int32_t nrep                  =       1; // number of repetitions used in sweep bench
    int32_t sweep_stride          =       1;
    bool    sweep_memory          =   false;
    bool    sweep_bench           =   false;

    ggml_backend_sched_eval_callback cb_eval = nullptr;
    void * cb_eval_user_data                 = nullptr;

    ggml_numa_strategy numa = GGML_NUMA_STRATEGY_DISABLED;

    enum llama_split_mode        split_mode        = LLAMA_SPLIT_MODE_LAYER; // how to split the model across GPUs
    enum llama_rope_scaling_type rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
    enum llama_pooling_type      pooling_type      = LLAMA_POOLING_TYPE_UNSPECIFIED; // pooling type for embeddings
    enum llama_attention_type    attention_type    = LLAMA_ATTENTION_TYPE_UNSPECIFIED; // attention type for embeddings

    // // sampling parameters
    struct common_params_sampling sparams;
    struct common_params_speculative speculative;

    std::string model                = ""; // model path
    std::string model_alias          = "unknown"; // model alias
    std::string model_url            = ""; // model url to download
    std::string hf_token             = ""; // HF token
    std::string hf_repo              = ""; // HF repo
    std::string hf_file              = ""; // HF file
    std::string token_embd_path      = ""; // GGUF file overriding token_embd.weight (may hold a single tensor)
    std::string output_weight_path   = ""; // GGUF file overriding output.weight (may hold a single tensor)
    std::string prompt               = "";
    std::string prompt_file          = ""; // store the external prompt file name
    bool prompt_is_binary            = false; // don't fool around when the prompt contains binary data (as it is for multiple choice)
    std::string path_prompt_cache    = ""; // path to file for saving/loading prompt eval state
    std::string input_prefix         = ""; // string to prefix user inputs with
    std::string input_suffix         = ""; // string to suffix user inputs with
    std::string logdir               = ""; // directory in which to save YAML log files
    std::string lookup_cache_static  = ""; // path of static ngram cache file for lookup decoding
    std::string lookup_cache_dynamic = ""; // path of dynamic ngram cache file for lookup decoding
    std::string logits_file          = ""; // file for saving *all* logits
    std::string rpc_servers          = ""; // comma separated list of RPC servers

    std::string cuda_params          = ""; // comma separated list of cuda parameters key=value1,key2=value2

    // =========================================================================
    // GPU clock-elevation flags (Windows, WDDM GPUs only). Summary of defaults:
    //
    //   --shark     [N[,N,...]]  interval default 25 ms;        off by default (empty)
    //   --poller-nvapi   [N[,N,...]]  interval default 50 ms;        off by default (empty)
    //   --poller-warmup-fma      [FMA1,...]   FMA default 32768;             off by default (empty)
    //   --poller-warmup-mma    [MMA1,...]   HMMA default 8192 (tensor cores);  off by default (empty)
    //   --poller-ping-fma-amplitude [FMA1,...]   FMA default 8192;              off by default (empty)
    //   --poller-warmup-mem     [N1,N2,...]  per-GPU 2 MiB burst count (bare = 1); off by default (empty)
    //   --poller-warmup-interval [N1,N2,...]  per-GPU warmup token interval (mma/fma/mem); default 1 (every batch)
    //   --poller-warmup-start [N1,N2,...]  per-GPU first-fire TG token (mma/fma/mem); default 2 (second token)
    //   --poller-fma-occupancy [N1,N2,...]  per-GPU FMA burst grid occupancy %; default 50 (0 = disabled, 100 = full grid)
    //   --poller-mma-occupancy [N1,N2,...]  per-GPU MMA burst grid occupancy %; default 50 (0 = disabled, 100 = full grid)
    //   --poller-mem-occupancy [N1,N2,...]  per-GPU mem-companion L2 occupancy %; default 25 (0 = disabled, 100 = full 2 MiB)
    //     (occupancy defaults 50/50/25 also apply whenever the matching FMA/MMA/mem poller is used, without the flag)
    //   --poller-activity-fma [FMA1,...]   FMA default 8192 (decode-solicited);  off by default (empty)
    //   --poller-activity-mma   [MMA1,...]   HMMA default 8192 (decode-solicited); off by default (empty)
    //   --poller-sync        [N[,N,...]]  interval default 25 ms;        off by default (empty)
    //   --poller-ping-mem [N[,N,...]]  interval default 200 ms;       off by default (empty)
    //   --poller-ping-fma [N[,N,...]]  interval default 100 ms;       off by default (empty)
    //   --poller-ping-mma [N[,N,...]]  interval default 100 ms;       off by default (empty)
    //
    //   - Off by default means an empty vector (flag not given).
    //   - A bare flag (no value) activates it for every WDDM GPU at the default.
    //   - Supplying one value broadcasts it to every WDDM GPU.
    //   - Supplying a comma list maps positionally, in ggml device order
    //     (TCC devices don't consume a slot); 0 in the list disables that GPU.
    //   - All of these except --shark accept a per-GPU comma/N-value array.
    //   - P-state forcing kicks in on top of the pollers; temp limit 85 C stops
    //     the external poller.
//   - --poller-warmup-fma / --poller-ping-fma-amplitude FMA scale down as the prompt fills the context,
    //     split into 256 brackets in 8 slices of 32 (scale in 1/256ths of the
    //     full budget): slices 1-2 fall 2x faster than baseline, slices 3-4 at
    //     baseline pace, slices 5-7 at half pace, and slice 8 issues no FMA at
    //     all (the KV cache is nearly full, so real attention work suffices).
    // =========================================================================

    // Legacy GPU clock elevation via external gpu_poller.exe (Windows only, --shark)
    bool   shark_enable            = false;
    // Per-WDDM-GPU poller interval(s) in ms. One value applies to all WDDM GPUs;
    // a comma list maps positionally (fewer values than GPUs: only those GPUs).
    // e.g. --shark 20,40 : GPU0=20 ms, GPU1=40 ms. Empty = off (default); bare
    // --shark applies 25 ms to all WDDM GPUs.
    std::vector<int> shark_interval_ms = {};
    std::string shark_path         = "gpu_poller.exe";
    std::vector<std::string> shark_args; // additional arguments passed to the poller (e.g. --interval 20)
    int    shark_temp_limit        = 85;   // temperature limit in Celsius (stops poller if exceeded)

    // In-process NVAPI poller - forces high P-states on WDDM GPUs (Windows only, --poller-nvapi N)
    bool   poller_nvapi_enable          = false;
    // Same per-WDDM-GPU mapping as shark_interval_ms (default 50 for all);
    // 0 in the list turns polling off for that GPU, --poller-nvapi 0 disables the poller.
    // Empty = off (default); bare --poller-nvapi applies 50 ms to all WDDM GPUs.
    std::vector<int> poller_nvapi_interval_ms = {};

    // Per-card heat protection thresholds in Celsius (--poller-temps / -pt).
    // First value = pause temp, second = resume temp: a GPU reaching the pause
    // temp is skipped (no NVAPI queries, no warmup burst) until it cools below
    // the resume temp. A single value N sets pause = N with resume = N - 10°C
    // hysteresis. Empty = default 85,75 (bare keeps defaults); a 0 pause temp
    // disables heat protection.
    std::vector<int> poller_temps = {};    // e.g. --poller-temps 85,75 : pause at 85°C, resume below 75°C

    // CUDA heartbeat keep-alive - warm up WDDM GPUs during TG to keep clocks elevated (Windows only)
    // FMA chain length per non-TCC (WDDM) GPU, in device order. Single value
    // broadcasts to every WDDM GPU; 0 disables a GPU. Empty = disabled.
    std::vector<int> poller_warmup_fma_strength;     // e.g. --poller-warmup-fma 262144,393216 : GPU0=262144 FMA, GPU1=393216 FMA; 0 disables that GPU
    // FMA ping strength per WDDM GPU (same broadcast mapping as poller_warmup_fma_strength).
    // Default ~1 ms.
    std::vector<int> poller_ping_fma_amplitude;    // e.g. --poller-ping-fma-amplitude 8192,98304 : stronger ping per cycle; 0 disables that GPU
    // MMA (tensor-core) ping strength per WDDM GPU for the autonomous --poller-ping-mma thread
    // (same broadcast mapping as poller_ping_fma_amplitude; ~1000x FLOPs per instruction vs scalar
    // FMA). Default 8192; 0 disables that GPU.
    std::vector<int> poller_ping_mma_amplitude = {};   // e.g. --poller-ping-mma-amplitude 4096,8192

    // Decode-gated mem-clock companion (--poller-warmup-mem N[,N,...]). Per-WDDM-GPU burst count:
    // the number of 2 MiB passes over the companion buffer per TG batch, mirroring the
    // poller-warmup-fma cadence (mem-only, FMA-free). Single value broadcasts to every WDDM
    // GPU (bare --poller-warmup-mem = 1 burst); 0 = off for a GPU. Empty = off (default).
    std::vector<int> poller_warmup_mem_bursts = {};    // e.g. --poller-warmup-mem 4,8 : GPU0=4x2MiB, GPU1=8x2MiB per batch

    // Decode-solicited FMA probe (--poller-activity-fma N[,N,...]). Per-WDDM-GPU FMA chain
    // length for the burst fired when that GPU actually receives compute in the
    // current TG batch (rides along with real kernels; default ~8192). Same mapping
    // as poller_warmup_mem_bursts: single value broadcasts to every WDDM GPU (bare --poller-activity-fma =
    // all GPUs at the default), 0 = off for a GPU. Empty = off (default).
    std::vector<int> poller_activity_fma_strength = {}; // e.g. --poller-activity-fma 8192,16384 : GPU0=8192 FMA, GPU1=16384 FMA

    // Tensor-core warmup (--poller-warmup-mma N[,N,...]). Per-WDDM-GPU HMMA chain length for
    // the burst fired at every TG batch like --poller-warmup-fma, but using tensor-core MMA
    // (2048 FLOPs per m16n8k16 fp16 instruction vs 2 per scalar FMA), so the same
    // wall-clock pulse delivers ~1000x the compute work - a denser boost for the
    // clock governor. Same mapping as poller_warmup_fma_strength: single value broadcasts to every
    // WDDM GPU (bare --poller-warmup-mma = all GPUs at the default), 0 = off for a GPU.
    // Empty = off (default).
    std::vector<int> poller_warmup_mma_strength = {};    // e.g. --poller-warmup-mma 65536,32768 : GPU0=65536 HMMA, GPU1=32768 HMMA

    // Token interval between warmup bursts (--poller-warmup-interval N[,N,...], aliases
    // -p-warm-i / -warmstream). Per-WDDM-GPU: applies to all three warmup functions (mma, fma,
    // mem), each GPU fires its burst on every N-th TG batch instead of every batch. Single value
    // broadcasts to every WDDM GPU (bare --poller-warmup-interval = 1 = every batch, the default
    // historical behavior); more values map positionally; missing values use the default.
    std::vector<int> poller_warmup_interval = {};    // e.g. --poller-warmup-interval 4,2 : GPU0 every 4th batch, GPU1 every 2nd

    // First TG token at which the warmup burst fires (--poller-warmup-start N[,N,...], aliases
    // -p-warm-s / -streamsource). Per-WDDM-GPU: applies to all three warmup functions (mma, fma,
    // mem), the burst first fires on the N-th TG batch (token) of a phase instead of the historical
    // default second token (the skip-first-batch behavior). Single value broadcasts to every WDDM
    // GPU (bare --poller-warmup-start = 2 = fire on the second TG token); more values map
    // positionally; missing values use the default. 0 = never fire on that GPU.
    std::vector<int> poller_warmup_start = {};    // e.g. --poller-warmup-start 4,2 : GPU0 first fires on the 4th TG token, GPU1 on the 2nd

    // Occupancy percentage of the poller FMA kernels (--poller-fma-occupancy N[,N,...], aliases
    // -p-fma-o / -fishpit). Per-WDDM-GPU float, direct 0..100: 0 = disabled (no burst),
    // 100 = full grid (16 blocks/SM), and the burst grid is scaled to occ% of that residency
    // so fewer SMs are engaged during the pulse, leaving more room for the real TG compute.
    // Single value broadcasts to every WDDM GPU (bare --poller-fma-occupancy = 50, the
    // default); more values map positionally; missing values use the default. Applies to
    // warmup, activity and ping; the default 50 also applies whenever any FMA poller is
    // used without the flag.
    std::vector<float> poller_fma_occupancy = {};    // e.g. --poller-fma-occupancy 25,50 : GPU0 at 25%, GPU1 at 50%

    // Occupancy percentage of the poller MMA kernels (--poller-mma-occupancy N[,N,...], aliases
    // -p-mma-o / -abyss). Per-WDDM-GPU float, direct 0..100: 0 = disabled (no burst),
    // 100 = full grid (16 blocks/SM), and the burst grid is scaled to occ% of that residency
    // so fewer SMs (and thus fewer tensor-core warps) are engaged during the pulse, leaving
    // more room for the real TG compute. Single value broadcasts to every WDDM GPU (bare
    // --poller-mma-occupancy = 50, the default); more values map positionally; missing values
    // use the default. Applies to warmup, activity and ping; the default 50 also applies
    // whenever any MMA poller is used without the flag.
    std::vector<float> poller_mma_occupancy = {};    // e.g. --poller-mma-occupancy 25,50 : GPU0 at 25%, GPU1 at 50%

    // L2 occupancy percentage of the poller mem companion (--poller-mem-occupancy N[,N,...],
    // aliases -p-mem-o / -snakepit). Per-WDDM-GPU float, direct 0..100: 0 = disabled (no
    // burst), 100 = full 2 MiB buffer per pass, and the number of buffer slots streamed per
    // pass is scaled to occ% of the full buffer, so the burst's L2 footprint (then multiplied
    // by the burst count) leaves more L2 for the real TG compute. Single value broadcasts to
    // every WDDM GPU (bare --poller-mem-occupancy = 25, the default); more values map
    // positionally; missing values use the default. Applies to warmup, activity and ping;
    // the default 25 also applies whenever any mem poller is used without the flag.
    std::vector<float> poller_mem_occupancy = {};    // e.g. --poller-mem-occupancy 12,25 : GPU0 at 12%, GPU1 at 25%

    // Decode-solicited HMMA probe (--poller-activity-mma N[,N,...]). Per-WDDM-GPU HMMA chain
    // length for the burst fired when that GPU actually receives compute in the
    // current TG batch (rides along with real kernels, like --poller-activity-fma but for
    // tensor cores; ~1000x denser per ms). Same mapping as poller_activity_fma_strength: single
    // value broadcasts to every WDDM GPU (bare --poller-activity-mma = all GPUs at the
    // default), 0 = off for a GPU. Empty = off (default).
    std::vector<int> poller_activity_mma_strength = {};   // e.g. --poller-activity-mma 4096,8192 : GPU0=4096 HMMA, GPU1=8192 HMMA

    // Decode-solicited mem burst (--poller-activity-mem N[,N,...]). Per-WDDM-GPU burst count (number
    // of 2 MiB passes) fired when that GPU actually receives compute in the current TG batch
    // (mem-clock companion to --poller-activity-fma). Same mapping as poller_activity_fma_strength:
    // single value broadcasts to every WDDM GPU (bare --poller-activity-mem = 1 burst), 0 = off for
    // a GPU. Empty = off (default).
    std::vector<int> poller_activity_mem_bursts = {};  // e.g. --poller-activity-mem 4,8

    // Per-device event record+sync tickle (--poller-sync N[,N,...]). Cheap WDDM keep-alive,
    // independent of shark/poller-warmup-fma/poller-nvapi. Per-GPU interval(s) in ms, 0 = off for a
    // GPU. Empty = off (default); bare --poller-sync applies 25 ms to all WDDM GPUs.
    std::vector<int> poller_sync_interval_ms = {};

    // Autonomous mem-clock stream (--poller-ping-mem N[,N,...]) on WDDM GPUs,
    // independent of shark/poller-warmup-fma/poller-nvapi (no NVAPI). Same per-GPU mapping as
    // shark_interval_ms; 0 = off for a GPU. Empty = off (default); bare
    // --poller-ping-mem applies 200 ms to all WDDM GPUs.
    std::vector<int> poller_ping_mem_interval_ms = {};

    // Number of 2 MiB passes per autonomous mem-clock ping (--poller-ping-mem-amplitude N[,N,...]),
    // the mem ping "strength". Same per-GPU mapping; 0 = off for a GPU. Empty = off (default);
    // bare --poller-ping-mem-amplitude applies 1 burst to all WDDM GPUs.
    std::vector<int> poller_ping_mem_amplitude = {};

    // Autonomous FMA ping (--poller-ping-fma N[,N,...]) on WDDM GPUs, the core-clock FMA
    // half of the ping load (fires only the FMA chain; the MMA half is --poller-ping-mma's
    // job, same thread). Same per-GPU mapping; 0 = off for a GPU. Empty = off
    // (default); bare --poller-ping-fma applies 100 ms to all WDDM GPUs.
    std::vector<int> poller_ping_fma_interval_ms = {};

    // Autonomous tensor-core (HMMA) ping (--poller-ping-mma N[,N,...]) on WDDM GPUs, the
    // core-clock MMA half of the ping load (fires only the MMA chain; the FMA half is
    // --poller-ping-fma's job, same thread). Same per-GPU mapping; 0 = off for a GPU.
    // Empty = off (default); bare --poller-ping-mma applies 100 ms to all WDDM GPUs.
    std::vector<int> poller_ping_mma_interval_ms = {};

    std::vector<std::string> in_files;     // all input files
    std::vector<std::string> antiprompt;   // strings upon which more user input is prompted (a.k.a. reverse prompts)
    std::vector<std::string> ban_phrases;  // strings that are banned in generation
    int32_t banned_n                 =  1; // number of tokens that are banned in the phrase
    size_t n_buffer                  =  0; // number of token buffers for string ban
    bool can_ban_phrases             = true;  // whether to ban strings

    std::vector<std::vector<std::tuple<
        uint32_t        // lower codepoint
        ,uint32_t       // upper codepoint
        ,std::string    // unicode script name
        ,float          // bias
    >>> allow_rules;
    std::vector<std::string> allow_pieces;  // each token to allowlist
    std::vector<std::string> allow_kws;     // keywords
    size_t allow_kw_delay;  // minimum n_decoded before first keyword is active
    bool   allow_subset    = false;  // restrict output logits computation to the allowlisted subset (Option A)

    std::vector<std::tuple<
        uint32_t        // lower codepoint
        ,uint32_t       // upper codepoint
        ,std::string    // unicode script name
        ,float          // bias
    >> disallow_rules;  // always-active disallowlist; disallow wins over allow
    std::vector<std::string> disallow_pieces;  // each token in the tokenized piece (or the token id, if integer) is disallowed
    bool   disallow_emdash   = false;  // automatically disallow every token containing U+2014/U+2013, the space+hyphen sequence or a 2+ hyphen run

    std::vector<llama_model_kv_override> kv_overrides;
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;
    std::vector<std::pair<int,int>> offload_policy;
    std::vector<int> fit_margin_array;

    bool lora_init_without_apply = false; // only load lora to memory, but do not apply it to ctx (user can manually apply lora later using llama_lora_adapter_apply)
    std::vector<llama_lora_adapter_info> lora_adapters; // lora adapter path with user defined scale
    std::vector<std::pair<std::string, std::string>> lora_aliases; // server: model name -> "id[:scale],..." (empty = no adapter)

    std::vector<llama_control_vector_load_info> control_vectors; // control vector with user defined scale

    int32_t verbosity                  = 0;
    int32_t control_vector_layer_start = -1; // layer range for control vector
    int32_t control_vector_layer_end   = -1; // layer range for control vector

    int32_t ppl_stride      = 0;     // stride for perplexity calculations. If left at 0, the pre-existing approach will be used.
    int32_t ppl_output_type = 0;     // = 0 -> ppl output is as usual, = 1 -> ppl output is num_tokens, ppl, one per line
                                     //                                       (which is more convenient to use for plotting)
                                     //
    bool   hellaswag        = false; // compute HellaSwag score over random tasks from datafile supplied in prompt
    size_t hellaswag_tasks  = 400;   // number of tasks to use when computing the HellaSwag score

    bool   winogrande       = false; // compute Winogrande score over random tasks from datafile supplied in prompt
    size_t winogrande_tasks = 0;     // number of tasks to use when computing the Winogrande score. If 0, all tasks will be computed

    bool   multiple_choice  = false;  // compute TruthfulQA score over random tasks from datafile supplied in prompt
    size_t multiple_choice_tasks = 0; // number of tasks to use when computing the TruthfulQA score. If 0, all tasks will be computed

    bool   kl_divergence    = false; // compute KL divergence

    // Additional perplexity runs executed on the same loaded model after the main one.
    // Each entry is a comma-separated "key=value" list overriding a parameter for one
    // extra run, e.g. "ctx=4096,experts=8". Supported keys: ctx (context size),
    // experts (expert_used_count), file (data file, text unless mode=mc),
    // mode (test type: ppl, hellaswag, winogrande, mc, kl),
    // k_cache/ctk + v_cache/ctv (KV cache data types), k_hadamard/khad + v_hadamard/vhad.
    // All are optional per entry.
    std::vector<std::string> ppl_run_params;

    bool usage             = false; // print usage
    bool use_color         = false; // use color to distinguish generations and inputs
    bool special           = false; // enable special token output
    bool interactive       = false; // interactive mode
    bool interactive_first = false; // wait for user input immediately
    bool conversation      = false; // conversation mode (does not print special tokens and suffix/prefix)
    bool prompt_cache_all  = false; // save user input and generations to prompt cache
    bool prompt_cache_ro   = false; // open the prompt cache read-only and do not update it
    bool ctx_shift         = true;
    bool escape            = true;  // escape "\n", "\r", "\t", "\'", "\"", and "\\"
    bool multiline_input   = false; // reverse the usage of `\`
    bool simple_io         = false; // improves compatibility with subprocesses and limited consoles
    bool cont_batching     = true;  // insert new sequences for decoding on-the-fly
    llama_nvfp4_precision nvfp4_precision = LLAMA_NVFP4_PRECISION_AUTO;
    llama_fp8_precision fp8_precision = LLAMA_FP8_PRECISION_AUTO;
    bool flash_attn        = true;  // flash attention
    int  mla_attn          = 3;     // MLA 0: standard, 1: MLA with K and V^T cache, 2: MLA with just K cache, 3: the best of both worlds
    int  attn_max_batch    = 256;   // Max batch size to use when computing attention (only applicable if flash_attn = false)
    bool fused_moe_up_gate = true;  // fused up*unary(gate) op for MoE models
    bool fused_up_gate     = true;  // fused up*unary(gate) op
    bool fused_mmad        = true;  // fused mul+multi_add op
    bool grouped_expert_routing = false; // if to use grouped expert routing (BailingMoeV2 arch)
    bool rope_cache        = false; // if to use RoPE cache (for supported models)
    bool graph_reuse       = true;  // if to reuse compute graphs
    bool dsa               = false; // enable GLM DSA sparse attention (off by default; opt-in via --dsa)
    bool fused_idx_topk    = true;  // enable the fused indexer topk op (on by default; -no-fidx or --no-fused-indexer-topk turns it off)
    bool swa_compress      = false;
    bool swa_split         = false; // with --swa-compress and split-mode tensor parallel, keep the compacted SWA cache sharded per device
    bool feod              = false; // If true, force offload of experts left in RAM to the default layer device
    int  dsv41_replay_keep = 256;   // DeepSeek-V4.1 prefill: run the decoder layers on the last N prompt tokens only (0 = off; requires --swa-compress)
    bool dsv4_legacy_state = false; // if true, write DeepSeek-V4 state in the legacy full-slice layout (no MAGIC), byte-identical to main
    int  dsa_top_k         = -1;    // DSA top-k override (<0 => use the model's configured indexer_top_k)
    int  min_experts       = -1;
    float thresh_experts   = 0;
    llama_flash_attn_type mtmd_flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED; // mtmd flash attention, off by default, needs to be explicitly enabled via -mtmd-fa

    bool input_prefix_bos  = false; // prefix BOS to user inputs, preceding input_prefix
    bool ignore_eos        = false; // ignore generated EOS tokens
    bool logits_all        = false; // return logits for all tokens in the batch
    bool use_mmap          = true;  // use mmap for faster loads
    bool use_mlock         = false; // use mlock to keep model in memory
    bool verbose_prompt    = false; // print prompt tokens before generation
    bool display_prompt    = true;  // print prompt before generation
    bool infill            = false; // use infill mode
    bool dump_kv_cache     = false; // dump the KV cache contents for debugging purposes
    bool no_kv_offload     = false; // disable KV offloading
    bool warmup            = true;  // warmup run
    bool batch_warmup      = false; // batch warmup run
    bool check_tensors     = false; // validate tensor data
    bool repack_tensors    = false; // repack tensors if interleaved variant is available
    bool use_thp           = false; // use transparent huge pages (linux only)
    bool validate_quants   = false; // if true, check for NaNs while loading the model
    bool only_active_exps  = true;  // if true, offload only active experts (relevant only for hybrid CPU/GPU)
    bool merge_qkv         = false; // if true, merge separate Q, K, V tensors into a single, contiguous tensor
    bool merge_up_gate_exps= false; // if true, merge ffn_up_exps and ffn_gate_exps into a single, contiguous tensor
    bool defer_experts     = false; // if true, defer expert mmap residency to speed up model loading (Linux only)
    bool defer_ple         = false; // if true, keep the per-layer token embedding on the file (Linux and Windows only)
    std::string ngram_file = "";    // separate GGUF with the n-gram tables (per-layer token embedding, Engram)
    bool prefetch_experts  = false; // if true, stream mmap'd MoE expert weights into the page cache (Linux only)
    int  prefetch_experts_threads = 0; // number of expert prefetch workers (<=0 = auto)
    bool k_cache_hadamard  = false; // if true, use Hadamard transform for the K-cache (only makes sense with quantized cache)
    bool v_cache_hadamard  = false; // if true, use Hadamard transform for the V-cache (only makes sense with quantized cache, which requires FA)
    bool dsv4_cache_cpu    = false; // if true, keep DeepSeek-V4 compressed-attention K caches (CSA/HCA) in host memory
    bool dsv4_lid_cache_cpu= false; // if true, also keep the DeepSeek-V4 indexer (LID) K cache in host memory
    bool split_mode_tensor_parallel_scheduling = false; // if true, force split mode tensor parallel (graph) scheduling
    //bool split_mode_f16    = true;  // if true, intermediate results will be cast to f16 before copying to other GPUs to perform reduce ops
    int  split_output_tensor = 0; // 0=off, 1=split on all GPUs, N>1=split on top N GPUs by VRAM
    int  split_output_tensor_subset = 0; // 0=off, -1=follow -sot, 1=all output GPUs, N>1=top N output GPUs
    bool output_subset_host   = false; // if true and the output logits subset is set, keep the full output tensor in host memory (CUDA_Host with CUDA, CPU otherwise) and free its GPU buffer
    bool scheduler_async   = false; // if true, in split mode graph the scheduler will use multiple threads to evaluate the graph
    int  sched_max_copies  = -1;    // GGML_SCHED_MAX_COPIES override (-1 = default from cmake)
    int  fused_delta_net   = 0;     // use fused delta-net if number of tokens in the batch is less than this value
    bool has_mtp           = false; // enable MTP if supported by the model

    bool threadpool        = false; // if true, use a persistent threadpool for CPU graph compute (instead of OpenMP fork-join)
    int  tpool_threshold   = 0;     // --tpool [N]: pool batches with n_tokens >= N (default 32, 0 = off)

    float   token_generation_speed_limit = 0.0f; // tokens per second, 0 = disabled (approx, updated every 0.25s)

    std::string cache_type_k = "f16"; // KV cache data type for the K
    std::string cache_type_v = "f16"; // KV cache data type for the V
    std::string indexer_cache_type_k = "f16"; // indexer K-cache data type

    std::string reduce_type = "f16";
    std::string graph_attn_precision = "f16";

    std::string type_k_first = "f16";
    std::string type_k_last  = "f16";
    std::string type_v_first = "f16";
    std::string type_v_last  = "f16";
    int32_t     n_k_first    = -1;
    int32_t     n_k_last     = -1;
    int32_t     n_v_first    = -1;
    int32_t     n_v_last     = -1;

    std::string extra_output_type = "";

    // multimodal models (see examples/mtmd)
    common_params_model mmproj;
    bool mmproj_use_gpu = true;     // use GPU for multimodal model
    bool no_mmproj = false;         // explicitly disable multimodal model
    std::vector<std::string> image; // path to image file(s)
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    std::string mtmd_kq_type = "f32";
    int32_t n_threads_mtmd = -1; // number of threads to use for multimodal processing (-1 = use n_threads_batch, then n_threads)

    // embedding
    bool embedding         = false; // get only sentence embedding
    int32_t embd_normalize = 2;     // normalization for embeddings (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)
    std::string embd_out   = "";    // empty = default, "array" = [[],[]...], "json" = OpenAI style, "json+" = same "json" + cosine similarity matrix
    std::string embd_sep   = "\n";  // separator of embeddings

    // server params
    int32_t port           = 8080;         // server listens on this network port
    int32_t timeout_read   = 600;          // http read timeout in seconds
    int32_t timeout_write  = timeout_read; // http write timeout in seconds
    int32_t n_threads_http = -1;           // number of threads to process HTTP requests
    bool    send_done      = false;        // send done message as required for OAI compatibility

    std::string hostname      = "127.0.0.1";
    std::string public_path   = "";

    // tool call and template
    std::string chat_template = "";
    bool use_jinja = false;                                                                                 // NOLINT
    bool use_peg = false;
    std::string system_prompt = "";
    bool enable_chat_template = true;
    bool force_pure_content_parser = false;
    bool parallel_tool_calls = false;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    int enable_reasoning = -1; // -1 = auto, 0 = disable, 1 = enable
    std::string reasoning_effort; // model/template reasoning-effort level (empty = model default)
    int reasoning_budget = -1;
    std::string reasoning_budget_message; // message injected before end tag when budget exhausted
    std::map<std::string, std::string> default_template_kwargs;

    thinking_tokens think_tokens;

    bool prefill_assistant    = true;
    bool dry_run              = false;

    std::vector<std::string> api_keys;

    std::string ssl_file_key  = "";
    std::string ssl_file_cert = "";



    // "advanced" endpoints are disabled by default for better security
    common_webui webui = COMMON_WEBUI_AUTO;
    bool webui_mcp_proxy  = false;
    bool endpoint_slots   = true;
    bool endpoint_props   = false; // only control POST requests, not GET
    bool endpoint_metrics = false;
    bool endpoint_memory  = false;

    bool log_json = false;

    std::string slot_save_path;
    std::string sql_save_file;
    std::string sqlite_zstd_ext_file;

    float slot_prompt_similarity = 0.1f;

    bool do_checkpoint = false;               // do checkpoint for recurrent models only
    int32_t ctx_checkpoints_n = 32;           // max number of context checkpoints per slot
    std::string ctx_checkpoint_spill_dir = ""; // disk dir for checkpoint spill (empty = disabled, behavior unchanged)
    int32_t ctx_checkpoint_ram_live = 2;      // max checkpoints with resident data when spill is on
    int32_t ctx_checkpoints_interval = n_batch * 4;   // minimum number of tokens between each context checkpoints
    int32_t ctx_checkpoints_minimal_interval = n_batch / 4; // minimum pos_max gap between consecutive checkpoints (0 = disabled)
    bool ctx_checkpoints_interval_progressive = false; // use progressive interval scaling based on checkpoint count
    int32_t ctx_checkpoints_tolerance = 5;    // the number of tokens before the full prompt to create the checkpoint
    common_checkpoint_eviction ctx_checkpoint_eviction = COMMON_CHECKPOINT_EVICTION_LCP;
    bool ctx_checkpoints_interval_gating = false;
    std::string ctx_checkpoint_type = "f32"; // storage type for the recurrent checkpoint state: f32, bf16, f16, q8_0
    int32_t cache_ram_mib = 8192;   // -1 = no limit, 0 - disable, 1 = 1 MiB, etc.
    int32_t cache_ram_n_min = 0;     // min number of tokens required to save in the ram
    float cache_ram_similarity = 0.5f; // similarity of tokens to cached tokens
    bool expert_usage_stats = false; // log a MoE expert usage ranking after PP_OK and TG_STOP (server only)

    // batched-bench params
    bool is_pp_shared = false;

    std::vector<int32_t> n_pp;
    std::vector<int32_t> n_tg;
    std::vector<int32_t> n_pl;

    // retrieval params
    std::vector<std::string> context_files; // context files to embed

    int32_t chunk_size = 64; // chunk size for context embedding

    std::string chunk_separator = "\n"; // chunk separator for context embedding

    // passkey params
    int32_t n_junk = 250; // number of times to repeat the junk text
    int32_t i_pos  = -1;  // position of the passkey in the junk text

    // imatrix params
    std::string out_file = "imatrix.dat"; // save the resulting imatrix to this file
    std::string out_file_draft = "";      // optional paired draft imatrix output file
    std::string output_tensor_name = "output.weight"; // name of the output tensor

    int32_t n_out_freq  = 10; // output the imatrix every n_out_freq iterations
    int32_t n_save_freq =  0; // save the imatrix every n_save_freq iterations
    int32_t i_chunk     =  0; // start processing from this chunk

    bool process_output = false; // collect data for the output tensor
    bool compute_ppl    = true;  // whether to compute perplexity

    // cvector-generator params
    int n_pca_batch = 100;
    int n_pca_iterations = 1000;
    dimre_method cvector_dimre_method = DIMRE_METHOD_PCA;
    std::string cvector_outfile       = "control_vector.gguf";
    std::string cvector_positive_file = "examples/cvector-generator/positive.txt";
    std::string cvector_negative_file = "examples/cvector-generator/negative.txt";

    bool spm_infill = false; // suffix/prefix/middle pattern for infill

    std::string lora_outfile = "ggml-lora-merged-f16.gguf";

    bool sweep_bench_output_jsonl = false;
    bool minilog = false;
    bool dumplog = false;
    bool ignore_unknown = false;

    std::string error_message;
};

// token generation speed limiter - approximate, fluid streaming via 0.25s quantum
struct common_token_rate_limiter {
    double  tps        = 0.0; // tokens per second, 0 = disabled
    int64_t t_start_us = 0;
    int64_t n_tokens   = 0;

    void init(double tps_) {
        tps = tps_;
        t_start_us = 0;
        n_tokens = 0;
    }
    void reset() {
        t_start_us = 0;
        n_tokens = 0;
    }
    // sleep if generation is ahead of the target rate; splits sleeps into 250ms chunks for fluid streaming
    void consume(int n);
};

std::pair<int, char**> parse_command_line(const std::string& commandLine);
void free_command_line(int argc, char** argv);

void gpt_params_handle_hf_token(gpt_params & params);
void gpt_params_parse_from_env(gpt_params & params);
// Apply CLI-requested OMP/KMP/GOMP env vars BEFORE the first OpenMP parallel
// region. Safe to call repeatedly; empty fields leave the env untouched.
// Typed fields are applied first, then omp_env[] in order (generic wins).
void common_apply_omp_env(const gpt_params & params);
// Snapshot of the OMP-relevant env for logging/bench tables (VAR=value or VAR=<unset>).
std::string common_omp_env_snapshot(void);
// Identify the OpenMP runtime actually loaded by this process (variant + file
// version + module path), e.g. "LLVM OpenMP 23.1.3 [C:\LLVM\bin\libomp.dll]".
// Returns a fallback string when no runtime module is found (OpenMP off).
std::string common_openmp_runtime_info(void);
// Apply CLI-requested GGML CPU-backend env vars BEFORE backend init / model
// load (several are consumed once into statics). Empty/unset fields leave
// the env untouched.
void common_apply_ggml_cpu_env(const gpt_params & params);
// Snapshot of the GGML CPU-relevant env for logging/bench tables.
std::string common_ggml_cpu_env_snapshot(void);
// Apply CLI-requested GGML CUDA-backend env vars BEFORE backend init / model
// load (device order must precede the first CUDA call; several vars are
// consumed once into statics). Empty/unset fields leave the env untouched.
void common_apply_ggml_cuda_env(const gpt_params & params);
// Snapshot of the GGML CUDA-relevant env for logging/bench tables.
std::string common_ggml_cuda_env_snapshot(void);
void gpt_params_handle_model_default(gpt_params & params);

bool gpt_params_parse_ex   (int argc, char ** argv, gpt_params & params);
bool gpt_params_parse      (int argc, char ** argv, gpt_params & params, bool draft_affinity = false);
bool gpt_params_find_arg   (int argc, char ** argv, const std::string & arg, gpt_params & params, int & i, bool & invalid_param);
void gpt_params_terminate_lists(gpt_params & params);
void gpt_params_print_usage(int argc, char ** argv, const gpt_params & params);

std::string gpt_params_get_system_info(const gpt_params & params);
void common_params_minilog(const gpt_params & params);


struct common_remote_params {
    std::vector<std::string> headers;
    long timeout = 0; // CURLOPT_TIMEOUT, in seconds ; 0 means no timeout
    long max_size = 0; // max size of the response ; unlimited if 0 ; max is 2GB
};
// get remote file content, returns <http_code, raw_response_body>
std::pair<long, std::vector<char>> common_remote_get_content(const std::string& url, const common_remote_params& params);

//
// String utils
//
std::string string_join(const std::vector<std::string>& values, const std::string& separator);
std::string string_strip(const std::string & str);
std::string string_get_sortable_timestamp();
std::string string_lower(const std::string & str);
std::string string_repeat(const std::string & str, size_t n);

static bool string_starts_with(const std::string& str,
    const std::string& prefix) {  // While we wait for C++20's std::string::starts_with...
    return str.rfind(prefix, 0) == 0;
}

std::vector<std::string> string_split(const std::string& str, const std::string& delimiter);
std::vector<std::string> string_split(const std::string& str, char delim);

void string_replace_all(std::string & s, const std::string & search, const std::string & replace);
// While we wait for C++20's std::string::ends_with...
bool string_ends_with(const std::string_view& str, const std::string_view& suffix);
size_t string_find_partial_stop(const std::string_view& str, const std::string_view& stop);

std::string regex_escape(const std::string& s);

template<class T>
static std::vector<T> string_split(const std::string & str, char delim) {
    std::vector<T> values;
    std::istringstream str_stream(str);
    std::string token;
    while (std::getline(str_stream, token, delim)) {
        T value;
        std::istringstream token_stream(token);
        token_stream >> value;
        values.push_back(value);
    }
    return values;
}

template<>
std::vector<std::string> string_split<std::string>(const std::string& input, char separator) {
    std::vector<std::string> parts;
    size_t begin_pos = 0;
    size_t separator_pos = input.find(separator);
    while (separator_pos != std::string::npos) {
        std::string part = input.substr(begin_pos, separator_pos - begin_pos);
        parts.emplace_back(part);
        begin_pos = separator_pos + 1;
        separator_pos = input.find(separator, begin_pos);
    }
    parts.emplace_back(input.substr(begin_pos, separator_pos - begin_pos));
    return parts;
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides);
void string_process_escapes(std::string & input);
std::string string_unescape(const std::string& str);

std::vector<std::string> string_extract(const std::string& str, const char c, std::vector<size_t>& posi);

bool string_is_found(const std::string& window, const std::string& str, size_t& pos);

void string_assign_append(std::string& dst, const std::string_view& sv, const std::string& str, const int32_t pos);

//
// Filesystem utils
//

bool fs_validate_filename(const std::string & filename);
bool fs_create_directory_with_parents(const std::string & path);

std::string fs_get_cache_directory();
std::string fs_get_cache_file(const std::string & filename);


//
// Model utils
//

struct llama_init_result {
    struct llama_model   * model   = nullptr;
    struct llama_context * context = nullptr;
    std::vector<llama_lora_adapter_container> lora_adapters;
};

struct llama_init_result    llama_init_from_gpt_params(gpt_params & params);
void fp8_auto_warning(const llama_model * model, llama_fp8_precision precision);

// Create a llama context from an already loaded model, applying the same post-load
// setup as llama_init_from_gpt_params (offload policies and control vectors; LoRA
// adapters are applied by the caller via llama_lora_adapters_apply). Returns NULL
// on failure. Intended for re-creating a context for the same model, e.g. with a
// different context size.
struct llama_context * common_create_context(struct llama_model * model, const gpt_params & params);

struct llama_model_params   common_model_params_to_llama  (const gpt_params & params);
struct llama_context_params common_context_params_to_llama(const gpt_params & params);
bool common_oom_recovery_enabled(const gpt_params & params);
void common_check_v_cache_types(const llama_context_params & cparams);

struct llama_model * llama_load_model_from_url(const char * model_url, const char * path_model, const char * hf_token, const struct llama_model_params & params);
struct llama_model * llama_load_model_from_hf(const char * repo, const char * file, const char * path_model, const char * hf_token, const struct llama_model_params & params);

// clear LoRA adapters from context, then apply new list of adapters
void llama_lora_adapters_apply(struct llama_context * ctx, std::vector<llama_lora_adapter_container> & lora_adapters);

// Batch utils

void common_batch_clear(struct llama_batch & batch);

void common_batch_add(
                 struct llama_batch & batch,
                        llama_token   id,
                          llama_pos   pos,
    const std::vector<llama_seq_id> & seq_ids,
                               bool   logits);

//
// Vocab utils
//

// tokenizes a string into a vector of tokens
// should work similar to Python's `tokenizer.encode`
std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special = false);

std::vector<llama_token> common_tokenize(
    const struct llama_model * model,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special = false);

std::vector<llama_token> common_tokenize(
    const struct llama_vocab* vocab,
    const std::string& text,
    bool   add_special,
    bool   parse_special = false);

// allowlist helpers (see llama_model_set_output_subset): compute the per-rule-set bias vector
// (rule bias for an allowed token, -INFINITY for a banned one) and the union of vocab ids that are
// allowed by at least one rule set or by the allowlist pieces. the union is the safe superset used
// to restrict the output logits computation (Option A). disallow rules (if any) subtract their
// banned ids from that union, so disallow wins; with no allow rules the union starts from the full
// vocabulary, making the subset the complement of the disallowed rows.
std::vector<float> common_allowlist_set_bias(
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> & rules);

std::vector<bool> common_disallowlist_banned_ids(
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> & rules);

// ban every token containing U+2014 (em-dash) or U+2013 (en-dash), the space+hyphen
// sequence U+0020 U+002D, or a run of 2+ hyphens. unlike unicode rules, this reaches
// dash tokens: U+2014/U+2013 are 'common' script and common codepoints never trigger
// rule bans
std::vector<bool> common_disallow_emdash_banned_ids(
        const std::vector<std::string> & vocab_pieces);

// resolve a --disallowlist-pieces argument to token ids. ';' separates independent entries;
// each entry is either a comma-separated token-id list (plain integers in vocabulary range)
// or a single text piece, tokenized like --allowlist-pieces
std::vector<llama_token> common_disallow_piece_ids(
        const struct llama_model * model,
        const std::string & piece);

// log every token banned by --disallowlist-pieces (argument, id and piece text), so the
// command line can be checked and corrected at model load
void common_log_disallow_pieces(
        const struct llama_model * model,
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::string> & disallow_pieces);

std::vector<int32_t> common_allowlist_union_ids(
        const struct llama_model * model,
        const std::vector<std::string> & vocab_pieces,
        const std::vector<std::vector<std::tuple<uint32_t, uint32_t, std::string, float>>> & rules,
        const std::vector<std::string> & allow_pieces,
        const std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> & disallow_rules,
        const std::vector<std::string> & disallow_pieces,
        bool disallow_emdash = false);

std::vector<llama_token> llama_tokenize(
    const struct llama_vocab * vocab,
    const std::string & text,
    bool   add_special,
    bool   parse_special = false);

// tokenizes a token into a piece, optionally renders special/control tokens
// should work similar to Python's `tokenizer.id_to_piece`
std::string common_token_to_piece(
        const struct llama_context * ctx,
                       llama_token   token,
                       bool          special = true);

std::string llama_token_to_piece(
    const struct llama_model* model,
    llama_token   token,
    bool          special = true);

// detokenizes a vector of tokens into a string
// should work similar to Python's `tokenizer.decode`
// optionally renders special/control tokens
std::string common_detokenize(
        const llama_context * ctx,
        const std::vector<llama_token> & tokens,
                                  bool   special = true);

std::string common_detokenize(
    const struct llama_vocab * vocab,
    const std::vector<llama_token> & tokens,
                                    bool special = true);

std::string common_token_to_piece(
        const struct llama_vocab * vocab,
        llama_token token,
        bool special = true);

// Uses the value from the model metadata if possible, otherwise
// defaults to true when model type is SPM, otherwise false.
bool llama_should_add_bos_token(const llama_model * model);




//
// KV cache utils
//

// Dump the KV cache view with the number of sequences per cell.
void llama_kv_cache_dump_view(const llama_kv_cache_view & view, int row_size = 80);

// Dump the KV cache view showing individual sequences in each cell (long output).
void llama_kv_cache_dump_view_seqs(const llama_kv_cache_view & view, int row_size = 40);

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm = 2);

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n);

//
// Control vector utils
//

struct llama_control_vector_data {
    int n_embd;

    // stores data for layers [1, n_layer] where n_layer = data.size() / n_embd
    std::vector<float> data;
};

struct llama_control_vector_load_info {
    float strength;

    std::string fname;
};

// Load control vectors, scale each by strength, and add them together.
// On error, returns {-1, empty}
llama_control_vector_data llama_control_vector_load(const std::vector<llama_control_vector_load_info> & load_infos);

//
// Split utils
//

static const char * const LLM_KV_SPLIT_NO            = "split.no";
static const char * const LLM_KV_SPLIT_COUNT         = "split.count";
static const char * const LLM_KV_SPLIT_TENSORS_COUNT = "split.tensors.count";

//
// Memory utils
//

double common_rss_hwm_mib();

struct common_vram_tracker {
    std::vector<size_t> baseline;

    void start();
    double sample() const;
};

//
// YAML utils
//

void yaml_dump_vector_float    (FILE * stream, const char * prop_name, const std::vector<float> & data);
void yaml_dump_vector_int      (FILE * stream, const char * prop_name, const std::vector<int> & data);
void yaml_dump_string_multiline(FILE * stream, const char * prop_name, const char * data);

void yaml_dump_non_result_info(
    FILE * stream, const gpt_params & params, const llama_context * lctx,
    const std::string & timestamp, const std::vector<int> & prompt_tokens, const char * model_desc);

std::string string_format(const char* fmt, ...);

//
// Argparse utils
//

std::tuple<uint32_t, uint32_t, std::string, float> argparse_allowlist_unicode_rule(std::string argstr);
std::vector<std::tuple<uint32_t, uint32_t, std::string, float>> argparse_allowlist_unicode_rules(std::string argstr);

void argparse_expiring_logit_bias(const std::string& content, common_params_sampling& sparams);
