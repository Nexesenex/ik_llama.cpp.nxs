#pragma once

#include "ggml-backend.h"
#include "llama.h"
#include "ggml-cuda-moe-ffn.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct llama_model;
struct llama_context;
struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;
struct ggml_backend;
struct ggml_backend_buffer_type;

namespace llama_moe_cache_graph_detail {

struct lookup_result {
    ggml_tensor * cache_ids = nullptr;
    ggml_tensor * cached_up_gate = nullptr;
    ggml_tensor * cached_up = nullptr;
    ggml_tensor * cached_gate = nullptr;
    ggml_tensor * cached_down = nullptr;
    ggml_tensor * share_gpu_ids = nullptr;
    ggml_tensor * share_cpu_ids = nullptr;
    ggml_tensor * share_gpu_bias_ids = nullptr;
    ggml_tensor * share_cpu_bias_ids = nullptr;
    bool share_ids_ready = false;
    // The cached GPU experts of this share-split layer may run concurrently with the CPU experts
    // (whenever the share ids are ready).
    bool overlap = false;
    // Direct ids: the GPU map lookup opens the cached-expert split itself (no separate lookup
    // splits) and the CPU map lookup runs on the CPU inside the CPU expert split. Only with overlap and
    // without expert biases; the bias ids are then placeholders and must not be used.
    bool direct = false;
};

lookup_result lookup(
        ggml_context * ctx, llama_context & lctx,
        const std::function<void(ggml_tensor *, const char *, int)> & cb, int il,
        int64_t n_tokens, int64_t n_expert_used, ggml_tensor * selected_experts,
        ggml_tensor * up_gate_exps, ggml_tensor * up_exps, ggml_tensor * gate_exps,
        ggml_tensor * down_exps, bool allow_direct = false);

struct placement {
    ggml_backend_sched_t sched;
    std::vector<ggml_tensor *> gpu_ops;
    std::vector<ggml_tensor *> cpu_ops;

    explicit placement(ggml_backend_sched_t sched);

    bool force_op(ggml_backend_t backend, ggml_tensor * op, std::vector<ggml_tensor *> & ops);
    bool supports_all(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend) const;
};

} // namespace llama_moe_cache_graph_detail

const ggml_cuda_moe_ffn_cache_callbacks * llama_moe_cache_get_cuda_callbacks();

struct llama_moe_cache_frozen_layer {
    int32_t layer = -1;
    int32_t cache_layer = -1;
    int32_t group = -1;
    int32_t device_group = -1;
    ggml_backend * owner_backend = nullptr;
    int32_t n_experts = 0;
    int32_t n_slots = 0;
    uint64_t generation = 0;
    const ggml_tensor * host_up = nullptr;
    const ggml_tensor * host_gate = nullptr;
    const ggml_tensor * host_down = nullptr;
    const ggml_tensor * host_up_gate_storage = nullptr;
    const ggml_tensor * bank_up = nullptr;
    const ggml_tensor * bank_gate = nullptr;
    const ggml_tensor * bank_down = nullptr;
    const ggml_tensor * bank_up_gate_storage = nullptr;
    ggml_tensor * cached_up = nullptr;
    ggml_tensor * cached_gate = nullptr;
    ggml_tensor * cached_down = nullptr;
    ggml_tensor * cached_up_gate_storage = nullptr;
    std::vector<int32_t> group_layers;
};

class llama_moe_cache {
public:
    struct cpu_share_maps {
        ggml_tensor * gpu = nullptr;
        ggml_tensor * cpu = nullptr;
        ggml_tensor * gpu_bias = nullptr;
        ggml_tensor * cpu_bias = nullptr;
    };

    static constexpr uint32_t max_batch_tokens = 32;

    class frozen_lease {
    public:
        frozen_lease() = default;
        frozen_lease(const frozen_lease &) = delete;
        frozen_lease & operator=(const frozen_lease &) = delete;
        frozen_lease(frozen_lease && other) noexcept;
        frozen_lease & operator=(frozen_lease && other) noexcept;
        ~frozen_lease();

        const llama_moe_cache_frozen_layer & snapshot() const { return descriptor; }
        bool release();
        explicit operator bool() const { return owner != nullptr; }

    private:
        friend class llama_moe_cache;
        llama_moe_cache * owner = nullptr;
        llama_moe_cache_frozen_layer descriptor;
    };

    llama_moe_cache(const llama_model & model,
            const std::vector<ggml_backend *> & backends,
            const std::vector<ggml_backend_buffer_type *> & bufts,
            size_t size,
            int32_t layers,
            enum llama_moe_cache_policy policy,
            float cpu_share);
    ~llama_moe_cache();

    ggml_backend * backend(int32_t il) const;
    bool requires_token_geometry_maps() const;
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    cpu_share_maps get_cpu_share_maps(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    void begin_compute(bool track_single_token_decode);
    void periodic_tg_token_complete();
    ggml_tensor * get_experts(const ggml_tensor * tensor) const;
    bool copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            ggml_backend_sched_copy_phase phase);
    size_t copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
            int32_t first_expert, size_t max_experts, int64_t n_tokens);
    int64_t copy_expert_range_min_tokens() const;
    std::map<ggml_backend_buffer_type *, size_t> memory_breakdown() const;
    bool freeze_group_for_layer(int32_t il, ggml_backend * expected_backend, frozen_lease & lease);
    bool frozen_layer_snapshot(const llama_moe_cache_frozen_layer & group_snapshot, int32_t il,
            llama_moe_cache_frozen_layer & snapshot) const;
    bool frozen_snapshot_valid(const llama_moe_cache_frozen_layer & descriptor) const;
    bool resolve_and_pin(int32_t device, int32_t group, int32_t layer, uint64_t owner_generation,
            const int32_t * ids, int32_t n_ids, ggml_cuda_moe_ffn_resolution * result);
    bool release_pins(const ggml_cuda_moe_ffn_pin_token * pins, int32_t n_pins);
    bool reserve_fill(int32_t device, int32_t group, int32_t layer, uint64_t owner_generation,
            int32_t expert, ggml_cuda_moe_ffn_fill_job * job,
            ggml_cuda_moe_ffn_fill_part * parts, size_t part_capacity);
    bool finish_fill(const ggml_cuda_moe_ffn_fill_job * job, bool copied);

private:
    bool release_frozen_group(const llama_moe_cache_frozen_layer & descriptor);
    friend class frozen_lease;
    struct impl;
    std::unique_ptr<impl> pimpl;
};
