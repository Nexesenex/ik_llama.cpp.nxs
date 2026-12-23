#pragma once

// Rock Memory Anchors (RMA): fixed-capacity host anchor bank per KV group.

#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#  define RMA_RESTRICT __restrict
#else
#  define RMA_RESTRICT __restrict__
#endif

struct llama_rma_state {
    int32_t groups = 0;
    int32_t heads = 0;
    int32_t dim = 0;
    int32_t capacity = 0;
    int32_t chunk = 0;

    int32_t records = 0;
    int32_t pending = 0;
    int32_t next_position = 0;

    std::vector<float> keys, values, scores;
    std::vector<float> pending_keys, pending_values, pending_scores;
    std::vector<int32_t> positions, pending_positions;

    // Reused scratch buffers; the anchor bank is updated in place.
    std::vector<float> logits_scratch;
    std::vector<int32_t> order_scratch, free_scratch;
    std::vector<uint8_t> keep_scratch;

    llama_rma_state() = default;

    llama_rma_state(int32_t g, int32_t h, int32_t d, int32_t c, int32_t t) :
        groups(g), heads(h), dim(d), capacity(c), chunk(t),
        keys(size_t(g) * c * d),
        values(size_t(g) * c * d),
        scores(size_t(g) * c),
        pending_keys(size_t(g) * t * d),
        pending_values(size_t(g) * t * d),
        pending_scores(size_t(g) * t),
        positions(size_t(g) * c),
        pending_positions(size_t(t)),
        logits_scratch(size_t(c)),
        order_scratch(size_t(c) + t),
        free_scratch(size_t(c)),
        keep_scratch(size_t(c)) {}

    void reset() {
        records = 0;
        pending = 0;
        next_position = 0;
    }

    void step(float * out, const float * query, const float * kv, const float * admission, int32_t position) {
        // Position 0 restarts the sequence.
        if (position == 0) {
            reset();
        }
        // step() runs on a ggml compute thread through a C callback, where
        // an escaping C++ exception is std::terminate with no diagnostics.
        // A position mismatch is an invariant violation (corrupted state or
        // a partial seq_cp, see llama_kv_cache_seq_cp), not recoverable:
        // earlier tokens have already advanced the bank and rollback
        // cannot undo RMA state. Abort deterministically instead.
        GGML_ASSERT(position == next_position);

        std::fill(out, out + size_t(heads) * dim, 0.0f);

        float * RMA_RESTRICT logits = logits_scratch.data();
        float * RMA_RESTRICT out_r  = out;
        const float * RMA_RESTRICT query_r = query;
        const float * RMA_RESTRICT keys_base = keys.data();
        const float * RMA_RESTRICT values_base = values.data();
        const float inv_sqrt_dim = 1.0f / std::sqrt(float(dim));
        const int32_t heads_per_group = heads / groups;

        // One KV group hot across its query heads; restrict avoids aliasing.
        for (int32_t g = 0; g < groups; ++g) {
            const float * RMA_RESTRICT keys_g   = keys_base   + size_t(g) * capacity * dim;
            const float * RMA_RESTRICT values_g = values_base + size_t(g) * capacity * dim;
            for (int32_t hl = 0; hl < heads_per_group; ++hl) {
                const int32_t h = g * heads_per_group + hl;
                const float * RMA_RESTRICT qh = query_r + size_t(h) * dim;
                float * RMA_RESTRICT oh = out_r + size_t(h) * dim;
                float maximum = 0.0f;
                for (int32_t i = 0; i < records; ++i) {
                    const float * RMA_RESTRICT key = keys_g + size_t(i) * dim;
                    float dot = 0.0f;
                    for (int32_t j = 0; j < dim; ++j) {
                        dot += qh[j] * key[j];
                    }
                    logits[i] = dot * inv_sqrt_dim;
                    maximum = std::max(maximum, logits[i]);
                }
                // Zero-weight sink: exp(0 - maximum).
                float denominator = std::exp(-maximum);
                for (int32_t i = 0; i < records; ++i) {
                    logits[i] = std::exp(logits[i] - maximum);
                    denominator += logits[i];
                }
                const float inv_denominator = 1.0f / denominator;
                for (int32_t i = 0; i < records; ++i) {
                    const float weight = logits[i] * inv_denominator;
                    const float * RMA_RESTRICT value = values_g + size_t(i) * dim;
                    for (int32_t j = 0; j < dim; ++j) {
                        oh[j] += weight * value[j];
                    }
                }
            }
        }

        for (int32_t g = 0; g < groups; ++g) {
            std::copy_n(kv + size_t(g) * dim, dim, pending_keys.data() + (size_t(g) * chunk + pending) * dim);
            std::copy_n(kv + size_t(groups + g) * dim, dim, pending_values.data() + (size_t(g) * chunk + pending) * dim);
            pending_scores[size_t(g) * chunk + pending] = admission[g];
        }
        pending_positions[pending] = position;
        ++pending;
        ++next_position;

        if (pending != chunk) {
            return;
        }

        const int32_t keep = std::min(capacity, records + chunk);

        if (records + chunk <= capacity) {
            // Append directly while the bank has room.
            for (int32_t g = 0; g < groups; ++g) {
                const size_t bank_base = (size_t(g) * capacity + records) * dim;
                const size_t pend_base = size_t(g) * chunk * dim;
                std::copy_n(pending_keys.data()   + pend_base, size_t(chunk) * dim, keys.data()   + bank_base);
                std::copy_n(pending_values.data() + pend_base, size_t(chunk) * dim, values.data() + bank_base);
                std::copy_n(pending_scores.data() + size_t(g) * chunk, chunk, scores.data() + size_t(g) * capacity + records);
                std::copy_n(pending_positions.data(), chunk, positions.data() + size_t(g) * capacity + records);
            }
            records = keep;
            pending = 0;
            return;
        }

        // Eviction: overwrite only vacated slots (at most `chunk`).
        uint8_t * keep_slot = keep_scratch.data();
        int32_t * free_slots = free_scratch.data();
        for (int32_t g = 0; g < groups; ++g) {
            int32_t * order = order_scratch.data();
            std::iota(order, order + records + chunk, 0);
            auto score = [&](int32_t i) {
                return i < records ? scores[size_t(g) * capacity + i] : pending_scores[size_t(g) * chunk + (i - records)];
            };
            auto pos = [&](int32_t i) {
                return i < records ? positions[size_t(g) * capacity + i] : pending_positions[i - records];
            };
            auto cmp = [&](int32_t a, int32_t b) {
                const float sa = score(a);
                const float sb = score(b);
                return sa == sb ? pos(a) < pos(b) : sa > sb;
            };
            std::nth_element(order, order + keep, order + records + chunk, cmp);

            std::memset(keep_slot, 0, size_t(records));
            for (int32_t i = 0; i < keep; ++i) {
                const int32_t source = order[i];
                if (source < records) {
                    keep_slot[source] = 1;
                }
            }
            int32_t n_free = 0;
            for (int32_t j = 0; j < capacity; ++j) {
                if (j >= records || !keep_slot[j]) {
                    free_slots[n_free++] = j;
                }
            }
            int32_t free_pos = 0;
            for (int32_t i = 0; i < keep; ++i) {
                const int32_t source = order[i];
                if (source < records) {
                    continue;
                }
                assert(free_pos < n_free);
                const int32_t slot = free_slots[free_pos++];
                const int32_t p = source - records;
                const float * k = pending_keys.data()   + (size_t(g) * chunk + p) * dim;
                const float * v = pending_values.data() + (size_t(g) * chunk + p) * dim;
                std::copy_n(k, dim, keys.data()   + (size_t(g) * capacity + slot) * dim);
                std::copy_n(v, dim, values.data() + (size_t(g) * capacity + slot) * dim);
                scores[size_t(g) * capacity + slot]    = pending_scores[size_t(g) * chunk + p];
                positions[size_t(g) * capacity + slot] = pending_positions[p];
            }
            assert(free_pos == n_free);
        }
        records = keep;
        pending = 0;
    }

    template <typename WriteFn>
    void write(WriteFn && write) const {
        const int32_t fields[] = {groups, heads, dim, capacity, chunk, records, pending, next_position};
        write(fields, sizeof(fields));
        for (const auto * v : {&keys, &values, &scores, &pending_keys, &pending_values, &pending_scores}) {
            write(v->data(), v->size() * sizeof(float));
        }
        write(positions.data(), positions.size() * sizeof(int32_t));
        write(pending_positions.data(), pending_positions.size() * sizeof(int32_t));
    }

    template <typename ReadFn>
    static llama_rma_state read(ReadFn && read) {
        int32_t f[8];
        std::memcpy(f, read(sizeof(f)), sizeof(f));
        if (f[0] <= 0 || f[0] > 32 || f[1] <= 0 || f[1] > 128 || f[1] % f[0] != 0 ||
            f[2] <= 0 || f[2] > 512 ||
            f[3] <= 0 || f[3] > 4096 || f[4] <= 0 || f[4] > 1024 ||
            f[5] < 0 || f[5] > f[3] || f[6] < 0 || f[6] >= f[4] ||
            f[7] < 0 || f[7] >= std::numeric_limits<int32_t>::max() ||
            f[5] > f[7] || f[6] > f[7]) {
            throw std::runtime_error("Invalid EdgeRock RMA state header");
        }
        llama_rma_state state(f[0], f[1], f[2], f[3], f[4]);
        state.records = f[5];
        state.pending = f[6];
        state.next_position = f[7];
        for (auto * v : {&state.keys, &state.values, &state.scores, &state.pending_keys, &state.pending_values, &state.pending_scores}) {
            std::memcpy(v->data(), read(v->size() * sizeof(float)), v->size() * sizeof(float));
        }
        std::memcpy(state.positions.data(), read(state.positions.size() * sizeof(int32_t)), state.positions.size() * sizeof(int32_t));
        std::memcpy(state.pending_positions.data(), read(state.pending_positions.size() * sizeof(int32_t)), state.pending_positions.size() * sizeof(int32_t));
        return state;
    }
};

struct llama_rma_cache {
    std::map<int32_t, std::map<int32_t, llama_rma_state>> sequences;

    void clear() {
        sequences.clear();
    }

    void erase(int32_t sequence) {
        sequences.erase(sequence);
    }

    template <typename WriteFn>
    void write(WriteFn && write, int32_t sequence) const {
        const uint32_t magic = 0x524d4131; // "RMA1"
        uint32_t count = 0;
        for (const auto & item : sequences) {
            if (sequence < 0 || item.first == sequence) {
                ++count;
            }
        }
        write(&magic, sizeof(magic));
        write(&count, sizeof(count));
        for (const auto & item : sequences) {
            if (sequence >= 0 && item.first != sequence) {
                continue;
            }
            write(&item.first, sizeof(item.first));
            const uint32_t layers = uint32_t(item.second.size());
            write(&layers, sizeof(layers));
            for (const auto & layer : item.second) {
                write(&layer.first, sizeof(layer.first));
                layer.second.write(write);
            }
        }
    }

    template <typename ReadFn>
    void read(ReadFn && read, int32_t destination) {
        uint32_t magic = 0, count = 0;
        std::memcpy(&magic, read(sizeof(magic)), sizeof(magic));
        std::memcpy(&count, read(sizeof(count)), sizeof(count));
        if (magic != 0x524d4131 || count > 4096 || (destination >= 0 && count > 1)) {
            throw std::runtime_error("Invalid EdgeRock RMA cache");
        }
        std::map<int32_t, std::map<int32_t, llama_rma_state>> parsed;
        for (uint32_t i = 0; i < count; ++i) {
            int32_t source = 0;
            uint32_t layers = 0;
            std::memcpy(&source, read(sizeof(source)), sizeof(source));
            std::memcpy(&layers, read(sizeof(layers)), sizeof(layers));
            if (source < 0 || layers > 256) {
                throw std::runtime_error("Invalid EdgeRock RMA cache");
            }
            const int32_t seq = destination < 0 ? source : destination;
            auto seq_it = parsed.find(seq);
            if (seq_it == parsed.end()) {
                seq_it = parsed.emplace(seq, std::map<int32_t, llama_rma_state>()).first;
            } else if (destination < 0) {
                throw std::runtime_error("Invalid EdgeRock RMA cache: duplicate sequence");
            }
            auto & selected = seq_it->second;
            for (uint32_t j = 0; j < layers; ++j) {
                int32_t layer = 0;
                std::memcpy(&layer, read(sizeof(layer)), sizeof(layer));
                if (layer < 0) {
                    throw std::runtime_error("Invalid EdgeRock RMA layer");
                }
                if (selected.count(layer) != 0) {
                    throw std::runtime_error("Invalid EdgeRock RMA cache: duplicate layer");
                }
                auto state = llama_rma_state::read(read);
                selected.emplace(layer, std::move(state));
            }
        }
        if (destination < 0) {
            sequences = std::move(parsed);
        } else {
            sequences.erase(destination);
            auto it = parsed.find(destination);
            if (it != parsed.end()) {
                sequences.emplace(destination, std::move(it->second));
            }
        }
    }
};

// Per-layer RMA op descriptor owned by the KV cache.
struct llama_rma_op {
    llama_rma_cache * cache = nullptr;
    int32_t layer = 0;
    int32_t groups = 0;
    int32_t heads = 0;
    int32_t dim = 0;
    int32_t capacity = 0;
    int32_t chunk = 0;
    // Scratch for tokens that belong to more than one sequence.
    std::vector<float> other;
};

static inline size_t llama_rma_state_bytes(int32_t groups, int32_t dim, int32_t capacity, int32_t chunk) {
    return 8 * sizeof(int32_t) +
        (size_t(2) * groups * capacity * dim + size_t(2) * groups * chunk * dim +
         size_t(2) * groups * capacity + size_t(2) * groups * chunk) * sizeof(float) +
        (size_t(groups) * capacity + size_t(chunk)) * sizeof(int32_t);
}
