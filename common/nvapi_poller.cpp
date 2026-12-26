#include "nvapi_poller.h"

#ifdef _WIN32

#include <chrono>
#include <cstdio>
#include <algorithm>

#define NOMINMAX
#include <windows.h>
#if defined(__MINGW32__)
// mingw GCC has no SAL keywords (__success, __in, ...), and nvapi's salend.h
// undefs its empty stubs after every lite header, leaving the declarations
// in nvapi.h itself unparseable. __NVAPI_EMPTY_SAL (salend.h's own guard)
// keeps the stubs defined for the whole header; MSVC/clang-cl are unaffected.
#define __NVAPI_EMPTY_SAL
#endif
#include <nvapi.h>
#if defined(__MINGW32__)
#undef __NVAPI_EMPTY_SAL
#endif

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif


// Hysteresis below the pause temperature at which a paused (too-hot) GPU
// resumes polling, avoiding flapping right at the limit. Only used as a
// fallback when no resume temp is configured via set_temp_limits.
static constexpr int HEAT_RESUME_HYSTERESIS_C = 10;

static bool get_nvapi_handles(const std::vector<int>& cuda_devices,
                              std::vector<NvPhysicalGpuHandle>& out_handles)
{
    NvAPI_Status status = NvAPI_Initialize();
    if (status != NVAPI_OK) {
        fprintf(stderr, "[NvapiPoller] NvAPI_Initialize failed\n");
        return false;
    }

    NvPhysicalGpuHandle gpu_handles[NVAPI_MAX_PHYSICAL_GPUS] = {0};
    NvU32 gpu_count = 0;
    status = NvAPI_EnumPhysicalGPUs(gpu_handles, &gpu_count);
    if (status != NVAPI_OK) {
        fprintf(stderr, "[NvapiPoller] NvAPI_EnumPhysicalGPUs failed\n");
        return false;
    }

    // Resolve the WDDM-only CUDA ordinal list: explicit list if given (TCC
    // ordinals are skipped), otherwise auto-detect all non-TCC GPUs in ggml
    // logical order — same order the poller-warmup-fma heartbeat uses.
    std::vector<int> ordinals;
#ifdef GGML_USE_CUDA
    if (cuda_devices.empty()) {
        const int n_dev = ggml_backend_cuda_get_device_count();
        for (int i = 0; i < n_dev; ++i) {
            if (ggml_backend_cuda_device_is_tcc(i)) continue;
            ordinals.push_back(ggml_backend_cuda_get_device_ordinal(i));
        }
    }
#endif
    if (ordinals.empty()) {
        for (int ord : cuda_devices) {
            ordinals.push_back(ord);
        }
    }

    // Match each CUDA ordinal to a physical GPU by PCI bus ID (the positional
    // mapping breaks when TCC and WDDM GPUs interleave in NVAPI enumeration).
    for (int ord : ordinals) {
        char pci_bus_id[16] = {0};
#ifdef GGML_USE_CUDA
        // find which ggml logical device carries this ordinal, then its bus id
        bool found = false;
        const int n_dev = ggml_backend_cuda_get_device_count();
        for (int i = 0; i < n_dev; ++i) {
            if (ggml_backend_cuda_get_device_ordinal(i) == ord) {
                ggml_backend_cuda_get_device_pci_bus_id(i, pci_bus_id, sizeof(pci_bus_id));
                found = true;
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "[NvapiPoller] WARN: CUDA device %d not present in ggml\n", ord);
            continue;
        }
#endif
        // CUDA bus id format: "0000:01:00.0" → bus is the 2nd field, hex
        unsigned int bus_hex = 0;
        int consumed = 0;
        if (sscanf(pci_bus_id, "%*x:%x:%*x.%*x%n", &bus_hex, &consumed) != 1 || consumed == 0) {
            fprintf(stderr, "[NvapiPoller] WARN: cannot parse PCI bus id '%s'\n", pci_bus_id);
            continue;
        }

        NvPhysicalGpuHandle match = nullptr;
        for (NvU32 k = 0; k < gpu_count; ++k) {
            NvU32 nv_bus = 0;
            if (NvAPI_GPU_GetBusId(gpu_handles[k], &nv_bus) == NVAPI_OK && nv_bus == bus_hex) {
                match = gpu_handles[k];
                break;
            }
        }
        if (match) {
            NvAPI_ShortString gpu_name = {0};
            NvAPI_GPU_GetFullName(match, gpu_name);
            fprintf(stderr, "[NvapiPoller] WDDM[%zu] <- CUDA %d (%s, PCI %s)\n",
                    out_handles.size(), ord, gpu_name, pci_bus_id);
            out_handles.push_back(match);
        } else {
            fprintf(stderr, "[NvapiPoller] WARN: no NVAPI physical GPU for CUDA %d (PCI %s)\n", ord, pci_bus_id);
        }
    }

    return !out_handles.empty();
}

bool nvapi_gpu_temp_ok(int limit_celsius) {
    NvAPI_Status status = NvAPI_Initialize();
    if (status != NVAPI_OK) {
        fprintf(stderr, "[NvapiPoller] NvAPI_Initialize failed\n");
        return true; // fail-open
    }

    NvPhysicalGpuHandle gpu_handles[NVAPI_MAX_PHYSICAL_GPUS] = {0};
    NvU32 gpu_count = 0;
    status = NvAPI_EnumPhysicalGPUs(gpu_handles, &gpu_count);
    if (status != NVAPI_OK) {
        fprintf(stderr, "[NvapiPoller] NvAPI_EnumPhysicalGPUs failed\n");
        NvAPI_Unload();
        return true; // fail-open
    }

    bool ok = true;
    for (NvU32 k = 0; k < gpu_count; ++k) {
        NV_GPU_THERMAL_SETTINGS thermal = {};
        thermal.version = NV_GPU_THERMAL_SETTINGS_VER;
        if (NvAPI_GPU_GetThermalSettings(gpu_handles[k], NVAPI_THERMAL_TARGET_ALL, &thermal) != NVAPI_OK) {
            continue; // ignore GPUs that report no thermal data
        }
        for (int i = 0; i < NVAPI_MAX_THERMAL_SENSORS_PER_GPU; ++i) {
            if (thermal.sensor[i].controller != NVAPI_THERMAL_CONTROLLER_NONE &&
                    thermal.sensor[i].currentTemp >= limit_celsius) {
                fprintf(stderr, "shark: GPU %u temperature %d°C exceeds %d°C limit\n",
                        k, thermal.sensor[i].currentTemp, limit_celsius);
                ok = false;
            }
        }
    }

    NvAPI_Unload();
    return ok;
}

NvapiPoller::NvapiPoller(const std::vector<int>& devices, int interval_ms, int rounds)
    : devices(devices), intervals{interval_ms}, rounds(rounds) {
}

NvapiPoller::~NvapiPoller() {
    // Blocking teardown: request stop and wait for the thread to exit.
    should_run = false;
    if (worker.joinable()) {
        worker.join();
    }
    running = false;
}

void NvapiPoller::start() {
    if (running.load()) return;
    // Reap a previous thread that already exited after a non-blocking stop().
    // running == false here, so this join is immediate (thread has finished).
    if (worker.joinable()) {
        worker.join();
    }
    should_run = true;
    running = true;
    worker = std::thread(&NvapiPoller::thread_func, this);
}

// Non-blocking stop: only request the thread to exit. The decode thread never
// waits; the worker finishes its current cycle and clears running itself.
// The next start() (or the destructor) reaps the finished thread.
void NvapiPoller::stop() {
    if (!running.load()) return;
    should_run = false;
}

void NvapiPoller::get_hot_state(std::vector<uint8_t> & out) const {
    std::lock_guard<std::mutex> lk(hot_mtx);
    out = hot_state;
}

void NvapiPoller::get_penalties(std::vector<int> & out) const {
    std::lock_guard<std::mutex> lk(hot_mtx);
    out = penalties;
}

// No-op callback for the periodic utilization sampling subscription. The real
// "work" is done by the NVIDIA driver continuously computing GPU/FB/VID/BUS
// utilization samples on its backend; this callback merely holds the client alive.
static void __cdecl s_util_cb(NvPhysicalGpuHandle, NV_GPU_CLIENT_CALLBACK_UTILIZATION_DATA_V1 *) {
    // no-op: the periodic sampling itself keeps the backend active
}

// Upper bound on the display-id list queried per burst (4 heads + MST extras).
static constexpr int NVAPI_POLLER_MAX_DISPLAYS = 16;

// Display/scanout sub-burst: the display engine is the one driver path a pure
// CUDA process never touches, so it stays dormant and unclocked. One display-id
// enumeration feeds the per-display scanout/state queries; headless cards just
// return NVAPI_NO_CONNECTOR_FOUND and cost one call. A second, connected-only
// enumeration (see nvapi_display_output_burst) feeds the output/EDID probes.
static void nvapi_display_burst(NvPhysicalGpuHandle handle) {
    NvU32 count = 0;
    if (NvAPI_GPU_GetAllDisplayIds(handle, nullptr, &count) != NVAPI_OK || count == 0) {
        return;
    }
    NV_GPU_DISPLAYIDS displays[NVAPI_POLLER_MAX_DISPLAYS] = {};
    if (count > NVAPI_POLLER_MAX_DISPLAYS) {
        count = NVAPI_POLLER_MAX_DISPLAYS;
    }
    const NvAPI_Status status = NvAPI_GPU_GetAllDisplayIds(handle, displays, &count);
    if (status != NVAPI_OK && status != NVAPI_INSUFFICIENT_BUFFER) {
        return;
    }
    if (count > NVAPI_POLLER_MAX_DISPLAYS) {
        count = NVAPI_POLLER_MAX_DISPLAYS;
    }
    for (NvU32 d = 0; d < count; ++d) {
        if (!displays[d].isActive) continue; // only actively driven displays have scanout state
        const NvU32 displayId = displays[d].displayId;

        NV_SCANOUT_INFORMATION scanout = {};
        scanout.version = NV_SCANOUT_INFORMATION_VER;
        NvAPI_GPU_GetScanoutConfigurationEx(displayId, &scanout);

        NV_SCANOUT_INTENSITY_STATE_DATA intensity = {};
        intensity.version = NV_SCANOUT_INTENSITY_STATE_VER;
        NvAPI_GPU_GetScanoutIntensityState(displayId, &intensity);

        NV_SCANOUT_WARPING_STATE_DATA warping = {};
        warping.version = NV_SCANOUT_WARPING_STATE_VER;
        NvAPI_GPU_GetScanoutWarpingState(displayId, &warping);

        NV_GPU_SCANOUT_COMPOSITION_PARAMETER_VALUE value = NV_GPU_SCANOUT_COMPOSITION_PARAMETER_SET_TO_DEFAULT;
        float container = 0.0f;
        NvAPI_GPU_GetScanoutCompositionParameter(displayId,
                NV_GPU_SCANOUT_COMPOSITION_PARAMETER_WARPING_RESAMPLING_METHOD, &value, &container);
        NvAPI_GPU_GetScanoutCompositionParameter(displayId,
                NV_GPU_SCANOUT_COMPOSITION_PARAMETER_SCANOUT_INTENSITY_METHOD, &value, &container);
    }
}

// Connected-output sub-burst: GetAllDisplayIds covers every possible output and
// feeds the scanout reads above, but only the connected list carries the
// displayId -> outputId mapping used by the legacy output-type/EDID queries.
// DPMST-aware: the list includes the MST sinks of a connected connector.
static void nvapi_display_output_burst(NvPhysicalGpuHandle handle) {
    NvU32 count = 0;
    if (NvAPI_GPU_GetConnectedDisplayIds(handle, nullptr, &count, 0) != NVAPI_OK || count == 0) {
        return;
    }
    NV_GPU_DISPLAYIDS displays[NVAPI_POLLER_MAX_DISPLAYS] = {};
    if (count > NVAPI_POLLER_MAX_DISPLAYS) {
        count = NVAPI_POLLER_MAX_DISPLAYS;
    }
    const NvAPI_Status status = NvAPI_GPU_GetConnectedDisplayIds(handle, displays, &count, 0);
    if (status != NVAPI_OK && status != NVAPI_INSUFFICIENT_BUFFER) {
        return;
    }
    if (count > NVAPI_POLLER_MAX_DISPLAYS) {
        count = NVAPI_POLLER_MAX_DISPLAYS;
    }

    NvU32 outputsMask = 0;
    for (NvU32 d = 0; d < count; ++d) {
        NvPhysicalGpuHandle outputGpu = nullptr;
        NvU32 outputId = 0;
        if (NvAPI_SYS_GetGpuAndOutputIdFromDisplayId(displays[d].displayId, &outputGpu, &outputId) != NVAPI_OK) {
            continue;
        }
        if (outputGpu != handle || outputId == 0) {
            continue;
        }
        outputsMask |= outputId;

        NV_GPU_OUTPUT_TYPE outputType = NVAPI_GPU_OUTPUT_UNKNOWN;
        NvAPI_GPU_GetOutputType(handle, outputId, &outputType);

        NV_EDID edid = {};
        edid.version = NV_EDID_VER;
        NvAPI_GPU_GetEDID(handle, outputId, &edid);
    }
    // ValidateOutputCombination needs at least two distinct output bits.
    if (outputsMask != 0 && (outputsMask & (outputsMask - 1)) != 0) {
        NvAPI_GPU_ValidateOutputCombination(handle, outputsMask);
    }
}

// System-level topology/driver reads. They are not tied to a GPU handle, so the
// poll cycle issues them once when at least one GPU burst actually ran.
static void nvapi_system_burst() {
    NV_CHIPSET_INFO chipset = {};
    chipset.version = NV_CHIPSET_INFO_VER;
    NvAPI_SYS_GetChipSetInfo(&chipset);

    NV_PHYSICAL_GPUS physical = {};
    physical.version = NV_PHYSICAL_GPUS_VER;
    NvAPI_SYS_GetPhysicalGPUs(&physical);

    NV_LOGICAL_GPUS logical = {};
    logical.version = NV_LOGICAL_GPUS_VER;
    NvAPI_SYS_GetLogicalGPUs(&logical);

    NV_LID_DOCK_PARAMS lidDock = {};
    lidDock.version = NV_LID_DOCK_PARAMS_VER;
    NvAPI_SYS_GetLidAndDockInfo(&lidDock);

    NvU32 driverVersion = 0;
    NvAPI_ShortString branch = {0};
    NvAPI_SYS_GetDriverAndBranchVersion(&driverVersion, branch);
}

// NGX / DRS runtime-parameter path added by the Sept 2026 NVAPI SDK refresh
// (commit b41741e). A DRS-only session (processIdentifier 0) needs no D3D
// device and no NGX application, so it can be opened from the poller thread;
// the per-round read then exercises the driver's NGX/settings backend. Drivers
// predating the interface return an error and the session stays closed.
static NvU64 nvapi_ngx_open() {
    NV_NGX_SESSION_PARAMS params = {};
    params.version = NV_NGX_SESSION_PARAMS_VER;
    params.processIdentifier = 0; // DRS-only: no MMF mapping, no NGX app needed
    if (NvAPI_NGX_OpenSession(&params) != NVAPI_OK) {
        return 0;
    }
    return params.hSession;
}

static void nvapi_ngx_burst(NvU64 session) {
    if (session == 0) return;
    NV_NGX_RUNTIME_KEY_VALUE value = {};
    value.key = NV_NGX_RUNTIME_KEY_RESERVED0;
    NV_NGX_GET_RUNTIME_PARAMS params = {};
    params.version = NV_NGX_GET_RUNTIME_PARAMS_VER;
    params.hSession = session;
    params.persist = NV_TRUE; // read the persisted DRS copy
    params.count = 1;
    params.pRuntimeValues = &value;
    NvAPI_NGX_GetRuntimeParams(&params);
}

static void nvapi_ngx_close(NvU64 session) {
    if (session == 0) return;
    NV_NGX_SESSION_PARAMS params = {};
    params.version = NV_NGX_SESSION_PARAMS_VER;
    params.hSession = session;
    NvAPI_NGX_CloseSession(&params);
}

void NvapiPoller::thread_func() {
    std::vector<NvPhysicalGpuHandle> handles;
    if (!get_nvapi_handles(devices, handles)) {
        fprintf(stderr, "[NvapiPoller] Failed to get NVAPI handles\n");
        return;
    }

    // Resolve per-GPU intervals: a single value broadcasts to every card, more
    // values map positionally (WDDM slot order), missing values => 0 (off).
    std::vector<int> per_gpu(handles.size(), 0);
    if (intervals.size() == 1) {
        std::fill(per_gpu.begin(), per_gpu.end(), intervals[0]);
    } else {
        const size_t n = std::min(intervals.size(), handles.size());
        for (size_t k = 0; k < n; ++k) per_gpu[k] = intervals[k];
    }
    bool any_active = false;
    for (int v : per_gpu) if (v > 0) any_active = true;
    if (!any_active) {
        fprintf(stderr, "[NvapiPoller] no WDDM GPU has a positive interval, exiting\n");
        running = false;
        return;
    }

    fprintf(stderr, "[NvapiPoller] Started on %zu device(s), per-GPU interval(s) (ms):", handles.size());
    for (int v : per_gpu) fprintf(stderr, " %d", v);
    fprintf(stderr, "\n");

    // Periodic utilization sampling: registering makes the driver continuously
    // compute per-domain (GPU/FB/VID/BUS) utilization on its own backend rather
    // than on a one-shot query. The callback is intentionally a no-op — the work
    // is done by the driver computing the samples, which keeps the GPU busy.
    // One subscription per active physical GPU; we must unregister before
    // NvAPI_Unload. Skipped in monitor-only mode: it adds driver load, and
    // --poller-warmup-fma only needs the temperature tracking.
    if (!monitor_only.load()) {
        std::vector<NV_GPU_CLIENT_UTILIZATION_PERIODIC_CALLBACK_SETTINGS> util_settings(handles.size());
        for (size_t k = 0; k < handles.size(); ++k) {
            const int itv = per_gpu[k];
            if (itv <= 0) continue; // GPU is off: no subscription
            util_settings[k].version = NV_GPU_CLIENT_UTILIZATION_PERIODIC_CALLBACK_SETTINGS_VER;
            util_settings[k].super.super.pCallbackParam = nullptr;
            util_settings[k].super.callbackPeriodms    = (NvU32) itv;
            util_settings[k].callback = s_util_cb;
            NvAPI_Status status = NvAPI_GPU_ClientRegisterForUtilizationSampleUpdates(handles[k], &util_settings[k]);
            if (status != NVAPI_OK) {
                fprintf(stderr, "[NvapiPoller] utilization subscription on GPU %zu failed (0x%x)\n", k, (unsigned) status);
            }
        }
    }

    // NGX/DRS runtime-parameter session (Sept 2026 NVAPI SDK, b41741e). Opened
    // once for the whole run; each burst reads it as an extra driver poke. Not
    // opened in monitor-only mode: the burst never runs there anyway.
    NvU64 ngx_session = 0;
    if (!monitor_only.load()) {
        ngx_session = nvapi_ngx_open();
        fprintf(stderr, "[NvapiPoller] NGX runtime-param read: %s\n",
                ngx_session != 0 ? "enabled" : "unavailable (driver predates the interface)");
    }

    // Per-card heat state: local_hot[k] = GPU k is too hot to poll. Updated
    // each cycle; a paused GPU resumes once it cools below limit - hysteresis.
    // Published to the member hot_state so llama can feed the heartbeat skip.
    std::vector<uint8_t> local_hot(handles.size(), 0);
    // Seed from the member so penalties accumulated by a previous poller run
    // (e.g. an earlier TG phase) survive: they must never recover for the life
    // of the process, only grow.
    std::vector<int> local_penalties;
    {
        std::lock_guard<std::mutex> lk(hot_mtx);
        local_penalties = penalties;
    }
    if (local_penalties.size() < handles.size()) {
        local_penalties.resize(handles.size(), 0);
    }
    std::vector<int> hot_streak(handles.size(), 0); // consecutive hot cycles per card
    std::vector<std::chrono::steady_clock::time_point> next_due(handles.size(), std::chrono::steady_clock::time_point{}); // explicit type: bare {} is ambiguous on libstdc++

    while (should_run.load()) {
        const auto now = std::chrono::steady_clock::now();
        bool any_checked = false;
        bool any_burst = false;
        for (size_t k = 0; k < handles.size(); ++k) {
            const int itv = per_gpu[k];
            if (itv <= 0) continue; // GPU interval off
            if (next_due[k] != std::chrono::steady_clock::time_point{} && now < next_due[k]) {
                continue; // not yet due
            }
            next_due[k] = now + std::chrono::milliseconds(itv);
            any_checked = true;

            // Per-card temperature protection. A hot card is skipped (no
            // queries, no burst) while the other GPUs keep being polled.
            const int pause_temp  = this->pause_temp.load();
            const int resume_temp = this->resume_temp.load() > 0 ? this->resume_temp.load()
                                                                 : pause_temp - HEAT_RESUME_HYSTERESIS_C;
            if (pause_temp > 0) {
                NV_GPU_THERMAL_SETTINGS thermal = {};
                thermal.version = NV_GPU_THERMAL_SETTINGS_VER;
                if (NvAPI_GPU_GetThermalSettings(handles[k], NVAPI_THERMAL_TARGET_ALL, &thermal) != NVAPI_OK) {
                    continue;
                }
                // Any sensor at/above the pause temp counts as a hot cycle for
                // this card this poll. Track consecutive hot cycles: two in a row
                // permanently lower the card's FMA scale by 16 (accumulates).
                bool card_hot = false;
                for (int i = 0; i < NVAPI_MAX_THERMAL_SENSORS_PER_GPU; ++i) {
                    if (thermal.sensor[i].controller == NVAPI_THERMAL_CONTROLLER_NONE) {
                        continue;
                    }
                    const int t = thermal.sensor[i].currentTemp;
                    if (t >= pause_temp) {
                        card_hot = true;
                        if (!local_hot[k]) {
                            fprintf(stderr, "[NvapiPoller] GPU %zu at %d°C >= %d°C, pausing polling to protect card\n",
                                    k, t, pause_temp);
                            local_hot[k] = true;
                        }
                    } else if (t < resume_temp && local_hot[k]) {
                        fprintf(stderr, "[NvapiPoller] GPU %zu cooled to %d°C, resuming polling\n", k, t);
                        local_hot[k] = false;
                    }
                }
                if (card_hot) {
                    hot_streak[k]++;
                    if (hot_streak[k] == 2) {
                        // Permanent FMA scale penalty: two consecutive hot cycles
                        // lower the multiplier by 16 (1/256ths), accumulates and
                        // never recovers for the life of the process. Only the
                        // first double-hot of a sustained episode counts; the
                        // streak keeps climbing, so a later double-hot (after the
                        // card cooled and the streak reset) lowers it again.
                        local_penalties[k] += 16;
                        fprintf(stderr, "[NvapiPoller] GPU %zu hot twice in a row: FMA scale permanently lowered by 16 (now -%d/256)\n",
                                k, local_penalties[k]);
                    }
                } else {
                    hot_streak[k] = 0; // cooled this cycle: reset the streak
                }
            }

            if (monitor_only.load() || local_hot[k]) {
                continue; // temperature tracking only, or too hot to burst
            }

            auto handle = handles[k];
            for (int round = 0; round < rounds; ++round) {
                any_burst = true;
                // Aggressive NVAPI burst — forces high P-states via driver queries

                // 1. Dynamic P-states
                NV_GPU_DYNAMIC_PSTATES_INFO_EX dynPstates = {};
                dynPstates.version = NV_GPU_DYNAMIC_PSTATES_INFO_EX_VER;
                NvAPI_GPU_GetDynamicPstatesInfoEx(handle, &dynPstates);

                // 2. P-states 2.0
                NV_GPU_PERF_PSTATES20_INFO pstates20 = {};
                pstates20.version = NV_GPU_PERF_PSTATES20_INFO_VER;
                NvAPI_GPU_GetPstates20(handle, &pstates20);

                // 3. Clocks - query multiple types (current, base, boost)
                NV_GPU_CLOCK_FREQUENCIES clocks = {};
                clocks.version = NV_GPU_CLOCK_FREQUENCIES_VER;

                clocks.ClockType = NV_GPU_CLOCK_FREQUENCIES_CURRENT_FREQ;
                NvAPI_GPU_GetAllClockFrequencies(handle, &clocks);

                clocks.ClockType = NV_GPU_CLOCK_FREQUENCIES_BASE_CLOCK;
                NvAPI_GPU_GetAllClockFrequencies(handle, &clocks);

                clocks.ClockType = NV_GPU_CLOCK_FREQUENCIES_BOOST_CLOCK;
                NvAPI_GPU_GetAllClockFrequencies(handle, &clocks);

                // 4. Thermal settings
                NV_GPU_THERMAL_SETTINGS thermal = {};
                thermal.version = NV_GPU_THERMAL_SETTINGS_VER;
                NvAPI_GPU_GetThermalSettings(handle, NVAPI_THERMAL_TARGET_ALL, &thermal);

                // 5. Memory info
                NV_GPU_MEMORY_INFO_EX memInfo = {};
                memInfo.version = NV_GPU_MEMORY_INFO_EX_VER;
                NvAPI_GPU_GetMemoryInfoEx(handle, &memInfo);

                // 6. Fan tachometer
                NvU32 tach = 0;
                NvAPI_GPU_GetTachReading(handle, &tach);

                // 7. Performance decrease info
                NvU32 perfDec = 0;
                NvAPI_GPU_GetPerfDecreaseInfo(handle, &perfDec);

                // 8. Older P-states info (legacy, still useful)
                NV_GPU_PERF_PSTATES_INFO pstatesInfo = {};
                pstatesInfo.version = NV_GPU_PERF_PSTATES_INFO_VER;
                NvAPI_GPU_GetPstatesInfoEx(handle, &pstatesInfo, 0);

                // 9. GPU core count
                NvU32 coreCount = 0;
                NvAPI_GPU_GetGpuCoreCount(handle, &coreCount);

                // 10. PCI identifiers
                NvU32 deviceId = 0, subSystemId = 0, revisionId = 0, extDeviceId = 0;
                NvAPI_GPU_GetPCIIdentifiers(handle, &deviceId, &subSystemId, &revisionId, &extDeviceId);

                // 11. Bus type / bus ID
                NV_GPU_BUS_TYPE busType = NVAPI_GPU_BUS_TYPE_UNDEFINED;
                NvAPI_GPU_GetBusType(handle, &busType);

                NvU32 busId = 0;
                NvAPI_GPU_GetBusId(handle, &busId);

                // 12. Current P-state (forces P-state reporting path)
                NV_GPU_PERF_PSTATE_ID currentPstate = NVAPI_GPU_PERF_PSTATE_UNDEFINED;
                NvAPI_GPU_GetCurrentPstate(handle, &currentPstate);

                // 13. Current PCIE downstream width (forces PCIE transaction)
                NvU32 pcieWidth = 0;
                NvAPI_GPU_GetCurrentPCIEDownstreamWidth(handle, &pcieWidth);

                // 14. Encoder statistics (engages video encode engine path)
                NV_ENCODER_STATISTICS encStats = {};
                encStats.version = NV_ENCODER_STATISTICS_VER1;
                NvAPI_GPU_GetEncoderStatistics(handle, &encStats);

                // 15. GPU type / system type / SLI state (info paths)
                NV_GPU_TYPE gpuType = NV_SYSTEM_TYPE_GPU_UNKNOWN;
                NvAPI_GPU_GetGPUType(handle, &gpuType);

                NV_SYSTEM_TYPE sysType = NV_SYSTEM_TYPE_UNKNOWN;
                NvAPI_GPU_GetSystemType(handle, &sysType);

                // 16. PCIe slot / IRQ (bus plumbing)
                NvU32 busSlotId = 0;
                NvAPI_GPU_GetBusSlotId(handle, &busSlotId);

                NvU32 irq = 0;
                NvAPI_GPU_GetIRQ(handle, &irq);

                // 17. VBIOS reads (firmware path)
                NvU32 vbiosRev = 0, vbiosOemRev = 0;
                NvAPI_GPU_GetVbiosRevision(handle, &vbiosRev);
                NvAPI_GPU_GetVbiosOEMRevision(handle, &vbiosOemRev);
                NvAPI_ShortString vbiosStr = {0};
                NvAPI_GPU_GetVbiosVersionString(handle, vbiosStr);

                // 18. Frame buffer reads (memory path)
                NvU32 physFb = 0, virtFb = 0;
                NvAPI_GPU_GetPhysicalFrameBufferSize(handle, &physFb);
                NvAPI_GPU_GetVirtualFrameBufferSize(handle, &virtFb);

                // 19. Board info / memory bus width (board EEPROM + memory paths)
                NV_BOARD_INFO boardInfo = {};
                boardInfo.version = NV_BOARD_INFO_VER;
                NvAPI_GPU_GetBoardInfo(handle, &boardInfo);

                NvU32 ramBusWidth = 0;
                NvAPI_GPU_GetRamBusWidth(handle, &ramBusWidth);

                // 20. Architecture info (heavy chip-config read)
                NV_GPU_ARCH_INFO archInfo = {};
                archInfo.version = NV_GPU_ARCH_INFO_VER;
                NvAPI_GPU_GetArchInfo(handle, &archInfo);

                // 21. Virtualization mode
                NV_GPU_VIRTUALIZATION_INFO virtInfo = {};
                virtInfo.version = NV_GPU_VIRTUALIZATION_INFO_VER;
                NvAPI_GPU_GetVirtualizationInfo(handle, &virtInfo);

                // 22. Encoder sessions (engages video encode path)
                NV_ENCODER_SESSIONS_INFO encSessions = {};
                encSessions.version = NV_ENCODER_SESSIONS_INFO_VER;
                NvAPI_GPU_GetEncoderSessionsInfo(handle, &encSessions);

                // 23. GSP features (engages system processor firmware path)
                NV_GPU_GSP_INFO gspInfo = {};
                gspInfo.version = NV_GPU_GSP_INFO_VER;
                NvAPI_GPU_GetGspFeatures(handle, &gspInfo);

                // 24. GPU UUID (dedicated identifier path)
                NV_GPU_UUID gpuUuid = {};
                gpuUuid.version = NV_GPU_UUID_VER;
                NvAPI_GPU_GetUUID(handle, &gpuUuid);

                // 25. Overclock status (engages OC/perf clock control path)
                NV_GPU_OVERCLOCK_STATUS ocStatus = {};
                ocStatus.version = NV_GPU_OVERCLOCK_STATUS_VER;
                NvAPI_GPU_GetOverclockStatus(handle, &ocStatus);

                // 26. HDCP support status (display-protection path)
                NV_GPU_GET_HDCP_SUPPORT_STATUS hdcpStatus = {};
                hdcpStatus.version = NV_GPU_GET_HDCP_SUPPORT_STATUS_VER;
                NvAPI_GPU_GetHDCPSupportStatus(handle, &hdcpStatus);

                // 27. GPU info (tensor/RT core inventory, chip-config path)
                NV_GPU_INFO gpuInfo = {};
                gpuInfo.version = NV_GPU_INFO_VER;
                NvAPI_GPU_GetGPUInfo(handle, &gpuInfo);

                // 28. VR readiness (VR runtime/perf path)
                NV_GPU_VR_READY vrReady = {};
                vrReady.version = NV_GPU_VR_READY_VER;
                NvAPI_GPU_GetVRReadyData(handle, &vrReady);

                // 29. Licensable features (license-manager IPC)
                NV_LICENSABLE_FEATURES licensable = {};
                licensable.version = NV_LICENSABLE_FEATURES_VER;
                NvAPI_GPU_GetLicensableFeatures(handle, &licensable);

                // 30. Shader sub-pipe count (SM inventory path)
                NvU32 subPipes = 0;
                NvAPI_GPU_GetShaderSubPipeCount(handle, &subPipes);

                // 31. Logical GPU info (OS adapter LUID + multicast node mask)
                NvLogicalGpuHandle logicalGpu = nullptr;
                if (NvAPI_GetLogicalGPUFromPhysicalGPU(handle, &logicalGpu) == NVAPI_OK) {
                    NvU64 osAdapterId = 0; // LUID-sized storage
                    NV_LOGICAL_GPU_DATA logicalData = {};
                    logicalData.version = NV_LOGICAL_GPU_DATA_VER;
                    logicalData.pOSAdapterId = &osAdapterId;
                    NvAPI_GPU_GetLogicalGpuInfo(logicalGpu, &logicalData);
                }

                // 32. ECC status/configuration (frame-buffer ECC path)
                NV_GPU_ECC_STATUS_INFO eccStatus = {};
                eccStatus.version = NV_GPU_ECC_STATUS_INFO_VER;
                NvAPI_GPU_GetECCStatusInfo(handle, &eccStatus);

                NV_GPU_ECC_CONFIGURATION_INFO eccConfig = {};
                eccConfig.version = NV_GPU_ECC_CONFIGURATION_INFO_VER;
                NvAPI_GPU_GetECCConfigurationInfo(handle, &eccConfig);

                NV_GPU_ECC_ERROR_INFO eccErrors = {};
                eccErrors.version = NV_GPU_ECC_ERROR_INFO_VER;
                NvAPI_GPU_GetECCErrorInfo(handle, &eccErrors);

                // 33. Display engine / scanout / output/EDID path
                nvapi_display_burst(handle);
                nvapi_display_output_burst(handle);

                // 34. On-board illumination MCU (I2C LED controller inventory + control readback)
                NV_GPU_QUERY_ILLUMINATION_SUPPORT_PARM illumSupport = {};
                illumSupport.version = NV_GPU_QUERY_ILLUMINATION_SUPPORT_PARM_VER;
                illumSupport.hPhysicalGpu = handle;
                illumSupport.Attribute = NV_GPU_IA_LOGO_BRIGHTNESS;
                if (NvAPI_GPU_QueryIlluminationSupport(&illumSupport) == NVAPI_OK && illumSupport.bSupported) {
                    NV_GPU_GET_ILLUMINATION_PARM illumination = {};
                    illumination.version = NV_GPU_GET_ILLUMINATION_PARM_VER;
                    illumination.hPhysicalGpu = handle;
                    illumination.Attribute = NV_GPU_IA_LOGO_BRIGHTNESS;
                    NvAPI_GPU_GetIllumination(&illumination);
                }

                NV_GPU_CLIENT_ILLUM_DEVICE_INFO_PARAMS illumDevices = {};
                illumDevices.version = NV_GPU_CLIENT_ILLUM_DEVICE_INFO_PARAMS_VER;
                NvAPI_GPU_ClientIllumDevicesGetInfo(handle, &illumDevices);

                NV_GPU_CLIENT_ILLUM_DEVICE_CONTROL_PARAMS illumDeviceCtrl = {};
                illumDeviceCtrl.version = NV_GPU_CLIENT_ILLUM_DEVICE_CONTROL_PARAMS_VER;
                NvAPI_GPU_ClientIllumDevicesGetControl(handle, &illumDeviceCtrl);

                NV_GPU_CLIENT_ILLUM_ZONE_INFO_PARAMS illumZones = {};
                illumZones.version = NV_GPU_CLIENT_ILLUM_ZONE_INFO_PARAMS_VER;
                NvAPI_GPU_ClientIllumZonesGetInfo(handle, &illumZones);

                NV_GPU_CLIENT_ILLUM_ZONE_CONTROL_PARAMS illumZoneCtrl = {};
                illumZoneCtrl.version = NV_GPU_CLIENT_ILLUM_ZONE_CONTROL_PARAMS_VER;
                NvAPI_GPU_ClientIllumZonesGetControl(handle, &illumZoneCtrl);

                // 35. Display-driver package info (driver registry path)
                NV_DISPLAY_DRIVER_INFO driverInfo = {};
                driverInfo.version = NV_DISPLAY_DRIVER_INFO_VER;
                NvAPI_SYS_GetDisplayDriverInfo(&driverInfo);

                // 36. NGX runtime parameters (Sept 2026 NVAPI SDK, b41741e)
                nvapi_ngx_burst(ngx_session);

                // 37. Workstation feature state (VR-ready / vGPU provision paths)
                NvAPI_GPU_QueryWorkstationFeatureSupport(handle, NV_GPU_WORKSTATION_FEATURE_TYPE_NVIDIA_RTX_VR_READY);
                NvAPI_GPU_QueryWorkstationFeatureSupport(handle, NV_GPU_WORKSTATION_FEATURE_TYPE_PROVIZ);
            }
        }

        if (any_burst) {
            nvapi_system_burst();
        }

        // Publish the per-card heat state (for any in-process consumer) and the
        // shared skip mask, so the warmup (--poller-warmup-fma) and the autonomous pings
        // (--poller-ping-mem mem / --poller-ping-fma FMA / --poller-ping-mma MMA) skip too-hot cards. The poller no
        // longer pings itself: the mem stream is --poller-ping-mem's job, the FMA/MMA
        // warmup --poller-warmup-fma's (per decode batch) or --poller-ping-fma's/--poller-ping-mma's (fixed cadence).
        if (any_checked) {
            {
                std::lock_guard<std::mutex> lk(hot_mtx);
                hot_state = local_hot;
                penalties = local_penalties;
            }
#ifdef GGML_USE_CUDA
            ggml_backend_cuda_set_poller_skip(
                local_hot.empty() ? nullptr : reinterpret_cast<const bool *>(local_hot.data()),
                (int) local_hot.size());
            ggml_backend_cuda_set_poller_penalty(
                local_penalties.empty() ? nullptr : local_penalties.data(),
                (int) local_penalties.size());
#endif
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Unregister utilization subscriptions (callback == nullptr means unregister).
    if (!monitor_only.load()) {
        for (size_t k = 0; k < handles.size(); ++k) {
            NV_GPU_CLIENT_UTILIZATION_PERIODIC_CALLBACK_SETTINGS unreg = {};
            unreg.version   = NV_GPU_CLIENT_UTILIZATION_PERIODIC_CALLBACK_SETTINGS_VER;
            unreg.callback  = nullptr;
            NvAPI_GPU_ClientRegisterForUtilizationSampleUpdates(handles[k], &unreg);
        }
    }

    nvapi_ngx_close(ngx_session);

    NvAPI_Unload();
    fprintf(stderr, "[NvapiPoller] Stopped\n");
    running = false; // non-blocking stop: mark idle so the next start() can relaunch
}

#endif // _WIN32
