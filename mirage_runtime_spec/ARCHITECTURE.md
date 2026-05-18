# Mirage Runtime — System Architecture

> **Audience:** the engineer (human or Claude Code) who will write the runtime.
>
> **Scope:** every major subsystem, its boundaries, its data structures, its threading model, and its lowering targets. Code-level types are illustrative; the source of truth is the headers in `csrc/include/`.
>
> **Companion documents:**
>
> - [`README.md`](./README.md) — what Mirage is and why it exists.
> - [`CLAUDE.md`](./CLAUDE.md) — repo conventions and commands.
> - [`SPEC_MIRAGE_IR.md`](./SPEC_MIRAGE_IR.md) — MLIR dialect op-by-op spec.
> - [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md) — research that informed every decision below, with citations.
> - [`ROADMAP.md`](./ROADMAP.md) — sprint-level implementation plan.

---

## 1. Design principles

These are the non-negotiables. Every architectural decision below derives from one or more of them.

1. **World models are not LLMs.** The unit of admission is a *stream session* (minutes long), not a request (seconds). The unit of scheduling is a *denoising step over a chunk of frames*, not a token. Continuous-batching for short requests breaks; sequence-sticky scheduling for long streams is correct. See `RESEARCH_NOTES.md §1` (vLLM lessons) for why.
2. **Diffusion is compute-bound on every step.** Every step is a "prefill" — there is no memory-bound decode phase. PagedAttention's batch-amplification win is small. The big levers are **spatial/sequence parallelism**, **CFG-parallel**, and **temporal feature reuse**.
3. **Cross-vendor or die.** The single largest non-NVIDIA opportunity in AI infrastructure is portability. Mirage's compiler stack is **MLIR-first**. NVIDIA-specific code lives behind a backend interface. AMD, Apple, Jetson, Trainium are first-class targets in the architecture even if they ship later.
4. **AOT-compile per shape, JIT-fallback otherwise.** Diffusion graphs are static per `(model, resolution, frames, steps, batch)`. Build-time engine compilation à la TensorRT pays back hugely. JIT/eager is a fallback for development, not a production target.
5. **The IR is the moat.** A WM-native MLIR dialect ("Mirage IR") that captures `frame_stream_attention`, `diffusion_step`, `latent_cache`, `action_inject`, `cfg_split/combine`, `step_distill` as first-class ops is the technical leverage no competitor has. Every subsystem lowers to or composes with this IR.
6. **C++ in the hot path. Python on the edges.** The scheduler, memory manager, and worker loop are C++. Model registry, weight loading, benchmark harness, and APIs are Python. Same split as vLLM today and TensorRT-LLM — proven pattern.
7. **Open source the core. Commercialize the surface.** Apache-2.0 runtime + MLIR dialect + kernels. Enterprise tier: multi-target codegen support, eval harness, custom-kernel synthesis (Mirage Kernel, separate product), on-prem deployment automation, support.

---

## 2. Layered view

```
╔══════════════════════════════════════════════════════════════════════╗
║  Layer 7 ·  Public APIs                                              ║
║  Python · HTTP/gRPC streaming · OpenAI-compatible · Triton-IS backend║
╠══════════════════════════════════════════════════════════════════════╣
║  Layer 6 ·  Serving                                                  ║
║  Session Manager · Frame Scheduler · Telemetry / Eval                ║
╠══════════════════════════════════════════════════════════════════════╣
║  Layer 5 ·  Engine                                                   ║
║  Executor · Worker pool · Disaggregated stages (TextEnc / DiT / VAE) ║
╠══════════════════════════════════════════════════════════════════════╣
║  Layer 4 ·  Memory                                                   ║
║  PagedLatentCache · KV manager · Activation arena · NIXL fabric      ║
╠══════════════════════════════════════════════════════════════════════╣
║  Layer 3 ·  Compiler                                                 ║
║  Frontend (PyTorch export → StableHLO → Mirage IR) · Passes · Engine ║
║  cache · AOT artifact store                                          ║
╠══════════════════════════════════════════════════════════════════════╣
║  Layer 2 ·  Kernels                                                  ║
║  FlashAttn-3 · SVG-v2 · PAB · fused AdaLN · FP8 GEMM · 3D conv       ║
║  W4A8 SmoothQuant · paged latent read/write · CUTLASS / Triton       ║
╠══════════════════════════════════════════════════════════════════════╣
║  Layer 1 ·  Backends                                                 ║
║  CUDA · HIP · Metal · TritonGPU · IREE/HAL · CPU                     ║
╚══════════════════════════════════════════════════════════════════════╝
```

Each layer talks only to the layer directly below it, and exposes a single C++ interface to the layer above. Python bindings exist at Layer 7 and (for development) at Layer 5. There is no Python in Layers 1–6 at runtime.

---

## 3. Request lifecycle

The canonical happy path for a single interactive WM stream:

1. **Client opens a session** — HTTP POST `/v1/sessions` with `{model, resolution, target_fps, prompt, action_schema, quality_profile}`. Returns `session_id` and a WebSocket / SSE URL.
2. **Session Manager** (Layer 6, C++) allocates a session record, picks a *quality profile* (e.g., `interactive_360p_4step`, `cinematic_720p_8step`), reserves a `PagedLatentCache` block reservation and an `AdmissionTicket` from the Frame Scheduler.
3. **Compiler check** — Engine looks up `(model_id, resolution, batch, steps, backend, dtype)` in the engine cache. Cache hit → ready in 90 ms. Cache miss → AOT compile (15–90 s); session stays in `WARMING` until ready, with a JIT eager fallback for the first N frames.
4. **Worker assignment** — Session is pinned to a `Worker` (one worker = one GPU stream + its CUDA graphs + its kernel JIT cache). Sticky session-to-worker affinity to keep latent cache warm.
5. **Frame loop** — for each requested frame:
   1. Action arrives (or is implicit, e.g., "continue"); enqueued in session's action queue.
   2. Frame Scheduler picks `N_step` denoising steps and a CFG schedule appropriate for the quality profile and current load.
   3. Executor runs the compiled subgraph: tokenize action → action_inject → diffusion_step ×N → video_detokenize → emit frame to output queue.
   4. Latent state for this frame is persisted into the PagedLatentCache so the next frame can attend over it.
6. **Backpressure** — if the output queue depth exceeds the deadline, Frame Scheduler downgrades the next frame's quality profile (e.g., fewer steps, lower CFG, sparser attention) before recompiling.
7. **Session close** — `DELETE /v1/sessions/{id}`. Cache blocks returned to the pool. Telemetry flushed.

The Mirage scheduling unit is **(session, frame, step)**, not (request, token). Everything below is built around that fact.

---

## 4. Subsystem specifications

### 4.1 Session Manager (Layer 6)

**Responsibility.** Own the lifecycle of every active stream. Authoritative for `(session_id → SessionRecord)`.

**Public interface (C++):**

```cpp
class SessionManager {
public:
    StatusOr<SessionId> Create(const SessionConfig& cfg);
    Status                Close(SessionId id);
    Status                EnqueueAction(SessionId id, const Action& a);
    Status                Subscribe(SessionId id, FrameSink* sink);
    SessionRecord*        Lookup(SessionId id);  // borrow; not owning
    std::vector<SessionStats> Stats() const;
};
```

**Internal state.** Sharded hash map (`absl::flat_hash_map<SessionId, std::unique_ptr<SessionRecord>>`) under a striped reader-writer lock. Each `SessionRecord` carries `WorkerId`, `EngineHandle`, `PagedLatentCache::Reservation`, `ActionQueue`, `FrameQueue`, `QualityProfile`, telemetry counters.

**Threading.** Public API is thread-safe. Lookup is hot — design it to be ~50 ns under contention. Lifecycle operations (Create/Close) take exclusive shards.

**Why not just use vLLM's request manager?** vLLM assumes short-lived stateless requests. Sessions are long-lived stateful streams with admission control, sticky worker pinning, and explicit quality-profile management. Closer to Triton Inference Server's sequence batcher, but with WM semantics.

---

### 4.2 Frame Scheduler (Layer 6)

**Responsibility.** For every (session, frame) tuple, decide:

- Which worker runs it.
- How many denoising steps to take.
- Whether to use CFG and at what scale.
- Which attention sparsity / cache reuse settings apply.
- Whether to fall back to a more aggressive distillation path.

**This is the scheduler equivalent of vLLM's `EngineCoreScheduler`, redesigned for streams.**

**Inputs.** Active sessions, current queue depths, worker utilization, per-session deadlines, telemetry from the last K frames per session.

**Decision policy (v0.1).** Tabular, per quality profile:

| Profile | Default steps | CFG | Attention | Distillation |
|---------|---------------|-----|-----------|--------------|
| `interactive_360p_4step` | 4 | off | SVG-v2 block sparse | DMD2 1-step fallback if deadline breached |
| `interactive_720p_8step` | 8 | off | SVG-v2 + PAB broadcast | LCM 4-step fallback |
| `cinematic_720p_50step` | 50 | on, 7.0 | Full FlashAttn-3 | none |
| `robot_in_loop_120p_2step` | 2 | off | block-sparse temporal-causal | DMD2 1-step |

**Decision policy (v1.0).** Learned scheduler — a tiny MLP that predicts per-frame budget from session telemetry. Plug-in interface so customers can ship their own policy.

**Output.** A `FrameSpec`:

```cpp
struct FrameSpec {
    SessionId     session;
    FrameId       frame;
    EngineHandle  engine;        // which compiled subgraph
    int           num_steps;
    bool          cfg_enabled;
    float         cfg_scale;
    AttnConfig    attention;
    CachePolicy   cache;
    Deadline      deadline_ns;
};
```

`FrameSpec`s are pushed to per-worker FIFOs. Workers consume and execute.

**Backpressure & quality degradation.** If a worker's queue exceeds `2 * inter_frame_interval`, scheduler degrades the *next* frame's profile (step count first, attention sparsity second, resolution last). All degradations are logged for QoS audit.

---

### 4.3 Engine / Executor / Worker (Layer 5)

**Engine.** Owns compiled subgraphs (`EngineHandle` → AOT artifact + JIT cache). One Engine per process; thread-safe lookup.

**Executor.** Thread that pumps `FrameSpec`s from a Worker's queue, runs the compiled subgraph on the GPU stream, writes outputs.

**Worker.** Owns *one GPU stream*. Encapsulates the CUDA stream, the CUDA graph cache, the kernel JIT cache, the activation arena, and the local Mirage-IR runtime. One Worker per GPU per process (or per GPU partition for MIG).

**Disaggregated stages.** A Worker is specialized per stage:

```
TextEncoder Workers     ──┐
                          │   NIXL fabric (RDMA/IB or NVLink-SHARP)
DiT Workers (largest) ────┼─────────────────────────────────────────► Frame out
                          │
VAE Decoder Workers   ────┘
```

The Engine knows which stages exist and routes intermediate tensors over NIXL between stages. This mirrors vLLM v1's prefill/decode disaggregation but generalized to any number of stages — necessary because DiT (compute-heavy) and VAE (bandwidth-heavy) want different GPUs/precisions.

For single-GPU deployments, all stages collapse onto one Worker.

**CUDA graph capture.** Every compiled subgraph (per shape) gets captured into a CUDA graph during warmup. Eliminates the ~10–20 μs/launch overhead Triton kernels would otherwise add. Eager fallback for first 2 frames, then capture.

**Worker C++ surface (sketch):**

```cpp
class Worker {
public:
    Worker(DeviceId, EngineHandle, const WorkerConfig&);
    Status Submit(FrameSpec spec, LatentRef in, LatentRef* out);
    void   FlushAndWait();
    WorkerStats Stats() const;
private:
    cudaStream_t                  stream_;
    std::unordered_map<ShapeKey,
                       cudaGraphExec_t> graph_cache_;
    KernelJITCache                jit_;
    ActivationArena               arena_;
    MirageRuntime                 mlir_rt_;
};
```

---

### 4.4 PagedLatentCache (Layer 4)

**Responsibility.** Per-session storage for the latent state that the temporal/causal attention attends over. Analogous to vLLM's PagedKVCache, but at frame-tile granularity and with sub-frame partial-recompute semantics.

**Memory layout.**

- The latent tensor for a stream is `[T_max, C, H, W]` where `T_max` is the maximum frame history the model can attend over (e.g., 64 for Cosmos Predict 2.5 rollout mode).
- This tensor is split into **blocks**: each block holds `(B_T × C × H × W)` where `B_T` is the frame-tile block size (default 4 frames). Block size in bytes is typically 0.5–4 MB depending on resolution and dtype.
- A per-session **block table** maps logical frame index → physical block. Identical to vLLM's PagedAttention pattern; the difference is the block payload (frame-tile, not token KV).
- Eviction is **session-aware LRU + locked** for in-flight frames. No cross-session eviction during active frame compute.

**Why frame-tile blocks (not single-frame)?** Most temporal-attention kernels operate over windows of K frames at once. Single-frame blocks would force gather kernels. Tiling at K=4 matches the natural FlashAttention block shape.

**Branching / forking.** Some applications (interactive WMs with rewind/undo) need copy-on-write semantics. Block table allows this trivially: forked sessions share blocks until first write.

**C++ interface:**

```cpp
class PagedLatentCache {
public:
    struct Reservation { /* opaque */ };
    StatusOr<Reservation> Reserve(SessionId, int t_max, ShapeKey);
    Status                Release(Reservation);

    LatentRef Read(Reservation, FrameRange range);     // returns view
    Status    Write(Reservation, FrameId, LatentRef);  // append/update

    Reservation Fork(Reservation src);                  // COW
    CacheStats  Stats() const;
};
```

**Sizing.** A reservation does not allocate `t_max * block_size` upfront. It allocates lazily as frames are written, capped at `t_max`. This means a 60-frame history at 1080p `bf16` (~8 MB/block at K=4) caps at 60/4 × 8 MB = 120 MB per session — affordable for hundreds of concurrent sessions on a single H200.

---

### 4.5 KV cache (cross-attention to text) (Layer 4)

Text-conditioning KV cache lives separately. Tiny — typically <10 MB per session — and immutable for the lifetime of the prompt. Stored in pinned host memory and DMA'd in on session start.

---

### 4.6 Activation arena (Layer 4)

Per-Worker arena allocator for transient activations during a step. Sized at startup based on the compiled subgraph's peak activation footprint (known at AOT-compile time). Single-threaded; no locking. Reset between steps.

Bypass: ops that exceed arena capacity (e.g., extremely long sequence with sequence-parallel disabled) fall back to direct `cudaMalloc` — flagged in telemetry.

---

### 4.7 NIXL transfer fabric (Layer 4)

For multi-stage deployments where TextEncoder, DiT, and VAE live on separate GPUs (or separate hosts), Mirage uses NVIDIA's **NIXL (NVIDIA Inference Xfer Library)** — the same fabric vLLM v1 uses for disaggregated prefill/decode. Same primitives:

- Push tensor from source worker → remote pool.
- Pull tensor from remote pool → destination worker.
- Backed by NVLink-SHARP, InfiniBand (RDMA), or PCIe depending on topology.

On a single-GPU deployment, NIXL is a no-op pass-through.

---

### 4.8 Compiler frontend (Layer 3)

**Pipeline:**

```
PyTorch nn.Module
  │
  │  torch.export()                       (PT2 export API)
  ▼
ExportedProgram (FX graph + state)
  │
  │  Mirage frontend pass (Python)
  │  - StableHLO lowering for compute body
  │  - Pattern matching for diffusion blocks
  │  - Wrap matched regions in Mirage IR ops
  ▼
MLIR Module
  ├── stablehlo dialect (compute primitives)
  └── mirage dialect    (frame_stream_attention, diffusion_step, …)
```

The frontend lives in `mirage/compiler/frontend/`. Per-architecture loaders (`cosmos.py`, `gaia.py`, `oasis.py`) declare the patterns the matcher should recognize and the Mirage ops to emit. Adding a new WM architecture = one file in `mirage/models/<name>.py` + one loader in `mirage/compiler/frontend/<name>.py`.

---

### 4.9 Compiler passes (Layer 3)

In recommended pipeline order:

1. **`mirage-canonicalize`** — fold `cfg_split/combine`, sink `action_inject` into `diffusion_step` regions, hoist constants.
2. **`mirage-fuse-attention`** — pattern-match `frame_stream_attention` candidates; assign per-axis sparsity attribute.
3. **`mirage-step-distill`** — if a `step_distill` region is present, rewrite the inner trajectory into a single denoiser call.
4. **`mirage-cache-bufferize`** — convert SSA `latent_cache_read/write` ops into `memref` ops against the PagedLatentCache.
5. **`mirage-to-linalg`** — lower compute-heavy bodies to Linalg.
6. **`mirage-to-triton-kernels`** — emit calls to Triton kernels for hot paths (attention, fused AdaLN, fused GEMM+activation).
7. **Standard MLIR lowering** (`convert-linalg-to-loops` → `convert-scf-to-cf` → `convert-vector-to-llvm` → backend codegen).

Each pass has a `lit/FileCheck` test under `tests/Transforms/`.

---

### 4.10 Engine cache (Layer 3)

**Disk format.** SQLite index + content-addressed blob store. Key = SHA256 of:

```
(model_id, model_revision, mirage_ir_hash, backend, gpu_arch,
 dtype, resolution, num_frames, num_steps, batch_size, cfg)
```

Value = serialized AOT artifact (kernels, CUDA-graph templates, constants, metadata).

**Hit path:** 90 ms cold load + 5 ms graph instantiation. Miss path: 15–90 s AOT compile. JIT eager fallback while AOT runs in background.

**Sharing.** Engine cache directory is `/var/cache/mirage/engines/` and can be mounted shared across pods in K8s deployments. Cache warmth is the single biggest production lever.

---

### 4.11 Kernel library (Layer 2)

| Kernel | Source / Inspiration | Targets | Status |
|--------|----------------------|---------|--------|
| `flash_attn_v3_fused` | Dao-AILab/FlashAttention | H100/H200/B200 | productize |
| `svg_v2_attn_sparse` | svg-project/Sparse-VideoGen | NVIDIA Hopper+ | productize |
| `pab_attn_broadcast` | NUS-HPC-AI-Lab/VideoSys | Hopper+, AMD | port |
| `fused_adaln_mod` | new | all | write |
| `fp8_gemm_dit` | NVIDIA CUTLASS templates | Hopper+ | adapt |
| `w4a8_smoothquant_mlp` | Q-DiT / DiTAS reference | Hopper+, AMD | write |
| `paged_latent_read/write` | new | all | write |
| `vae_3dconv_tiled` | based on Cosmos open kernels | all | write |
| `gauss_splat_rasterize` | gaussian-splatting (INRIA) | all GPUs | port (for Marble-class WMs) |
| `mc_sjd_drafter` | MC-SJD paper | all | research-track |

All kernels live in `csrc/kernels/`. Triton kernels are the default authoring format (cross-vendor via TritonGPU). CUDA/HIP/Metal are escape hatches for kernels that don't lower well from Triton.

Each kernel has:
- A correctness test (numerical match against PyTorch reference).
- A perf test (microbenchmark, autotuner sweep).
- Coverage in the SASS / kernel-occupancy report (CI artifact).

---

### 4.12 Backends (Layer 1)

Backend interface (C++):

```cpp
class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string  Name() const = 0;
    virtual DeviceCount  NumDevices() const = 0;
    virtual StreamHandle CreateStream(DeviceId) = 0;
    virtual void*        Allocate(DeviceId, size_t) = 0;
    virtual void         Free(DeviceId, void*) = 0;
    virtual Status       Launch(StreamHandle, KernelHandle, const LaunchParams&) = 0;
    virtual Status       CaptureGraph(StreamHandle, GraphHandle*) = 0;
    virtual Status       Synchronize(StreamHandle) = 0;
};
```

Backends shipping in v0.1:

- **`cuda_backend`** — NVIDIA H100/H200/B200/RTX (sm_80+). CUDA 12.x.
- **`triton_backend`** — Triton JIT for portable kernels; works on CUDA and ROCm.

Backends shipping in v1.0:

- **`hip_backend`** — AMD MI300/MI325. ROCm 6.x.
- **`metal_backend`** — Apple Silicon (M3 Ultra+) for development; not a serving target.
- **`hal_iree_backend`** — IREE HAL for everything else (Vulkan, WebGPU, Trainium via SHIM).

---

### 4.13 Public APIs (Layer 7)

**Python API.**

```python
from mirage import Engine, QualityProfile

engine = Engine.from_pretrained(
    "nvidia/Cosmos-Predict2-2B",
    backend="cuda",
    quality=QualityProfile.INTERACTIVE_720P_8STEP,
)

session = engine.open_session(prompt="a humanoid robot picks up a red mug")
for frame in session.stream(action_iter, fps=24):
    yield frame
session.close()
```

**HTTP/WebSocket — OpenAI-compatible.** Mirage exposes a Worlds API analogous to OpenAI's planned video/world endpoints:

- `POST /v1/sessions` — open session.
- `WS   /v1/sessions/{id}/stream` — bidirectional: client sends `Action` frames, server streams `Frame` payloads (raw H.264 or PNG-per-frame).
- `DELETE /v1/sessions/{id}` — close.

**gRPC.** Same surface, with streaming RPCs. Schema in `protos/mirage/v1/`.

**Triton Inference Server backend.** A `mirage_backend.so` plugin that exposes Mirage as a Triton IS model — enables existing Triton deployments to add WM serving without changing infra. Triton handles HTTP/gRPC; Mirage handles WM compute.

---

## 5. Concurrency & threading model

Per-process thread layout:

```
1 × HTTP / gRPC / WS server thread pool        (Layer 7)
1 × Session Manager event loop                 (Layer 6)
1 × Frame Scheduler event loop                 (Layer 6)
N × Worker executors (one per GPU stream)      (Layer 5)
1 × Telemetry flusher                          (Layer 6)
1 × Compiler service (handles AOT misses)      (Layer 3)
1 × NIXL receive loop (if multi-stage)         (Layer 4)
```

All hot-path threads are pinned to CPU cores; the compiler service runs unpinned. Inter-thread comm uses lock-free SPSC queues (`folly::ProducerConsumerQueue`-style). No malloc on the hot path.

---

## 6. Quality-of-service & SLOs

Per-session SLOs are explicit and enforced.

| SLO | Definition | Default |
|-----|------------|---------|
| **TTFF** | time-to-first-frame from session open | < 500 ms (warm engine cache) |
| **IFI p99** | inter-frame interval, 99th percentile | < 1.5 × target_period |
| **Frame drop rate** | frames missing deadline / total frames | < 0.1% |
| **Quality stability** | step count change events per minute | < 2 (scheduler downgrades) |

Telemetry exposes these on `/metrics` (Prometheus). Breaches emit structured events that the scheduler reads back to inform admission control.

---

## 7. Observability

Every layer emits structured telemetry to a central in-process telemetry bus, then exported:

- Prometheus metrics endpoint at `/metrics`.
- OpenTelemetry traces (span per FrameSpec execution).
- Per-session JSON log lines for forensic replay.

Critical metrics (every WM serving operator wants these):

- `mirage_session_count{state}` — active sessions by state.
- `mirage_worker_utilization{worker_id}` — GPU utilization per worker.
- `mirage_frame_latency_seconds{session, frame_phase}` — per-phase timing.
- `mirage_engine_cache_hit_total` / `_miss_total`.
- `mirage_paged_cache_bytes{state}` — used / free / locked.
- `mirage_scheduler_decisions_total{decision}` — degrade events.

---

## 8. Security, isolation, multi-tenancy

- **Process isolation.** One Mirage process serves one tenant by default. Multi-tenant deployments use per-tenant processes behind a router (separate concern; not in v0.1 scope).
- **GPU memory isolation.** PagedLatentCache reservations are per-session; no cross-session reads. Activation arenas are per-worker, not shared.
- **Model integrity.** All loaded weights are SHA256-verified against the model registry.
- **Sandboxing for user-supplied code.** Custom action handlers and custom kernels run only via a vetted plugin API (`mirage.plugin` namespace). No `exec(user_string)`.

---

## 9. Patent posture

See `RESEARCH_NOTES.md §7` for the full patent landscape. Architecture-level decisions to avoid encumbrance:

- **Quantization for v0.1 uses rotation-based smoothing (Q-DiT / DiTAS / SmoothQuant family) — not low-rank residual absorption** (SVDQuant pattern; MIT/NVIDIA filings expected).
- **Patch-parallel diffusion uses PipeFusion's academic Apache-2.0 pattern**, not DistriFusion's displaced-patch pattern (NVIDIA filings likely).
- **Distillation paths default to LCM / DMD2 / TCD / SiD** — open-license, no patent encumbrance. Hyper-SD (likely ByteDance patents) is supported only as a user-provided checkpoint.
- **File a Mirage provisional in Q3 2026** on world-model-specific runtime claims: persistent latent state cache keyed by action, action-conditional step skipping, multi-tenant SLO scheduler for interactive WMs, frame-stream attention with paged latent reuse. These pre-empt the Genie 3 / Adobe / NVIDIA WM-serving filings expected late 2026.

---

## 10. Testing strategy

- **Unit (Python pytest, C++ GoogleTest).** Every public class. Coverage gate: 80% lines.
- **IR (MLIR `lit/FileCheck`).** Every pass. Round-trip tests per op.
- **Kernel.** Numerical equivalence (per-tile RMSE < 1e-3 in bf16) vs PyTorch reference. Perf sweeps land in CI artifact dashboard.
- **End-to-end.** A small zoo (Cosmos Predict 2 2B, Wan-2.2, an Oasis port) under `tests/e2e/`. Quality (VBench, FVD, CLIP-Score) + perf (TTFF, IFI p99, throughput) tracked nightly.
- **Load.** Synthetic interactive workload (24 fps, configurable sessions/GPU). Verifies SLO compliance under contention.
- **Soak.** 48-hour run with churn — measures memory leaks, engine-cache stability, NIXL stability.

CI runs unit + IR + kernel correctness on every PR. Perf + e2e + load + soak on `main` nightly.

---

## 11. Out of scope for v0.1

To keep v0.1 shippable in 4 months, the following are explicitly deferred:

- Multi-tenant routing across processes (separate router product).
- Distributed inference across hosts (single-host multi-GPU only in v0.1; multi-host in v0.5).
- Mirage Kernel (the RL-driven kernel synthesizer — separate product).
- Mirage Studio (the eval and synthetic data harness — separate product).
- Trainium backend (deferred to v1.0).
- Metal as a serving target (Metal only for dev).
- Learned-policy Frame Scheduler (tabular only in v0.1).
- Compute-graph-level CFG-parallel across GPUs (single-GPU CFG only).
- Custom user kernels via plugin API (defer to v0.5).
- WebGPU backend.

---

## 12. Open questions for the architect

These need to be resolved before coding starts. Each has a recommended default; `ROADMAP.md` schedules the decision.

1. **MLIR vendoring strategy.** Vendor LLVM/MLIR as a submodule (IREE pattern) or depend on system install (Triton pattern)? Recommended: vendor + pin a specific LLVM revision. Cost: ~3 GB submodule. Benefit: deterministic builds.
2. **Triton dependency model.** Embed Triton as a library or shell out to `triton` CLI? Recommended: embed, link against `libtriton.a`.
3. **Python build system.** scikit-build-core (modern) vs setuptools+pybind11 (proven). Recommended: scikit-build-core.
4. **PyTorch coupling.** Hard dep on torch? Or torch-free frontend? Recommended: optional torch dep for frontend; runtime is torch-free.
5. **Engine cache on object storage.** Should engine cache support S3 / GCS for cluster deployments in v0.1? Recommended: defer; local FS only in v0.1, S3 in v0.5.
6. **gRPC framing for streaming.** Native gRPC server-streaming vs server-sent events vs WebRTC. Recommended: WebSocket + raw H.264 for interactive; gRPC for batch.
7. **Eval suite hosting.** Vendor WM-Eval-Bench in-tree or as a separate repo? Recommended: separate repo (`mirage-bench`), versioned independently.

---

## 13. Reference comparison table

For each major component, what is the closest existing analog and what differs?

| Mirage component | Closest analog | What differs |
|------------------|----------------|--------------|
| Session Manager | Triton IS sequence batcher | WM quality-profile concept; explicit per-session SLO |
| Frame Scheduler | vLLM v1 EngineCoreScheduler | Frame-step granularity; CFG / step-count as primary levers |
| PagedLatentCache | vLLM PagedAttention | Frame-tile blocks; sub-frame partial recompute; COW forks |
| Engine cache | TensorRT engine plan | Per-shape AOT; SQLite index; multi-backend artifacts |
| Compiler frontend | torch.export + StableHLO | Pattern raises diffusion blocks into Mirage IR |
| Mirage IR | StableHLO / Triton IR | WM-native ops; no LLM bias |
| Worker | vLLM Worker / xDiT process | Sticky session affinity; per-Worker engine cache |
| NIXL fabric | vLLM v1 disagg | Generalized to N stages (TextEnc / DiT / VAE) |
| Backend interface | IREE HAL | Smaller surface; only what Mirage needs |
| Public API | OpenAI / Cosmos Predict API | Session model; interactive bidirectional WS |

---

## 14. What you build first

If you are starting from this document, the first six modules to land in priority order:

1. **CLAUDE.md, README.md, this doc, SPEC_MIRAGE_IR.md, ROADMAP.md, RESEARCH_NOTES.md.** Done.
2. **Repo skeleton + CMake/scikit-build-core build.** Hello-world `mirage.engine.Engine` that loads PyTorch in eager mode.
3. **`csrc/memory/PagedLatentCache`** + Python smoke test. The data structure that the rest of the runtime is built around.
4. **`csrc/scheduler/SessionManager` + `FrameScheduler` (tabular policy).** Wire up a single Worker single GPU.
5. **`csrc/ir/Mirage` MLIR dialect skeleton with 3 ops** (`diffusion_step`, `frame_stream_attention`, `latent_cache_read`). Just the dialect — no lowering yet.
6. **One real model end-to-end (Cosmos Predict 2 2B) via PyTorch eager**, measured against PyTorch reference. **This is the v0.0 milestone — proves the wiring before any optimization.**

After v0.0, optimizations land in the priority order in `ROADMAP.md`.
