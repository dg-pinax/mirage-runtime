# Mirage Runtime — Implementation Roadmap

> Sprint-level breakdown of how to take this spec from zero to v1.0. Designed for Claude Code to pick up one task at a time.
>
> **Cadence:** 2-week sprints. Sprint count = ~36 over 18 months. v0.1 milestone at sprint 8 (month 4). v0.5 at sprint 18 (month 9). v1.0 at sprint 36 (month 18).
>
> **Owners:** assume the founding team of `ARCHITECTURE.md` §14: 2 senior compiler engineers (one Mirage IR lead, one kernel lead), 1 senior systems engineer (scheduler/memory/serving), 1 ML engineer (model integrations), 1 DevRel engineer.

---

## How to use this with Claude Code

Each sprint contains 1–6 tasks. Each task is sized to a single Claude Code session (~1–4 hours of focused work). Tasks are written as:

```
TASK-<sprint>.<n> [owner] — <one-line subject>
  Goal: …
  Deliverables: …
  Tests: …
  Acceptance: …
  Dependencies: …
```

Claude Code workflow: open `ROADMAP.md`, find the next un-checked TASK that has its dependencies met, paste it into a prompt, work through it, mark it done.

Mark a task done in this file by replacing `[ ]` with `[x]`.

---

## Milestone overview

| Milestone | Sprint | Month | What ships |
|-----------|--------|-------|------------|
| **v0.0 — alive** | S2 | M1 | Cosmos Predict 2 2B runs end-to-end via eager PyTorch through Mirage's scheduler. No optimization. |
| **v0.0.1 — paged latent cache** | S3 | M1.5 | Multi-session paged cache works; two sessions concurrent without leaks. |
| **v0.0.2 — Mirage IR skeleton** | S5 | M2.5 | Dialect registered, 3 ops, round-trip works. No lowering yet. |
| **v0.0.3 — first real kernel win** | S7 | M3.5 | FlashAttn-3 + fused AdaLN. 1.5× over PyTorch on Cosmos 2B. |
| **v0.1 — public alpha** | S8 | M4 | All v0.1 features in `ARCHITECTURE.md §11` "out of scope" minus. 3× over PyTorch on Cosmos 2B. **Blog + OSS launch.** |
| **v0.2** | S10 | M5 | SVG-v2 attention + PAB feature caching. 4× over PyTorch. |
| **v0.3** | S12 | M6 | DMD2 + LCM distillation lowering. Wan-2.2 working. Multi-target (CUDA + Triton). |
| **v0.4** | S14 | M7 | NIXL multi-stage disagg. Interactive session SLO enforcement. |
| **v0.5 — beta** | S18 | M9 | AMD MI300 backend (HIP). W4A8 quantization. First paid customer deploy. |
| **v0.7** | S24 | M12 | Apple Silicon + Jetson Thor backends. 3 paid customers live. |
| **v0.9** | S30 | M15 | Trainium backend (via IREE HAL). Production hardening. Series A milestone. |
| **v1.0 — GA** | S36 | M18 | 5+ paying customers, multi-vendor, full SLO compliance, public benchmark suite. |

---

## Sprint 0 (week -2 to 0): Boot

Before any code lands.

- [ ] **TASK-0.1** [founders] Form Delaware C-corp. File for Mirage trademark.
- [ ] **TASK-0.2** [founders] Create `mirage-runtime` GitHub repo, Apache-2.0.
- [ ] **TASK-0.3** [founders] Drop CLAUDE.md, README.md, ARCHITECTURE.md, SPEC_MIRAGE_IR.md, RESEARCH_NOTES.md, this ROADMAP.md into repo.
- [ ] **TASK-0.4** [systems] Stand up CI (GitHub Actions): A10 GPU runner from Lambda or RunPod. Hello-world job: build LLVM/MLIR, build Triton, run trivial pytest.
- [ ] **TASK-0.5** [founders] Hire founding team (2 compiler, 1 systems, 1 ML, 1 DevRel). 6-week parallel process.

---

## Sprint 1 (M0–M0.5): Repo skeleton and the alive-loop

**Goal:** something that says "hello" and runs a PyTorch model under our scheduler.

- [ ] **TASK-1.1** [systems] Create directory structure per `CLAUDE.md` "Repo layout".
- [ ] **TASK-1.2** [systems] Set up CMake + scikit-build-core build (`pip install -e .` produces a wheel; `import mirage` works).
- [ ] **TASK-1.3** [systems] `csrc/runtime/Engine.{h,cc}` — minimal C++ Engine class with `Submit(callable)` that runs on a thread pool. Python binding via pybind11. Hello-world test: submit a Python lambda, see it run.
- [ ] **TASK-1.4** [ML] `mirage/models/cosmos.py` — PyTorch loader for nvidia/Cosmos-Predict2-2B. Returns a `MirageModel` wrapper that exposes `.forward_step(latent, t, **conds)`. Test: load weights, run one forward, compare to HF Diffusers reference (allclose 1e-3 bf16).
- [ ] **TASK-1.5** [ML] `mirage/engine.py` — Python `Engine.from_pretrained(model_id)` that wraps the C++ Engine + the Python model. `engine.run(prompt, **kwargs)` returns a tensor.
- [ ] **TASK-1.6** [DevRel] `examples/01_hello_cosmos.py` runs end-to-end. Document timing baseline.

**Sprint exit criteria:** `python examples/01_hello_cosmos.py` produces a frame from Cosmos Predict 2 2B in ≤60 s on H100. Wall-clock noted as v0.0 baseline.

---

## Sprint 2 (M0.5–M1): Session Manager + Frame Scheduler v0

- [ ] **TASK-2.1** [systems] `csrc/scheduler/SessionManager.{h,cc}` per ARCHITECTURE §4.1. Sharded hash map. Public API: Create / Close / Lookup / Subscribe.
- [ ] **TASK-2.2** [systems] `csrc/scheduler/FrameScheduler.{h,cc}` per ARCHITECTURE §4.2 (tabular policy only). `FrameSpec` struct emitted to per-worker FIFOs.
- [ ] **TASK-2.3** [systems] `csrc/runtime/Worker.{h,cc}` per ARCHITECTURE §4.3 (single-stream, no CUDA graphs yet, no engine cache).
- [ ] **TASK-2.4** [systems] Wire it together: `Engine` now creates 1 Worker per GPU, accepts sessions from the SessionManager, runs FrameScheduler decisions.
- [ ] **TASK-2.5** [systems] **v0.0 e2e test:** open 1 session, drive 30 frames, no race conditions under TSan.
- [ ] **TASK-2.6** [ML] Document the per-frame timing breakdown (text encode / DiT / VAE) — this is the baseline every later optimization gets measured against.

**Exit:** v0.0 — single session, single GPU, end-to-end working. Wall-clock = baseline.

---

## Sprint 3 (M1–M1.5): PagedLatentCache

- [ ] **TASK-3.1** [systems] `csrc/memory/PagedLatentCache.{h,cc}` per ARCHITECTURE §4.4. Block table, reservation, lazy allocation, release, fork (COW).
- [ ] **TASK-3.2** [systems] GoogleTest suite: alloc / free / fork / OOM / concurrent-reservations.
- [ ] **TASK-3.3** [systems] Python smoke test: 4 concurrent sessions, 60 frames each, no leaks (compare to a baseline `cudaMalloc` count).
- [ ] **TASK-3.4** [systems] Plug PagedLatentCache into Worker; replace per-frame `cudaMalloc` of the temporal-attention KV.
- [ ] **TASK-3.5** [systems] Telemetry: `mirage_paged_cache_bytes{state}` Prometheus metric.

**Exit:** v0.0.1 — 4 concurrent sessions on 1 H100 sustained for 60 s without OOM.

---

## Sprint 4 (M1.5–M2): Mirage IR — dialect skeleton

- [ ] **TASK-4.1** [compiler-lead] `csrc/ir/include/Mirage/IR/MirageDialect.td` + `.cc` — dialect registration per `SPEC_MIRAGE_IR §2`.
- [ ] **TASK-4.2** [compiler-lead] First three ops: `diffusion_step`, `frame_stream_attention`, `latent_cache_read`. Verifiers. Parsers via `assemblyFormat`.
- [ ] **TASK-4.3** [compiler-lead] `tests/IR/*.mlir` — lit/FileCheck round-trip tests for the three ops.
- [ ] **TASK-4.4** [compiler-lead] `mirage-opt` CLI tool (`csrc/tools/mirage-opt.cc`) — wraps `mlir-opt` with the Mirage dialect loaded.
- [ ] **TASK-4.5** [compiler-lead] Document the dialect skeleton in `docs/dialects/mirage.md`.

**Exit:** v0.0.2 — `mirage-opt input.mlir -o output.mlir` round-trips the three ops cleanly.

---

## Sprint 5 (M2–M2.5): Mirage IR — full op surface + canonicalizers

- [ ] **TASK-5.1** [compiler-lead] Remaining ops: `latent_cache_write`, `action_inject`, `video_tokenize`, `video_detokenize`, `cfg_split`, `cfg_combine`, `step_distill`.
- [ ] **TASK-5.2** [compiler-lead] Canonicalizers: `cfg_combine(cfg_split(x))` when scale=0 folds; consecutive `cache_read/write` to same frame folds.
- [ ] **TASK-5.3** [compiler-lead] `MirageSchedulableOpInterface` per SPEC §6.
- [ ] **TASK-5.4** [compiler-lead] Full op suite has lit tests.
- [ ] **TASK-5.5** [compiler-lead] ADR-001 in `docs/adrs/`: encoding-attribute vs custom-type, capture decision.

**Exit:** v0.0.2.1 — all 9 v0.1 ops verified, canonicalized, documented.

---

## Sprint 6 (M2.5–M3): Compiler frontend — PyTorch → Mirage IR

- [ ] **TASK-6.1** [ML] `mirage/compiler/frontend/torch_export.py` — `torch.export()` of Cosmos Predict 2 2B forward step.
- [ ] **TASK-6.2** [compiler-lead] `mirage/compiler/frontend/cosmos.py` — pattern matchers that lift Cosmos attention blocks into `mirage.frame_stream_attention`, AdaLN into `mirage.action_inject{mode=AdaLN}`, the denoiser body into `mirage.diffusion_step`.
- [ ] **TASK-6.3** [compiler-lead] StableHLO lowering for the compute body (`torch_xla` or `torch-mlir` path).
- [ ] **TASK-6.4** [compiler-lead] `mirage-opt --print-after-frontend` on a Cosmos forward produces clean Mirage-IR-on-StableHLO mixed module. Snapshot it as a regression test.

**Exit:** real model lowers to real Mirage IR.

---

## Sprint 7 (M3–M3.5): First kernel win

- [ ] **TASK-7.1** [kernel-lead] `csrc/kernels/flash_attn_v3_fused.cu` — wrap FA-3 reference; expose via `mirage_kernel_flash_attn_v3_bf16_sm90`. Numerical test vs PyTorch ref.
- [ ] **TASK-7.2** [kernel-lead] `csrc/kernels/fused_adaln_mod.cu` — single Triton kernel for LN + (γ,β,α) modulation, autotuned. Numerical test.
- [ ] **TASK-7.3** [compiler-lead] `mirage-to-triton-kernels` pass with two rewrites: `frame_stream_attention{sparsity=Full}` → FA-3 call; `action_inject{mode=AdaLN}` → fused AdaLN call.
- [ ] **TASK-7.4** [systems] Engine cache v0: in-memory keyed dict; no SQLite yet. Just lets us skip recompile within a process.
- [ ] **TASK-7.5** [ML] Benchmark: Cosmos Predict 2 2B, 5 s @ 720p — measure vs PyTorch reference. **Target: ≥1.5×.**

**Exit:** v0.0.3 — 1.5× over PyTorch on Cosmos 2B. Single GPU. Single session.

---

## Sprint 8 (M3.5–M4): v0.1 PUBLIC ALPHA

Hardening + multi-session perf + the launch artifacts.

- [ ] **TASK-8.1** [systems] CUDA graph capture in Worker per ARCHITECTURE §4.3. Eager fallback for first 2 frames.
- [ ] **TASK-8.2** [systems] Engine cache v1: SQLite-backed disk cache per ARCHITECTURE §4.10. Content-addressed blobs.
- [ ] **TASK-8.3** [systems] Telemetry: full Prometheus surface per ARCHITECTURE §7.
- [ ] **TASK-8.4** [DevRel] HTTP/WebSocket API per ARCHITECTURE §4.13. OpenAI-compatible `/v1/sessions` + WS stream.
- [ ] **TASK-8.5** [ML] Benchmark sweep: Cosmos 2B + Cosmos 14B + Wan-2.2. **Target: ≥3× on 2B / Wan; ≥2.5× on 14B.**
- [ ] **TASK-8.6** [DevRel] Public benchmark blog post + repo announcement. arXiv tech report draft.
- [ ] **TASK-8.7** [DevRel] PyPI release `mirage-runtime 0.1.0`. Conda-forge as stretch.
- [ ] **TASK-8.8** [founders] Submit to HN, post on X, talk to TechCrunch / The Information.

**Exit:** **v0.1 ships. Public.** Three numbers in the blog: TTFF, throughput, $/streaming-hour vs PyTorch baseline.

---

## Sprint 9–10 (M4–M5): v0.2 — attention sparsity + feature caching

- [ ] **TASK-9.1** [kernel-lead] Port SVG-v2 kernel. `csrc/kernels/svg_v2_attn_sparse.cu`. Numerical test against reference repo.
- [ ] **TASK-9.2** [compiler-lead] `mirage-fuse-attention` pass selects sparsity attribute based on session quality profile.
- [ ] **TASK-9.3** [kernel-lead] `csrc/kernels/pab_attn_broadcast.cu` — PAB-pattern cache+reuse kernel.
- [ ] **TASK-9.4** [compiler-lead] PAB lowering: `frame_stream_attention{sparsity=PAB}` emits either the underlying attention or a cached-output read depending on the broadcast cadence (encoded as op attribute).
- [ ] **TASK-9.5** [ML] Re-run benchmark sweep. **Target: ≥4× on 2B/Wan/14B over PyTorch.**
- [ ] **TASK-9.6** [DevRel] Public benchmark update.

**Exit:** v0.2 — 4× ceiling reached.

---

## Sprint 11–12 (M5–M6): v0.3 — Distillation + Wan-2.2 + multi-target

- [ ] **TASK-11.1** [compiler-lead] `mirage-step-distill` pass: pattern-match `step_distill` region, rewrite to `student_steps`-count `diffusion_step` ops using the kind-specific schedule transform.
- [ ] **TASK-11.2** [ML] Loader for DMD2 / LCM / TCD distilled checkpoints. `Engine.from_pretrained` auto-detects.
- [ ] **TASK-11.3** [ML] Wan-2.2 model integration: `mirage/models/wan.py`, frontend matcher `mirage/compiler/frontend/wan.py`. End-to-end test.
- [ ] **TASK-11.4** [systems] Triton backend hardening: same Mirage IR compiles on a Triton-only path (AMD-ready). Numerical equivalence.
- [ ] **TASK-11.5** [DevRel] "Adding a Model" tutorial in `docs/`. Goal: a new architecture should be 2 days of work.

**Exit:** v0.3 — Cosmos + Wan + distilled variants all working.

---

## Sprint 13–14 (M6–M7): v0.4 — NIXL multi-stage + SLO enforcement

- [ ] **TASK-13.1** [systems] NIXL integration. Two Workers (DiT + VAE), each on own GPU, latents flow over NIXL.
- [ ] **TASK-13.2** [systems] Disaggregation config in `Engine.from_pretrained(... stages={DiT: 'gpu:0', VAE: 'gpu:1'})`.
- [ ] **TASK-13.3** [systems] FrameScheduler degradation logic: real backpressure handling with quality-profile downgrade.
- [ ] **TASK-13.4** [systems] Telemetry on degradation events; SLO breach alerts.
- [ ] **TASK-13.5** [ML] Load test: 8 concurrent interactive sessions, 24fps, 360p, on 2× H100. SLO compliance verified.

**Exit:** v0.4 — production-grade multi-tenant interactive workloads.

---

## Sprint 15–18 (M7–M9): v0.5 — AMD + quantization + first paid customer

- [ ] **TASK-15.1** [kernel-lead] HIP backend. Port FA-3 → Composable Kernel / AITER variant for MI300. Port SVG-v2.
- [ ] **TASK-15.2** [compiler-lead] Backend interface clean-up. `cuda_backend` and `hip_backend` switch via env var.
- [ ] **TASK-15.3** [kernel-lead] W4A8 quantization path per `RESEARCH_NOTES §5.2`. Q-DiT / DiTAS pattern only — *avoid SVDQuant low-rank pattern.* Custom INT4 + FP8 activation kernel.
- [ ] **TASK-15.4** [ML] Quantization calibration tooling: `mirage quantize <model> --target w4a8`.
- [ ] **TASK-15.5** [systems] On-prem deployment guide. Helm chart for K8s.
- [ ] **TASK-15.6** [founders] Close first paid customer ($500–800K ACV). Production deployment behind their infra.
- [ ] **TASK-15.7** [DevRel] Public benchmark on MI300 — be the only credible non-NVIDIA WM runtime.

**Exit:** v0.5 — AMD live, W4A8 live, first customer in production.

---

## Sprint 19–24 (M9–M12): v0.7 — Apple Silicon + Jetson Thor + 3 customers

- [ ] **TASK-19.1** [kernel-lead] Metal backend (dev only, not serving). Triton-Metal path.
- [ ] **TASK-19.2** [kernel-lead] Jetson Thor (sm_101) backend. Re-tune FA-3 + SVG-v2 for Thor's TensorCore variant.
- [ ] **TASK-19.3** [ML] Cosmos Predict 2 2B FP8 on Jetson Thor — benchmark in-vehicle / on-robot.
- [ ] **TASK-19.4** [founders] Close customers 2 and 3.
- [ ] **TASK-19.5** [systems] Hardening: 48-hour soak tests pass clean. Memory budgets enforced.
- [ ] **TASK-19.6** [systems] Multi-host deployment (sharded across nodes). gRPC RDMA.

**Exit:** v0.7 — runs on every relevant target. 3 paying customers.

---

## Sprint 25–30 (M12–M15): v0.9 — Trainium + Series A hardening

- [ ] **TASK-25.1** [compiler-lead] IREE HAL integration. Lower Mirage IR → IREE HAL for non-vendor-specific targets.
- [ ] **TASK-25.2** [compiler-lead] Trainium 2 (Inf2/Trn2) backend via IREE HAL + AWS SHIM.
- [ ] **TASK-25.3** [systems] Engine cache: object-storage backend (S3/GCS). Per-cluster shared cache.
- [ ] **TASK-25.4** [ML] Eval harness publication: WM-Eval-Bench v1. Open standard.
- [ ] **TASK-25.5** [systems] Reliability: chaos testing, fault tolerance, graceful degradation.
- [ ] **TASK-25.6** [founders] Series A close.

**Exit:** v0.9 — production-grade across 4 silicon families. Series A done.

---

## Sprint 31–36 (M15–M18): v1.0 — GA

- [ ] **TASK-31.1** [compiler-lead] PJRT shim so JAX-built WMs run on Mirage.
- [ ] **TASK-31.2** [systems] Plugin API stabilized: custom kernels, custom action handlers, custom scheduler policies all via `mirage.plugin`.
- [ ] **TASK-31.3** [ML] Learned Frame Scheduler (per ARCHITECTURE §4.2 v1.0 mode). Tiny MLP policy.
- [ ] **TASK-31.4** [DevRel] Conference moments: MLSys, NeurIPS, CVPR. Mitesh keynote.
- [ ] **TASK-31.5** [founders] 5+ paying customers in production. $3M+ ARR.
- [ ] **TASK-31.6** [founders] File 5 patent provisionals per `RESEARCH_NOTES §7`.
- [ ] **TASK-31.7** [DevRel] v1.0 launch — blog, paper, podcast tour.

**Exit:** **v1.0 GA.**

---

## Sprint-orthogonal threads

These run continuously, not gated to a sprint.

### Eval & benchmark
- Nightly benchmark dashboard. PR-blocking on perf regression >5%.
- WM-Eval-Bench (open standard, separate repo `mirage-bench`).
- Reference checkpoints zoo for benchmarks.

### Documentation
- Per-public-symbol docstrings.
- `docs/` site (MkDocs Material).
- Adding-a-model tutorial; adding-a-kernel tutorial; adding-a-backend tutorial.

### Community
- Discord for users.
- Weekly office hours from sprint 8.
- Quarterly contributor summit from sprint 18.

### Security
- Weekly `cargo audit` / `pip audit` / supply-chain scan in CI.
- SBOM published with each release.

---

## Risks & contingencies

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| MLIR/LLVM API churn | Medium | Medium | Pin LLVM revision; bump quarterly with dedicated sprint slack. |
| FlashAttention-3 changes | Low | Low | Vendor a known-good revision. |
| Cosmos Predict 2.5 breaks Mirage IR pattern matcher | Medium | Low | Frontend is one file per arch; rewrite cost ≤ 1 sprint. |
| Customer-facing perf claims don't hold | Medium | High | Always cite full (model, res, frames, steps, GPU). Nightly perf gates. |
| AMD MI300 kernel parity slips | High | Medium | Start HIP port in sprint 11, not 15. |
| NVIDIA bundles a WM runtime into TensorRT | Medium | High | Open-source moat + cross-vendor positioning. Customers diversifying off NVIDIA cannot use TRT. |
| Compiler-engineer hiring slips | Medium | High | Mitesh's network is the mitigation. Backup: contractors via Bytetech / Onehouse alumni. |
| Patent dispute around DiT serving | Low | High | Patent posture in `RESEARCH_NOTES §7`. File Q3 2026. |

---

## "If we had to ship v0.1 in 8 weeks instead of 16"

The crash-schedule path:

1. **Skip Mirage IR for v0.1.** Implement scheduler + paged cache + kernel patches at the PyTorch level (monkey-patch torch.nn.functional.scaled_dot_product_attention). 3× perf still hits because kernels do the work.
2. **Skip CUDA graphs.** ~15% slower but 1 sprint saved.
3. **Skip engine cache disk persistence.** In-memory only.
4. **Skip OpenAI-compatible API surface.** Python-only.

This gets you a working 3× perf demo at month 2.5. But the moat (Mirage IR, multi-backend, multi-tenancy) lives in the deferred work, and shipping without it is shipping a perf patch — not a category-defining product. **Recommendation: take the 16 weeks.**

---

## Definition of done (per task)

For Claude Code or any engineer:

1. Code compiles cleanly (no new warnings under `-Werror`).
2. New unit tests pass; existing tests pass.
3. Code formatted (`pre-commit run --all-files` clean).
4. Public APIs documented.
5. Perf-sensitive changes have a microbenchmark.
6. PR description references the TASK-X.Y identifier.
7. Code review by one other engineer.

---

## Open questions deferred to sprint planning

Each of these is in `ARCHITECTURE §12` or `SPEC_MIRAGE_IR §10`. Each has a default; revisit when the relevant sprint starts.

- LLVM vendoring strategy (decide before sprint 4).
- Triton embed vs shell-out (decide before sprint 4).
- Engine cache S3 backend (defer to sprint 25).
- gRPC vs WS for streaming (decide before sprint 8).
- Eval harness in-tree vs separate repo (decide before sprint 25).

---

## What "done" looks like at each milestone

**v0.1 (M4).** Blog post titled "Mirage Runtime: 3× faster world-model serving than PyTorch + Diffusers, open-source today." A reproducible benchmark anyone can run. A working `pip install mirage-runtime`. ≥1 GitHub star from someone at NVIDIA or DeepMind in the first week.

**v0.5 (M9).** First paying customer in production. AMD MI300 reference benchmark. Public WM-Eval-Bench results.

**v1.0 (M18).** 5+ paying customers, $3M+ ARR. Conference keynote. Patent provisionals filed. Series A closed at $120–200M post. Mirage Runtime is *the* WM serving stack for non-NVIDIA targets and a credible alternative on NVIDIA.

---

## Final word

This roadmap is aggressive but achievable with the founding team profile in `ARCHITECTURE §14`. The non-negotiable: **v0.1 in 4 months with a published 3× benchmark.** Everything after that is execution risk; that benchmark is existence risk. Optimize every sprint for landing it.
