# Mirage Runtime

> The inference engine for world models.

Mirage Runtime is an open-source serving stack purpose-built for **world models** — generative systems that predict the next state of an environment given an action. It is to world models what vLLM is to LLMs: the canonical runtime every WM team uses to ship a product instead of a demo.

## Why Mirage exists

World models are the next foundation-model wave. ~$6B flowed into the category in Q1 2026 — AMI's $1B seed, FieldAI's $405M, Wayve's GAIA-2 at 8.4B parameters, NVIDIA Cosmos open-sourced, Google DeepMind Genie 3 at interactive 24 fps. The model layer is solving itself. The serving layer is not.

Existing inference stacks were built for the wrong workload:

| Stack | Built for | What breaks for WMs |
|-------|-----------|---------------------|
| vLLM, SGLang | LLM token decoding | No diffusion-temporal compute; continuous batching assumes short stateless requests; PagedAttention's batching win is small when every step is "prefill" |
| NVIDIA TensorRT-LLM | LLM on NVIDIA only | NVIDIA-locked; LLM-shaped; build-time engines are right but model surface is wrong |
| Hugging Face Diffusers, ComfyUI | One-shot image diffusion | No streaming, no production multi-tenancy, no compiler stack |
| xDiT | Multi-GPU DiT inference | Single-stream parallelism; not a multi-tenant runtime; CUDA-only |
| StreamDiffusionV2 | Interactive image streaming | Single-user image pipeline; no world-model semantics |

Genie 3 burns ~$100 per streaming hour. Odyssey requires a full H200 per concurrent user. Oasis ships 1 H100 per Minecraft player. None of this is sustainable, and none of the existing stacks fix it because none were designed for streaming, diffusion-temporal, action-conditioned compute end-to-end. **Mirage is.**

## What Mirage provides

1. **World-model-native runtime** — streaming frames, paged latent caches, frame-aware scheduling, action-conditioning as a first-class primitive.
2. **Mirage IR** — an MLIR dialect for WM compilation. Op surface includes `frame_stream_attention`, `diffusion_step`, `latent_cache_read/write`, `action_inject`, `video_tokenize/detokenize`, `cfg_split/combine`, `step_distill`. Lowers to Triton, CUDA, ROCm, MLIR/IREE for cross-vendor codegen.
3. **Kernel library** — FlashAttention-3, Sparse VideoGen v2, PAB attention broadcast, fused AdaLN, FP8 linear projections (Hopper TensorCores), W4A8 MLPs via rotation-based quantization, 3D-conv VAE kernels.
4. **Distillation-aware scheduler** — auto-detects LCM / DMD2 / TCD / AnimateLCM / Hyper-SD checkpoints, swaps solver, exposes 1/2/4/8-step paths with quality-tuned defaults.
5. **Multi-target backends** — NVIDIA H100/H200/B200, AMD MI300, Apple Silicon, Qualcomm Snapdragon AI, NVIDIA Jetson Thor, AWS Trainium 2.
6. **Streaming-first API** — frame-level interface, action-conditioning hook, sim-to-real bridge for robotics, OpenAI-compatible streaming HTTP/gRPC.

## Performance targets

| Workload | Today (PyTorch + Diffusers, H200) | Mirage v0.1 target | Mirage v1.0 target |
|----------|------------------------------------|--------------------|---------------------|
| Cosmos Predict 2, 2B, 5s @ 720p | ~32 s/clip | ≤10 s/clip (3.2×) | ≤6 s/clip (5×) |
| Cosmos Predict 2, 14B, 5s @ 720p | ~95 s/clip | ≤32 s/clip (3×) | ≤18 s/clip (5×) |
| Wan-2.2, 5s @ 720p | ~40 s/clip | ≤12 s/clip (3.3×) | ≤7 s/clip (5.7×) |
| Interactive WM (Oasis-class), 360p | 20 fps @ 1 H100/user | 30 fps @ 1 H100/user, 2× concurrent | 60 fps @ 1 H100, 4× concurrent |
| GAIA-2, multi-view, 5s | ~3 minutes | ≤45 s | ≤25 s |

Public benchmark methodology in [`docs/EVAL.md`](./docs/EVAL.md) (to write).

## Architecture (one diagram)

```
┌──────────────────────────────────────────────────────────────────┐
│  Python API · OpenAI-compatible HTTP/gRPC streaming · Triton-IS  │
├──────────────────────────────────────────────────────────────────┤
│  Frame Scheduler  │  Session Manager  │  Eval / Telemetry        │
├──────────────────────────────────────────────────────────────────┤
│        Engine (C++)  ─  Executor  ─  Worker pool                 │
├──────────────────────────────────────────────────────────────────┤
│  PagedLatentCache  │  KV Cache  │  Activation Memory  │  NIXL    │
├──────────────────────────────────────────────────────────────────┤
│  Mirage IR (MLIR)  →  Linalg / Triton  →  Kernels                │
├──────────────────────────────────────────────────────────────────┤
│  Backends: CUDA · HIP · Metal · TritonGPU · IREE/HAL · CPU       │
└──────────────────────────────────────────────────────────────────┘
```

Full architecture: [`ARCHITECTURE.md`](./ARCHITECTURE.md).
MLIR dialect: [`SPEC_MIRAGE_IR.md`](./SPEC_MIRAGE_IR.md).
Research foundations: [`RESEARCH_NOTES.md`](./RESEARCH_NOTES.md).
Implementation roadmap: [`ROADMAP.md`](./ROADMAP.md).

## Quickstart (target state, v0.1)

```bash
pip install mirage-runtime
python -c "
from mirage import Engine
engine = Engine.from_pretrained('nvidia/Cosmos-Predict2-2B')
for frame in engine.stream(prompt='a humanoid robot picks up a red mug', fps=24):
    save(frame)
"
```

Serve as an OpenAI-compatible endpoint:

```bash
mirage serve --model nvidia/Cosmos-Predict2-2B --port 8000
curl -N http://localhost:8000/v1/worlds/stream \
  -d '{"prompt": "...", "action_stream": "ws://..."}'
```

## License

Apache-2.0. No GPL or restrictive licenses in the core. Reference checkpoints follow their upstream license (Cosmos License, etc.); checkpoint distribution is not part of Mirage Runtime itself.

## Status

Pre-alpha. v0.1 target: month 4. v1.0 target: month 18.
See [`ROADMAP.md`](./ROADMAP.md) for the sprint plan.

## Maintainers

- Mitesh Shah (CTO, Mirage) — engineering, compiler architecture
- Dev Gandhi (CEO, Mirage) — strategy, partnerships

Contributing guide: `CONTRIBUTING.md` (to write).
