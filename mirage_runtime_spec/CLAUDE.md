# CLAUDE.md — Mirage Runtime

Project conventions for Claude Code working in this repository.

## What this project is

Mirage Runtime is an open-source inference engine purpose-built for **world models** — generative systems that predict the next state of an environment given an action (video diffusion, temporal autoregression, action-conditioned generation). It is the world-model equivalent of vLLM: the canonical serving stack that every WM team uses to make their economics work.

The thesis: existing inference stacks (vLLM, TensorRT-LLM, Diffusers) were built for LLM decoding or one-shot diffusion. World models are a different workload — streaming frames at 24fps, dedicated GPU pipeline per user, sub-100ms latency budgets, diffusion-temporal compute that no current stack handles end-to-end. Mirage owns the lowering layer for this workload.

## Stack

- **Core (C++17/20):** scheduler, paged latent cache manager, request lifecycle, CUDA/HIP host code, serving frontend. Mirrors the vLLM and TensorRT-LLM choice of a C++ core for hot paths.
- **Frontend (Python 3.11+):** model registry, weights loaders, Python API for the runtime, benchmark harness, eval suite. Same split as vLLM today and TensorRT-LLM (PyTorch glue).
- **Kernels:** Triton (primary), CUDA (NVIDIA), HIP (AMD), Metal (Apple), MLIR-emitted (cross-vendor). Live in `csrc/kernels/`.
- **IR:** Mirage IR is a custom MLIR dialect — see [SPEC_MIRAGE_IR.md](./SPEC_MIRAGE_IR.md).
- **Build:** CMake for C++, scikit-build-core + pybind11 for Python bindings, Bazel optionally for the MLIR/kernel side.
- **Test:** pytest for Python, GoogleTest for C++, MLIR `FileCheck` for IR transforms.

## Repo layout (target)

```
mirage-runtime/
├── csrc/                          # C++ core
│   ├── scheduler/                 # request scheduler, batch builder
│   ├── memory/                    # paged latent cache, KV manager
│   ├── runtime/                   # engine, executor, worker
│   ├── kernels/                   # Triton / CUDA / HIP kernels
│   ├── ir/                        # Mirage IR (C++ MLIR dialect)
│   │   ├── include/Mirage/IR/
│   │   ├── lib/IR/
│   │   └── lib/Transforms/        # lowering passes
│   └── serving/                   # HTTP/gRPC frontend
├── mirage/                        # Python package
│   ├── __init__.py
│   ├── engine.py                  # primary Python API
│   ├── models/                    # per-architecture loaders (cosmos.py, gaia.py, ...)
│   ├── api/                       # OpenAI-compatible streaming API
│   ├── compiler/                  # frontend to Mirage IR (torch.export → MLIR)
│   ├── benchmarks/                # benchmark harness
│   └── eval/                      # WM-Eval-Bench
├── tests/                         # pytest + GoogleTest + lit/FileCheck
├── examples/                      # end-to-end serve scripts
├── third_party/                   # vendored deps (MLIR is built from LLVM)
├── docs/                          # architecture, design docs
├── CMakeLists.txt
├── pyproject.toml
└── README.md
```

## Commands Claude Code should use

```bash
# Bootstrap
./scripts/setup_dev.sh            # installs LLVM/MLIR, Triton, deps; idempotent

# Build
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C build
pip install -e . --no-build-isolation

# Tests
pytest tests/                     # Python
ninja -C build test               # C++ + lit/FileCheck for IR

# Lint
pre-commit run --all-files        # ruff, clang-format, clang-tidy
mypy mirage/

# Benchmark
python -m mirage.benchmarks.cosmos_predict_2 \
    --model nvidia/Cosmos-Predict2-2B --steps 4 --resolution 720x480

# Serve
python -m mirage.serve --model nvidia/Cosmos-Predict2-2B --port 8000
```

## Code conventions

- **C++:** clang-format (LLVM style), clang-tidy (LLVM checks). No raw `new`/`delete` — `std::unique_ptr` or arena allocators. RAII everywhere. Public headers in `include/Mirage/`.
- **Python:** ruff (line length 100), mypy strict for public APIs, Google-style docstrings.
- **CUDA/Triton:** kernels named `<op>_<dtype>_<arch>` (e.g. `dit_attn_fp8_sm90.cu`). Always include an autotune config.
- **MLIR:** ops use `mirage.` namespace, snake_case names, lowercase op classes, `TableGen` definitions in `csrc/ir/include/Mirage/IR/MirageOps.td`. Every op needs a verifier and a one-line summary.
- **Commits:** Conventional Commits. Squash before merge. PR titles `[component] short imperative subject`.
- **Tests:** every new op needs a unit test (Python or lit); every new kernel needs a numerical equivalence test against PyTorch reference; every scheduler change needs a load-test scenario.

## Boundaries

- **Do not** add new top-level dependencies without an ADR in `docs/adrs/`.
- **Do not** copy code from non-Apache/MIT/BSD licensed projects. We are Apache-2.0.
- **Do not** add NVIDIA-only abstractions to the core. The whole point is cross-vendor — keep NVIDIA-specific things behind `MIRAGE_BACKEND_CUDA` macros and a clean backend interface.
- **Do not** introduce Python in the hot path of the scheduler or memory manager. Those live in C++ for a reason.

## When in doubt

- Read [ARCHITECTURE.md](./ARCHITECTURE.md) first.
- Compare to vLLM (`vllm/v1/`) and TensorRT-LLM as references — but remember they are LLM-shaped, not WM-shaped.
- For the IR layer, IREE and Triton are the best precedents.
- Ask. World models are a new workload regime; many decisions are first-of-kind.

## Project north star

> Beat PyTorch + Diffusers by **3–5×** on Cosmos-Predict 2 and Wan-2.2-class workloads (open benchmark) within 4 months. Match TensorRT on NVIDIA, be the only credible option on AMD/Jetson/Apple/Trainium within 12 months. Ship a stable v1.0 within 18 months.
