# Mirage Runtime — Research Notes

> Consolidated findings that informed every decision in `ARCHITECTURE.md` and `SPEC_MIRAGE_IR.md`. Cite this document when an architectural choice needs justification.
>
> **Last refreshed:** May 2026.
>
> **How to read this:** each section ends with a "What this means for Mirage" call-out. If you only have 20 minutes, read those.

---

## §1 — LLM serving stacks: what transfers, what breaks

### 1.1 vLLM (Apache-2.0)

**PagedAttention** partitions KV cache into fixed-size blocks (default 16 tokens), maps logical → physical blocks via a per-request block table. Internal fragmentation bounded by block size; external fragmentation eliminated. Custom CUDA kernel pays ~20–26% per-kernel overhead but recovers 2–4× throughput from larger batches. Block size 16 chosen by ablation: larger blocks improve kernel parallelism, smaller blocks reduce fragmentation. ([paged_attention design](https://docs.vllm.ai/en/stable/design/paged_attention/); [arXiv 2309.06180](https://arxiv.org/pdf/2309.06180))

**Continuous batching.** Central scheduler runs the model in a loop, admits new requests, evicts finished ones, reshapes the batch every iteration. Prefill (compute-bound) and decode (memory-bound) interleaved. ([Aleksa Gordić: Inside vLLM](https://www.aleksagordic.com/blog/vllm))

**Chunked prefill.** Long prompts split into N-token chunks; between chunks the scheduler interleaves decodes from other requests. Tunable via `max_num_batched_tokens`. ([Audrey Wang on scheduling](https://audreywongkg.medium.com/understanding-vllm-scheduling-token-budgets-chunked-prefill-and-policies-2c879e3980e3))

**Disaggregated prefill/decode (P/D split).** v0.6+, hardened in v1. Two vLLM instances connected by a KV-transfer connector (NIXL, LMCache, shared memory). Production at Meta, LinkedIn, Mistral, HF. ([disagg_prefill docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/); [LMCache blog](https://blog.lmcache.ai/en/2025/04/29/bringing-state-of-the-art-pd-speed-to-vllm-v1-with-lmcache/))

**Speculative decoding.** Pluggable: n-gram, draft model, EAGLE-3, Medusa, MTP, PARD, MLP. EAGLE-3 acceptance 0.74 / 2.15× on Llama-3.1-8B. ([speculative_decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/))

**Quantization.** AWQ, GPTQ (ExLlamaV2/Marlin/Machete), FP8 (E4M3/E5M2), experimental GGUF; INT4/INT8 via `llm-compressor`. KV-cache FP8 supported, INT8 not. ([quantization docs](https://docs.vllm.ai/en/latest/features/quantization/))

**Stack split.** Python core + C++/CUDA kernels in `csrc/` + Rust router (`vllm-project/router`). No full Rust rewrite. ([V1 alpha blog](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html))

**Repo conventions.** New models land in `vllm/model_executor/models/` as a single file modeled after a similar arch (Llama, Mistral). Every module takes a `prefix` ctor arg so attention layers register uniquely. Kernels in `csrc/`. Schedulers in `vllm/v1/core/`. ([Adding a model](https://docs.vllm.ai/en/v0.6.5/models/adding_model.html))

### 1.2 SGLang

**RadixAttention.** Radix trie of token sequences keyed to physical KV blocks. After a request finishes, its KV is *retained*; new requests reuse matching prefixes. LRU + cache-aware scheduler that orders incoming requests for hit rate. Reports 6.4× throughput on prefix-heavy; 50–99% hit rate. ([RadixAttention](https://sgl-project-sglang-93.mintlify.app/concepts/radix-attention); [LMSYS blog](https://www.lmsys.org/blog/2024-01-17-sglang/); [arXiv 2312.07104](https://arxiv.org/abs/2312.07104))

**Compressed FSM.** Grammar (regex/JSON/EBNF) compiled to FSM, adjacent singular-transition edges merged so the runtime emits several tokens per forward pass. Default backend XGrammar. ~3× faster than vLLM on constrained decoding. ([structured outputs](https://docs.sglang.ai/advanced_features/structured_outputs.html))

**Scheduler difference vs vLLM.** vLLM centralized, request-prioritized; SGLang cache-aware, *reorders for radix-tree hits*. Recent benchmarks attribute SGLang's edge less to kernels (mostly shared now) and more to vLLM's Python-loop orchestration overhead. ([Yotta comparison](https://www.yottalabs.ai/post/vllm-vs-sglang-which-inference-engine-should-you-use-in-2026))

### 1.3 NVIDIA TensorRT-LLM

**Plugin-based fusion.** Custom GPU kernels wrapped as TRT graph nodes (`cpp/tensorrt_llm/plugins/`). Fusion combines LayerNorm + GEMM + bias + activation into single kernels. Paged context FMHA required for in-flight batching. ([TRT-LLM concepts](https://nvidia.github.io/TensorRT-LLM/architecture/core-concepts.html))

**In-flight batching.** NVIDIA's continuous-batching equivalent. Context and generation phases coexist in one batch. Requires paged KV. ([encoder-decoder IFB](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-now-accelerates-encoder-decoder-models-with-in-flight-batching/))

**FP8/FP4.** FP8 on Hopper (SM90)+; NVFP4 on Blackwell (B200/B300/GB200/GB300, SM100+). FP8 on SM120 (RTX 50). Weights can load as FP4 native on B200. ([release notes](https://nvidia.github.io/TensorRT-LLM/release-notes.html); [Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer))

**Speculative decoding.** EAGLE / EAGLE-3, MTP, older Medusa. Active work on one-model spec-decode, CUDA-graph warmup. ([spec-decode docs](https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html))

**Build-time engine compilation.** Defining tradeoff. Model compiled to optimized CUDA-kernel graph for *specific* GPU + max batch + max seq length — ~15–30 min build, reloads ~90 s. ~30% throughput win and lower p95 vs vLLM at matched batch. Costs: every model/GPU/precision recompiles. ([Spheron benchmark](https://www.spheron.network/blog/vllm-vs-tensorrt-llm-vs-sglang-benchmarks/); [build flags](https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/useful-build-time-flags.html); [Baseten engine builder](https://www.baseten.co/blog/automatic-llm-optimization-with-tensorrt-llm-engine-builder/))

### 1.4 NVIDIA Triton Inference Server (model-agnostic)

**Multi-backend.** Python, ONNX, TensorRT, PyTorch, TensorRT-LLM, vLLM, FIL, custom C-API backends. Per-model scheduler. ([architecture](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md))

**Dynamic batching.** Stateless models: scheduler delays requests up to `max_queue_delay_microseconds`, packs into preferred batch sizes. ([batcher docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html))

**Sequence batching.** Stateful models: groups requests of the *same sequence* onto same instance; supports "iterative sequences" (one request advances across many scheduler steps). **Closest LLM-stack analog to WM streaming.**

**Ensemble & BLS.** Static DAGs of models; BLS for data-dependent control flow. ([BLS docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/bls.html))

### 1.5 Modular MAX (closed core, partly open)

**Public disclosure.** MAX is Modular's inference framework, MLIR via Mojo (codename KGEN). `max.graph` (Python or Mojo) lowers through Mojo dialects to platform code. ([MAX](https://www.modular.com/max); [changelog](https://docs.modular.com/max/changelog/))

**Cross-vendor codegen claims.** Same Mojo GPU module compiles for NVIDIA Hopper/Ampere and AMD MI300 (June 2025). 25.7 adds Grace superchip support; multi-GPU via `max.experimental.sharding`. ([25.7 blog](https://www.modular.com/blog/modular-25-7-faster-inference-safer-gpu-programming-and-a-more-unified-developer-experience))

**Undocumented.** Scheduler design, KV/cache management, exact dialect stack, how MAX serves diffusion/video. Their published focus is LLMs.

### 1.6 What this means for Mirage

**Take:**
- **Paged memory abstraction** — same OS-VM analogy applies to frame-tile latent blocks.
- **Stage disaggregation** — generalize vLLM's P/D split to N stages (TextEnc → DiT → VAE) over NIXL.
- **Build-time engine compilation** — TRT-LLM is the right template; vLLM's runtime-only is wrong for WMs where shapes are static.
- **Sequence-sticky session manager** — Triton's sequence batcher, not vLLM's request scheduler.
- **MLIR-first cross-vendor codegen** — MAX is the right shape; everything else NVIDIA-locks.
- **Per-architecture loader files** — vLLM's `model_executor/models/*.py` convention scales.

**Replace:**
- **Token-step continuous batching** → denoising-step batching with CFG-parallel as first-class.
- **RadixAttention prefix reuse** → not applicable; WM streams share little.
- **Prefill/decode dichotomy** → "every step is prefill" for diffusion; lever is sequence parallelism, not batching.
- **Speculative token decoding** → step-distilled draft denoisers; multi-candidate Jacobi-style draft (MC-SJD pattern).

---

## §2 — World model architectures and compute patterns

### 2.1 NVIDIA Cosmos (Predict 2 / 2.5, Transfer 2.5, Reason)

**Cosmos** is NVIDIA's open World Foundation Model platform. Cosmos Predict 2 ships at 2B and 14B parameters as Diffusion Transformers (text2world, video2world, augmentation, single2multiview). 14B targets human-fidelity text-to-world generation, 2B targets compact research/fine-tuning. Trained on 9 quadrillion tokens of real-world physics video. ([NVIDIA Cosmos page](https://www.nvidia.com/en-us/ai/cosmos/); [Cosmos Predict 2 docs](https://docs.nvidia.com/cosmos/latest/predict2/index.html); [HF nvidia/Cosmos-Predict2-2B](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image))

**Cosmos Predict 2.5 (CES Jan 2026).** Unifies text2world / image2world / video2world into a single 2B-parameter foundation. Backbone is a Flow Matching Diffusion Transformer (DiT). New rich-context Cosmos Reason 1 7B VLM provides text conditioning, replacing T5-11B (~99% reduction in text-encoder params; T5 produced verbose / non-physical tokens). Cosmos Reason 1 outputs in-distribution text capable of conditioning the DiT. 2.5 also adds multi-view conditioning (camera grids), pseudo-causal sampling (Yume), bidirectional sampling, and Block-Causal Attention for live drone telemetry. Post-trained variants: Cosmos Predict 2.5 Auto, Cosmos Predict 2.5 Drive. ([CES blog](https://developer.nvidia.com/blog/build-physical-ai-with-the-latest-cosmos-models-now-available-on-nvidia-nim/); [Predict 2.5 model card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/cosmos/models/cosmos-predict2-5-2b))

**Cosmos Transfer 2.5.** Style-and-structure transfer: video segment input + control branches (HDMap, edges) + text prompt. 4× smaller than Cosmos Transfer 1, 3.5× faster — the typical magnitude of distillation + architecture refresh. ([Transfer 2.5 NIM blog](https://developer.nvidia.com/blog/build-physical-ai-with-the-latest-cosmos-models-now-available-on-nvidia-nim/))

**Cosmos Reason 1.** Auto-regressive 7B VLM (post-trained from Qwen2.5-VL) for video reasoning. Used as text encoder by Predict 2.5 and standalone for planning/QA. SOTA on Physical Reasoning Benchmark (~65.7) and BridgeData V2 (~80.0). MIT licensed. ([Reason 1 blog](https://developer.nvidia.com/blog/curating-synthetic-data-with-nvidia-cosmos-reason-vision-language-model/))

**Cosmos Tokenizer (continuous + discrete).** Cosmos-1.0 Tokenizer family: temporal compression up to 8×, spatial 8×–16×; FSQ tokenizer with 64K codebook. Continuous tokenizers used in Predict (flow matching latent). 12× faster reconstruction than prior SOTA at comparable quality, enabling production use cases including encoded synthetic data pipelines. ([HF Cosmos Tokenizer](https://huggingface.co/nvidia/Cosmos-Tokenizer-DV8x16x16); [research blog](https://research.nvidia.com/labs/dir/cosmos-tokenizer/))

### 2.2 Google DeepMind Genie 3

**Genie 3.** Real-time interactive WM: 720p @ 24 fps, multi-minute sessions, navigable worlds from a single text prompt. Highest-fidelity public WM as of Aug 2025. Used internally to train SIMA agents. ([DeepMind blog](https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/))

Public technical details are limited. The system reportedly generates frames autoregressively, supports interactive control through "promptable world events," and maintains environmental consistency over multi-minute horizons. Reports suggest the model "uses neural networks to predict and generate sequences of frames in real time" rather than relying on pre-built 3D scene assets. ([NXTL coverage](https://nxtl.io/google-genie-3-real-time-interactive-world-model/))

### 2.3 Wayve GAIA-2

**GAIA-2.** 8.4B-parameter latent diffusion video model for autonomous driving simulation. Conditions on text, action, camera geometry, and ego-vehicle state. Multi-camera consistent generation; safety-critical scenario synthesis. Successor to GAIA-1 (9B); GAIA-1.5 added explicit action controllability. ([Wayve GAIA-1 page](https://wayve.ai/thinking/scaling-gaia-1/); [VKTR coverage](https://www.vktr.com/digital-experience/world-models-the-future-of-ai-or-just-another-trend/))

### 2.4 Meta V-JEPA 2

**V-JEPA 2.** 1.2B-param joint-embedding predictive arch trained on 1M+ hours of unlabeled video + 1M images. Embedding-space prediction (not pixel reconstruction). Used as a low-data-regime planning substrate for robotics: 80% pick-and-place success zero-shot on novel objects, ~25% inference latency improvement over Cosmos. Open-licensed (CC-BY-NC). ([Meta blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/))

### 2.5 World Labs Marble

**Marble.** First commercially available WM (Nov 2025). Generates persistent, navigable 3D environments from text, image, video, or 3D layout input. Output formats: video walk-throughs or Gaussian Splat assets exportable for compositing into Unreal / Unity / Blender. WL also released Splatting Tools (free editor) and the Marble Labs research previews. Pricing tiers tracked publicly. ([World Labs Marble](https://www.worldlabs.ai/blog/marble-world-model); [TechRadar coverage](https://www.techradar.com/computing/artificial-intelligence/finally-you-can-create-an-entire-3d-world-on-an-ai-with-just-prompts-or-images))

**Implication.** Marble's 3D-Gaussian-Splat output regime makes it a *different* compute profile from DiT video — splat rasterization, not denoising. Mirage will need a separate `gauss_splat_rasterize` kernel for the Marble family.

### 2.6 Decart Oasis / Mirage / Lucy Edit

**Oasis.** Real-time playable Minecraft-style game, frame-by-frame interactive, autoregressively generated. Required full H100 for early models; 25B-param distilled to fit. The closest-to-production interactive WM. (Decart's "Mirage" / "Lucy Edit" are video-editing / live-stream WM cousins — *no relation to our company.*) ([Wikipedia Decart](https://en.wikipedia.org/wiki/Decart); [Decart Oasis 2 release](https://www.decart.ai/articles/release-oasis-2))

### 2.7 Odyssey

**Odyssey.** Interactive video-streamed WMs ($27M raise, EQT Ventures). Each user receives a generated video stream conditioned on their inputs at ~10–20 fps (base model on a single H200 per user, larger variants need multiple H200s). One of the canonical "1 GPU per user" datapoints behind the unit-economics crisis Mirage solves. ([Odyssey ML](https://odyssey.ml/); [Forbes coverage](https://www.forbes.com/sites/torconstantino/2025/05/30/the-odyssey-of-creating-ai-generated-interactive-videos/))

### 2.8 What this means for Mirage

**Compute primitives Mirage must accelerate:**
1. **Flow-matching DiT denoisers** (Cosmos Predict 2 / 2.5, Wan, OpenSora-class).
2. **Block-causal / pseudo-causal attention** for autoregressive video (Predict 2.5, Genie 3).
3. **Multi-view conditioning** (Cosmos multi-view, GAIA-2 multi-camera).
4. **Action conditioning** via AdaLN or cross-attention (Cosmos, GAIA, Oasis).
5. **Video VAE encode/decode** (Cosmos Tokenizer family).
6. **3D Gaussian splat rasterization** for Marble-class WMs.
7. **Joint-embedding predictive forward** for V-JEPA-class.

The dialect in `SPEC_MIRAGE_IR.md` is calibrated to all seven.

---

## §3 — Diffusion-transformer attention optimization

### 3.1 Attention sparsity for video DiTs

**Video DiT attention is the bottleneck.** Spatial-temporal attention frequently exceeds 80% of inference latency in modern video DiTs. ([Sparse VideoGen 2 / arXiv 2505.18875](https://arxiv.org/abs/2505.18875))

**Sparse VideoGen (SVG-v1).** SIGGRAPH 2025. Identifies spatial-head vs temporal-head attention patterns; deploys lightweight online classifier to apply optimal sparsity strategy. ~50% attention compute reduction at <1% quality loss. ([SVG-v1 page](https://svg-project.github.io/v1/))

**Sparse VideoGen 2 (SVG-v2).** ICML 2025. *Semantic-aware permutation* groups tokens by similarity, then performs sparse block-attention on permuted tokens. Hardware-efficient kernels for permutation, attention, and inverse permutation. Wan 2.1 / HunyuanVideo / CogVideoX-v1.5 acceleration up to 2.30× / 1.89× end-to-end. ([SVG-v2 arXiv](https://arxiv.org/abs/2505.18875); [GitHub svg-project](https://github.com/svg-project/Sparse-VideoGen))

**DiTFastAttn.** ECCV 2024. Three redundancy patterns identified: spatial (windowed attention), temporal (between consecutive steps), conditional (between cond/uncond). Up to 88% FLOPs reduction; up to 1.6× speedup at high resolution. ([arXiv 2406.08552](https://arxiv.org/abs/2406.08552))

**ALGM.** CVPR 2024. Adaptive Local-Global Token Merging — merges similar tokens early, unmerges later. 2-3× throughput at +1% mIoU. ([CVPR PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Norouzi_ALGM_Adaptive_Local-then-Global_Token_Merging_for_Efficient_Semantic_Segmentation_with_CVPR_2024_paper.pdf))

**∆-DiT, BlockDance.** Cache+reuse attention features across diffusion timesteps. 1.6×–1.8× depending on model. ([∆-DiT arXiv 2406.01125](https://arxiv.org/abs/2406.01125))

**PAB (Pyramid Attention Broadcast).** Open-Sora team. Reuses attention outputs across diffusion steps with pyramidal cadence (spatial cached more frequently than temporal cached more frequently than cross). Training-free, 10.5× speedup at ~no quality loss; combinable with sequence parallelism. ([arXiv 2408.12588](https://arxiv.org/abs/2408.12588); [VideoSys repo](https://github.com/NUS-HPC-AI-Lab/VideoSys))

### 3.2 Feature caching across diffusion steps

**DeepCache.** CVPR 2024. Caches high-level U-Net features across timesteps; updates only low-level shallow features. 2.3× SD-1.5 / 4.1× LDM-4-G. ([arXiv 2312.00858](https://arxiv.org/abs/2312.00858))

**TGATE.** ECCV 2024. Caches cross-attention output after a "gate step"; later steps use frozen output. 10–50% latency reduction. ([arXiv 2404.02747](https://arxiv.org/abs/2404.02747))

**FasterCache.** Closes quality gap of naive feature caching; CFG-aware (separate cache for cond vs uncond). Open-source for Open-Sora / Latte / CogVideoX. ([Hugging Face FasterCache](https://huggingface.co/docs/diffusers/main/en/api/cache))

**Adaptive caching (AdaCache, ToCa, BlockDance).** Per-input adaptive cache schedules. ToCa is token-level caching with feature reuse for noise-prediction tokens. ([Diffusers cache docs](https://huggingface.co/docs/diffusers/main/en/api/cache))

### 3.3 What this means for Mirage

- **Attention sparsity is the single biggest perf lever.** SVG-v2 ports cleanly into a Triton kernel and is licensed for derivative work. Ship it as `mirage_kernel_svg_v2_attn`.
- **Feature caching across diffusion steps** is the second biggest lever. PAB is the cleanest abstraction (broadcast cadence is a scheduler attribute) — surface as `mirage.cache_policy` attribute on `mirage.diffusion_step`.
- **DiTFastAttn's three redundancy axes** = exactly the axes Mirage IR canonicalizes (spatial / temporal / CFG). Pattern matchers for each.
- These patents/papers are largely Apache/MIT licensed — clean adoption path.

---

## §4 — Step distillation and consistency models

### 4.1 Image-domain step distillation

**LCM (Latent Consistency Models).** 1–4 step inference; 7.5× speedup over base LDM. Standard for Diffusers production. ([LCM paper arXiv 2310.04378](https://arxiv.org/abs/2310.04378))

**DMD2 (Distribution Matching Distillation 2).** NeurIPS 2024. Single-step / few-step inference at parity with multi-step teacher; better than LCM on FID. ([DMD2 paper](https://arxiv.org/abs/2405.14867))

**TCD (Trajectory Consistency Distillation).** Better than LCM on detail preservation. ([TCD page](https://mhh0318.github.io/tcd/))

**SiD / SiDA (Score Identity Distillation).** ICML 2024 / 2025. One-step distillation. ([SiDA arXiv 2406.01561](https://arxiv.org/abs/2406.01561))

**SDXL Lightning.** 1/2/4/8-step LoRAs over SDXL. Production-deployed. ([ByteDance SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning))

**Hyper-SD.** ByteDance trajectory-segmented consistency distillation. 1–8 step variants. *License caveat: weights are CC-BY-NC; patent disclosures pending.* Mirage IR supports the format but does not ship Hyper-SD weights. ([Hyper-SD model](https://hyper-sd.github.io/))

### 4.2 Video-domain step distillation

**AnimateLCM.** LCM for video. ~5× speedup. ([AnimateLCM repo](https://animatelcm.github.io/))

**OpenSora step distillation.** 50→8 step direct distillation; ~6× speedup, quality preserved. ([OpenSora 1.2](https://github.com/hpcaitech/Open-Sora))

**Video LCM / VideoCrafter Turbo.** 25→4 step variants. ([VideoCrafter](https://github.com/AILab-CVC/VideoCrafter))

### 4.3 What this means for Mirage

- **DMD2 + LCM + TCD are the open-license sweet spot** — ship as default `mirage.step_distill` lowering paths.
- **Hyper-SD format support, no weight ship** — license + patent risk too high to bundle weights.
- **Frame Scheduler should auto-detect distilled checkpoints** by examining the timestep schedule + LoRA presence; transparently use 4-step path when present.
- The 50→4 step compression is the **single largest performance multiplier in the system** — bigger than any kernel optimization. Mirage's distillation-aware scheduler is more important than any kernel.

---

## §5 — Quantization for diffusion (FP8 / INT4 / W4A8)

### 5.1 FP8 for diffusion

**FP8 (E4M3, E5M2) is production-ready on Hopper.** SD3 / Flux / Cosmos / Wan 2.2 all ship FP8 paths. ~2× over bf16 with minor calibration. PEFT-compatible. ([PyTorch FP8 blog](https://pytorch.org/blog/training-using-float8-fsdp2/))

### 5.2 INT4 / W4A8 for diffusion (newer, research-grade)

**Q-DiT.** ECCV 2024 hat-trick: weight-only INT4 / W4A8 with rotation-based smoothing — addresses DiT-specific activation outliers (different shape than LLM). ([Q-DiT arXiv 2406.17343](https://arxiv.org/abs/2406.17343))

**DiTAS / DiTQuant / VQ-DiT.** Subsequent improvements: per-channel rotation, group-wise quantization, vector quantization on the W4 weights. ([DiTAS arXiv 2407.11904](https://arxiv.org/abs/2407.11904))

**SVDQuant.** MIT Han Lab / NVIDIA (Nov 2025). 4-bit quantization for diffusion via low-rank residual absorption. 2.6× speedup on Flux.1-dev. Likely patent-pending — *Mirage should not implement the low-rank residual pattern in v0.1.* Implement Q-DiT / DiTAS pattern instead, which has prior art. ([SVDQuant page](https://hanlab.mit.edu/projects/svdquant))

**NunchaKu.** End-to-end SVDQuant + INT4 deployment runtime. Same MIT group, same patent risk. ([Nunchaku repo](https://github.com/mit-han-lab/nunchaku))

### 5.3 KV-cache quantization

**FP8 KV cache.** Production in vLLM, TRT-LLM. Trivial port for Mirage's text-conditioning KV.

**INT4 KV cache.** Research-grade. Not in v0.1.

### 5.4 What this means for Mirage

- **FP8 path is mandatory for v0.1.** No physics required, just engineering. Use NVIDIA TransformerEngine reference implementations.
- **W4A8 with rotation-based smoothing (Q-DiT / DiTAS)** — ship as v0.5 advanced path; clean prior art.
- **Avoid SVDQuant's low-rank residual pattern in v0.1** — wait until patent landscape clears or until we file a non-infringing alternative.
- **KV-cache FP8** trivial port.

---

## §6 — Sequence and pipeline parallelism for diffusion

### 6.1 xDiT (the closest "vLLM for DiT")

**xDiT.** Apache-2.0, NUS-HPC-AI-Lab. Combines:
- **USP (Unified Sequence Parallelism)** = DeepSpeed-Ulysses + Ring-Attention.
- **PipeFusion** — sequence-level pipeline parallelism exploiting *temporal redundancy between diffusion steps*. Patches denoise out of phase across GPUs; overlaps compute/communication.
- **CFG-parallel** — runs cond and uncond branches in parallel across GPUs.
- **Data-parallel.**

Reports 3.9× speedup on CogVideoX-5B over baseline parallel diffusion. ([xDiT repo](https://github.com/xdit-project/xDiT); [arXiv 2411.01738](https://arxiv.org/abs/2411.01738))

### 6.2 StreamDiffusionV2

**StreamDiffusionV2.** arXiv 2511.07399. Training-free pipeline for *interactive live-streaming* video diffusion. Parallelizes across denoising steps *and* network layers. Near-linear FPS scaling under latency SLOs. The most relevant reference for the streaming-latency model Mirage must hit for interactive applications. ([StreamDiffusionV2](https://arxiv.org/html/2511.07399v1))

### 6.3 DistriFusion (NVIDIA, patent risk)

**DistriFusion.** Displaced-patch parallel diffusion; "patches communicate with displaced versions of themselves to hide latency." Strong perf, but NVIDIA filings around displaced-patch pattern likely. *Implement PipeFusion (Apache-2.0) instead.* ([DistriFusion arXiv 2402.19481](https://arxiv.org/abs/2402.19481))

### 6.4 What this means for Mirage

- **PipeFusion's patch-level pipelining is the WM analog of LLM speculative decoding** — Mirage should make it a first-class scheduling primitive, not an optional optimization.
- **CFG-parallel must be in Mirage IR**, not external (hence `mirage.cfg_split / cfg_combine`).
- **StreamDiffusionV2's latency model = the SLO target for Mirage interactive workloads.**
- **Avoid DistriFusion displaced-patch pattern**; use PipeFusion-style pattern instead.

---

## §7 — Patent landscape

Major filings to be aware of when designing Mirage. *Not legal advice — get IP counsel review before shipping any feature touching these areas.*

| Area | Holder | Pattern | Mirage posture |
|------|--------|---------|----------------|
| **Continuous batching for LLMs** | UC Berkeley / Anyscale (vLLM team) | PagedAttention block table | Apache-2.0 in code; no patent assertion known. Safe to derive. |
| **In-flight batching for LLMs** | NVIDIA | TRT-LLM in-flight batching | Patent likely. Mirage uses *sequence batching* + frame-level scheduling, distinct. |
| **Speculative decoding (Medusa)** | NVIDIA / Together / OpenAI | Drafting + verification head | Multiple academic priors. Safe to derive from EAGLE / SpS papers. |
| **Step-distilled consistency (LCM)** | Tsinghua | Latent Consistency distillation | Open source under MIT/Apache. |
| **DMD distribution-matching distillation** | MIT / Adobe | Distribution-matching objective | Open papers; Adobe filings around productization. Train-time only; ship runtime support. |
| **Hyper-SD** | ByteDance | Trajectory-segmented consistency | Likely patent-pending. Support format; do not ship weights. |
| **SVDQuant low-rank residual** | MIT / NVIDIA | Low-rank residual absorption for 4-bit | Likely patent-pending. Use Q-DiT / DiTAS pattern instead. |
| **DistriFusion displaced-patch parallel** | NVIDIA / MIT | Displaced patch comm | Likely patent-pending. Use PipeFusion (Apache-2.0) instead. |
| **Sparse VideoGen attention sparsity** | UC Berkeley / SVG team | Spatial/temporal head classification | Open source under Apache-2.0. |
| **VAE 3D-conv video tokenizers** | NVIDIA (Cosmos Tokenizer), MagVit, ByteDance | Various encoders | Multiple priors; safe under standard MIT-licensed academic patterns. |
| **Genie 3 interactive WM serving** | Google DeepMind | Likely filings late 2025–2026 | File Mirage provisional Q3 2026 around our specifically-novel pieces. |
| **Adobe Firefly Video runtime** | Adobe | Likely filings 2025–2026 | Same — file provisional. |

**Mirage's own patent strategy.** File provisionals Q3 2026 on:

1. Persistent latent state cache keyed by `(session, action_history)` for interactive WMs.
2. Action-conditional step skipping (scheduler chooses denoising step count based on action magnitude / scene change).
3. Multi-tenant SLO scheduler for interactive video diffusion with per-session quality profiles.
4. Frame-stream attention with paged latent reuse across stream sessions.
5. MLIR dialect for world-model compilation (the dialect itself; copyright + patent on the op surface).

These are likely-novel and pre-empt the wave of WM-serving filings expected from NVIDIA / Adobe / DeepMind in late 2026.

---

## §8 — MLIR dialect precedents

### 8.1 StableHLO

**Surface.** ~150 ops covering matmul, conv, reduce, scan, scatter/gather. Versioned with strict back/forward compat. Auto-converts to OpenXLA HLO and MHLO. ([StableHLO repo](https://github.com/openxla/stablehlo))

**Lesson for Mirage.** Strict versioning + auto-conversion is right for an interchange dialect. Mirage IR is a *compilation* dialect, not interchange — versioning is lighter, op surface is smaller (≤30 ops in v1.0), no need for forward-compat serialization until v0.5.

### 8.2 Linalg

**Surface.** Generic op (`linalg.generic`) with indexing maps and iterator types, plus named ops (`matmul`, `conv_2d_*`). Universal-substrate for tensor compute. ([Linalg docs](https://mlir.llvm.org/docs/Dialects/Linalg/))

**Lesson for Mirage.** Mirage IR should lower *to* Linalg as a stable intermediate, then to platform code. The Mirage→Linalg pass is the most-tested boundary in the system.

### 8.3 Triton dialects

**Surface.** TritonGPU dialect: block-level ops with explicit layout types (BlockedEncoding, DotOperandEncoding). Targets NVIDIA + AMD GPUs via the Triton MLIR rewrite. ([Triton dialects](https://github.com/triton-lang/triton/tree/main/include/triton/Dialect))

**Lesson for Mirage.** Triton is the right compilation target for Mirage's kernel-level ops. The `mirage-to-triton-kernels` pass calls into Triton's MLIR for the actual codegen. Don't reinvent the GPU codegen layer.

### 8.4 IREE Flow / Stream / HAL

**Three-dialect stack:** Flow (program-level, before scheduling) → Stream (after scheduling, with stream/buffer semantics) → HAL (hardware abstraction, vendor-specific). ([IREE design docs](https://iree.dev/developers/design-docs/))

**Lesson for Mirage.** The Stream/HAL split is what Mirage's `Backend` interface (Layer 1) maps to in the long term. v0.1: just have a Backend interface; v0.5: lower to IREE HAL directly for non-CUDA targets to skip writing per-vendor backends.

### 8.5 ONNX-MLIR

**Surface.** Faithful ONNX-op-set dialect. Compiles ONNX models to native code via standard MLIR pipeline. ([ONNX-MLIR repo](https://github.com/onnx/onnx-mlir))

**Lesson for Mirage.** Not a direct precedent — interchange-driven. But the *layout encoding attribute* pattern (where Mirage's `#mirage.layout` lives) is the same idea as ONNX-MLIR's tensor encoding attrs.

### 8.6 OpenXLA / PJRT

**PJRT** is the runtime ABI for XLA backends. ([PJRT docs](https://github.com/openxla/xla/tree/main/xla/pjrt))

**Lesson for Mirage.** When Mirage eventually exposes a PJRT-compatible backend (v1.5+), every JAX-built WM gets us for free.

### 8.7 What this means for Mirage

The dialect spec in `SPEC_MIRAGE_IR.md` follows the **encoding-attribute-over-custom-types** pattern (ONNX-MLIR + Triton precedent), **lowers to Linalg** as the stable intermediate (IREE precedent), and **emits kernel calls to Triton** for hot paths (Triton precedent). Three patterns, three precedents, zero novel-MLIR-mechanism risk — only novel *semantics*. This is the right risk profile for a 12-week timeline.

---

## §9 — Kernel-level optimizations (the menu)

A condensed reference of the kernel optimizations Mirage Runtime ships, with sources.

### 9.1 FlashAttention-3
Hopper-tuned fused attention with TMA + WGMMA + asynchronous softmax. 2× FA-2 on H100. ([FA-3 paper](https://tridao.me/blog/2024/flash3/))

### 9.2 Sparse VideoGen v2
Semantic-permutation block-sparse attention. ([SVG-v2 arXiv](https://arxiv.org/abs/2505.18875))

### 9.3 Pyramid Attention Broadcast
Cross-step feature reuse with pyramidal cadence. ([PAB arXiv 2408.12588](https://arxiv.org/abs/2408.12588))

### 9.4 Fused AdaLN-Mod
Single kernel for LayerNorm + (γ, β, α) modulation in DiT blocks. Custom — no existing public implementation tuned for video DiT.

### 9.5 FP8 GEMM with TransformerEngine kernels
NVIDIA TransformerEngine cuBLAS-LT path on Hopper. ([TransformerEngine repo](https://github.com/NVIDIA/TransformerEngine))

### 9.6 W4A8 SmoothQuant + rotation
Q-DiT / DiTAS pattern, custom INT4 kernel with rotation-based smoothing. ([Q-DiT](https://arxiv.org/abs/2406.17343))

### 9.7 Fused 3D-Conv VAE tile
Tiled 3D-conv with channels-last layout for video VAE encoder/decoder.

### 9.8 Paged latent read/write
Custom CUDA + Triton: gather/scatter into the PagedLatentCache block table.

### 9.9 MC-SJD speculative draft
Multi-Candidate Speculative Jacobi Decoding for image AR models — 4.2× on Emu3-Gen. Research-track for v0.5. ([MC-SJD paper](https://arxiv.org/abs/2510.27562))

---

## §10 — Critical references (top 20)

1. Kwon et al. — vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention. arXiv 2309.06180.
2. Dao — FlashAttention-3. <https://tridao.me/blog/2024/flash3/>
3. SVG-v2 — Sparse VideoGen 2. arXiv 2505.18875.
4. Chen et al. — Pyramid Attention Broadcast (PAB). arXiv 2408.12588.
5. Yuan et al. — DiTFastAttn. arXiv 2406.08552.
6. Luo et al. — Latent Consistency Models. arXiv 2310.04378.
7. Yin et al. — DMD2. arXiv 2405.14867.
8. Chen et al. — Q-DiT (W4A8 DiT quantization). arXiv 2406.17343.
9. xDiT — arXiv 2411.01738.
10. StreamDiffusionV2 — arXiv 2511.07399.
11. NVIDIA Cosmos Predict 2.5 — model card + CES 2026 blog.
12. Cosmos Tokenizer — research blog and HF model cards.
13. Genie 3 — DeepMind blog.
14. Wayve GAIA papers — wayve.ai/thinking.
15. Meta V-JEPA 2 — Meta AI blog.
16. World Labs Marble — worldlabs.ai/blog.
17. IREE design docs — Flow / Stream / HAL split.
18. Triton MLIR dialects — triton-lang/triton.
19. StableHLO — openxla/stablehlo.
20. SGLang / RadixAttention — arXiv 2312.07104.

Full URL list embedded in §§1–8 above.

---

## §11 — Calibration notes (read once before architecting)

Three calibration claims worth internalizing:

**1. Performance ceilings are wall-clock-shape-dependent.** "We're 3× faster" means nothing without (model, resolution, frames, steps, hardware, batch). Always cite the full tuple. Mirage's benchmark harness mandates this.

**2. The model landscape moves faster than the runtime landscape.** New WM models ship monthly; new runtimes ship yearly. Mirage's pattern-matched frontend (one file per architecture) is the leverage point — onboard a new model in 2 weeks, not 2 months.

**3. Latency is more important than throughput for WMs.** Unlike LLM serving where throughput dollars > latency dollars, interactive WMs are gated by *frame-interval jitter*. A scheduler optimized purely for throughput will lose every interactive eval. Quality profiles are first-class for a reason.
