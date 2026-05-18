# Mirage IR — MLIR Dialect Specification

> **Audience:** the compiler engineer implementing this dialect.
>
> **Status:** Spec, v0.1 op surface. Locked for v0.1 implementation; additions go through an ADR in `docs/adrs/`.
>
> **Implementation language:** C++17/20 + MLIR TableGen.
>
> **Builds on:** upstream MLIR (LLVM main as of project pin), StableHLO, Linalg, Triton dialects.
>
> **Effort:** ~10 weeks for a senior MLIR engineer (someone who has shipped a dialect: ex-IREE, ex-Triton, ex-XLA).

---

## 1. Why a custom dialect

The lowering layer for world models has compute primitives that no upstream dialect captures as first-class:

- **Frame-streaming attention** with mask shape parameterized over time and space axes independently.
- **Diffusion steps** as region-bearing ops that can be folded by a `step_distill` rewrite.
- **Paged latent cache reads/writes** in SSA form pre-bufferization.
- **Action injection** (AdaLN / cross-attn / FiLM) as a single semantic op with multiple lowerings.
- **CFG batch duplication** as a scheduler-visible op, not a tensor.concat in disguise.

Encoding these as `linalg.generic` or `stablehlo.dot_general` loses the semantic information the rest of the runtime needs to schedule, cache, and quantize correctly. The dialect *is* the IP wedge: every Mirage pass, scheduler, and kernel selector keys off these ops.

---

## 2. Dialect registration

```tablegen
// csrc/ir/include/Mirage/IR/MirageDialect.td
def Mirage_Dialect : Dialect {
  let name = "mirage";
  let cppNamespace = "::mlir::mirage";
  let summary = "World-model compilation primitives.";
  let description = [{
    Mirage is an MLIR dialect for compiling world models (video diffusion,
    temporal autoregression, action-conditioned generation). It captures
    streaming attention, diffusion steps, paged latent caches, action
    injection, and classifier-free guidance as first-class ops.
  }];
  let dependentDialects = [
    "tensor::TensorDialect",
    "memref::MemRefDialect",
    "linalg::LinalgDialect",
    "stablehlo::StablehloDialect",
  ];
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let hasConstantMaterializer = 0;
}
```

The `name = "mirage"` makes ops appear as `mirage.<op>` in IR; `cppNamespace` rooted in `mlir::mirage::`.

---

## 3. Type system

Mirage prefers **standard tensor/memref types with an encoding attribute** over fully custom types. Rationale: maximum interop with Linalg / StableHLO / bufferization without conversion shims.

### 3.1 The `#mirage.layout` encoding attribute

```tablegen
def Mirage_LayoutAttr : AttrDef<Mirage_Dialect, "Layout"> {
  let mnemonic = "layout";
  let parameters = (ins
    "::llvm::StringRef":$logical_format,   // e.g., "BTCHW", "BCTHW"
    DefaultValuedParameter<"int64_t", "0">:$frame_axis,
    DefaultValuedParameter<"int64_t", "1">:$channel_axis,
    DefaultValuedParameter<"float", "1.0f">:$latent_scale  // VAE downscale factor
  );
  let assemblyFormat = "`<` `format` `=` $logical_format `,` `frame_axis` `=` $frame_axis `>`";
}
```

Used as `tensor<2x60x16x90x60xbf16, #mirage.layout<format="BTCHW", frame_axis=1>>`.

### 3.2 Custom types

Two custom types ship in v0.1:

**`!mirage.cache`** — opaque handle to a paged latent cache reservation.

```tablegen
def Mirage_CacheType : TypeDef<Mirage_Dialect, "Cache"> {
  let mnemonic = "cache";
  let parameters = (ins
    "Type":$element_type,
    "int64_t":$max_frames,
    "ArrayRef<int64_t>":$frame_shape   // [C, H, W]
  );
  let assemblyFormat = "`<` $element_type `,` `max_frames` `=` $max_frames `,` `frame_shape` `=` `[` $frame_shape `]` `>`";
}
```

Example: `!mirage.cache<bf16, max_frames=64, frame_shape=[16, 90, 60]>`.

**`!mirage.session`** — opaque scheduler-side session reference. Carried through the IR for ops that need to know "which stream are we in" (mostly cache reads).

```tablegen
def Mirage_SessionType : TypeDef<Mirage_Dialect, "Session"> {
  let mnemonic = "session";
}
```

---

## 4. Attributes

```tablegen
// Frame attention window.
def Mirage_FrameWindowAttr : AttrDef<Mirage_Dialect, "FrameWindow"> {
  let mnemonic = "frame_window";
  let parameters = (ins
    "int64_t":$size,
    "int64_t":$stride,
    DefaultValuedParameter<"bool", "true">:$causal
  );
  let assemblyFormat = "`<` `size` `=` $size `,` `stride` `=` $stride (`,` `causal` `=` $causal^)? `>`";
}

// Sparsity pattern for sparse attention.
def Mirage_SparsityPattern : I32EnumAttr<"SparsityPattern", "", [
  I32EnumAttrCase<"Full",          0>,
  I32EnumAttrCase<"BlockTemporal", 1>,
  I32EnumAttrCase<"BlockSpatial",  2>,
  I32EnumAttrCase<"SVGv2",         3>,   // Sparse VideoGen v2 semantic permutation
  I32EnumAttrCase<"PAB",           4>    // Pyramid Attention Broadcast
]> {
  let cppNamespace = "::mlir::mirage";
}

// Distillation kind.
def Mirage_DistillKind : I32EnumAttr<"DistillKind", "", [
  I32EnumAttrCase<"None",          0>,
  I32EnumAttrCase<"LCM",           1>,
  I32EnumAttrCase<"DMD2",          2>,
  I32EnumAttrCase<"TCD",           3>,
  I32EnumAttrCase<"SiD",           4>,
  I32EnumAttrCase<"AnimateLCM",    5>,
  I32EnumAttrCase<"HyperSD",       6>    // user-supplied weights only (license)
]> {
  let cppNamespace = "::mlir::mirage";
}

// Action-injection mode.
def Mirage_InjectionMode : I32EnumAttr<"InjectionMode", "", [
  I32EnumAttrCase<"AdaLN",     0>,
  I32EnumAttrCase<"CrossAttn", 1>,
  I32EnumAttrCase<"FiLM",      2>,
  I32EnumAttrCase<"Concat",    3>
]> {
  let cppNamespace = "::mlir::mirage";
}

// Sigma / noise schedule reference.
def Mirage_SigmaSchedule : AttrDef<Mirage_Dialect, "SigmaSchedule"> {
  let mnemonic = "sigma_schedule";
  let parameters = (ins
    "::llvm::StringRef":$name,         // "karras", "flow_match", "linear"
    "int64_t":$num_steps,
    OptionalParameter<"ArrayRef<float>">:$custom_sigmas
  );
}
```

---

## 5. Op catalog (v0.1)

All ops live in `Mirage_Dialect`. Below: signature, semantics, lowering target, verifier highlights. Full TableGen lives in `csrc/ir/include/Mirage/IR/MirageOps.td`.

---

### 5.1 `mirage.frame_stream_attention`

Temporal + spatial attention over a windowed frame sequence, with paged latent KV reuse.

```tablegen
def Mirage_FrameStreamAttention : Mirage_Op<"frame_stream_attention", [
    Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>
]> {
  let summary = "Streaming attention over a frame window with paged latent KV reuse.";
  let arguments = (ins
    AnyRankedTensor:$q,                    // [B, T_q, S, H, D]   query frames
    AnyRankedTensor:$k,                    // [B, T_kv, S, H, D]
    AnyRankedTensor:$v,                    // [B, T_kv, S, H, D]
    Mirage_FrameWindowAttr:$window,
    Mirage_SparsityPatternAttr:$sparsity,
    OptionalAttr<F32Attr>:$scale,
    OptionalAttr<BoolAttr>:$has_text_kv    // include cross-attn KV in same pass
  );
  let results = (outs AnyRankedTensor:$out);   // same shape as $q
  let assemblyFormat = [{
    $q `,` $k `,` $v `,` `window` `=` $window
    `,` `sparsity` `=` $sparsity
    (`,` `scale` `=` $scale^)?
    attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}
```

**Semantics.** For each query frame in $q, attend over $k/$v in the window `[t - window.size + 1, t]` (causal) or `[t - window.size/2, t + window.size/2]` (non-causal). Sparsity attribute selects the kernel.

**Verifier.** $q/$k/$v ranks identical; head-dim matches; B and S axes match; T_kv >= window.size.

**Lowering targets.**

- `Full`: FlashAttention-3 fused kernel (Hopper+), FlashAttention-2 on Ampere/RDNA. Lowered via `mirage-to-triton-kernels` to a Triton kernel call.
- `BlockTemporal` / `BlockSpatial`: block-sparse FlashAttention variant.
- `SVGv2`: Sparse VideoGen v2 kernel from `svg-project/Sparse-VideoGen`.
- `PAB`: lowered as either the full attention (broadcast tap) or a cached-output reuse during PAB-active steps.

**Reference (no kernel).** Lowering to `linalg.softmax` + two `linalg.matmul` for correctness verification.

---

### 5.2 `mirage.diffusion_step`

One denoiser call + scheduler update.

```tablegen
def Mirage_DiffusionStep : Mirage_Op<"diffusion_step", [
    Pure,
    SameOperandsAndResultShape
]> {
  let summary = "One denoising step (denoiser + scheduler tail).";
  let arguments = (ins
    AnyRankedTensor:$latent,                 // [B, T, C, H, W]
    I32:$timestep,                           // step index
    OptionalAttr<Mirage_SigmaScheduleAttr>:$schedule,
    Optional<AnyRankedTensor>:$text_cond,    // [B, L_text, D]
    Optional<AnyRankedTensor>:$action_cond,  // [B, T, D_act]
    Optional<AnyRankedTensor>:$image_cond,   // [B, C, H, W] init image
    OptionalAttr<BoolAttr>:$cfg_enabled,
    OptionalAttr<F32Attr>:$cfg_scale
  );
  let results = (outs AnyRankedTensor:$out); // same shape as $latent
  let regions = (region SizedRegion<1>:$denoiser_body);
  let assemblyFormat = [{
    $latent `,` $timestep
    (`,` `text_cond` `=` $text_cond^)?
    (`,` `action_cond` `=` $action_cond^)?
    (`,` `image_cond` `=` $image_cond^)?
    attr-dict `:` functional-type(operands, results)
    $denoiser_body
  }];
  let hasVerifier = 1;
}
```

**Semantics.** The `denoiser_body` region is the network forward pass (transformer / U-Net) producing a noise/velocity prediction. The op wraps that with the scheduler update (Euler / DPM / flow-matching) computed from the `schedule` attribute.

**Region constraint.** Single block, single terminator returning a tensor of the same shape as `$latent`. The block argument is the noisy latent at this step.

**Lowering.** Default: inline the region into the parent function and append the scheduler-update sub-graph (computed from the attribute) as `arith`/`math` ops. Optimized: pattern-match for distillation, lower to a single-step call (see `mirage.step_distill`).

---

### 5.3 `mirage.latent_cache_read`

Read a slice of frames from a per-session paged latent cache.

```tablegen
def Mirage_LatentCacheRead : Mirage_Op<"latent_cache_read", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Read a frame range from a session's paged latent cache.";
  let arguments = (ins
    Mirage_CacheType:$cache,
    Mirage_SessionType:$session,
    I32:$frame_start,
    I32:$frame_count
  );
  let results = (outs AnyRankedTensor:$latent);  // [frame_count, C, H, W]
  let assemblyFormat = [{
    $cache `[` $session `]` `,` `frames` `=` `[` $frame_start `,` $frame_count `]`
    attr-dict `:` qualified(type($cache)) `->` type($latent)
  }];
  let hasVerifier = 1;
}
```

**Effects.** Read on `$cache`. (Use `MemoryEffects::Read`.)

**Verifier.** Result shape `[frame_count, C, H, W]` consistent with cache's `frame_shape`.

**Lowering.** Lowered by `mirage-cache-bufferize` pass: SSA `!mirage.cache` value becomes a `memref` view of the paged backing store, with a runtime call (`mirage_paged_cache_read`) that resolves the block table.

---

### 5.4 `mirage.latent_cache_write`

Append (or update) a frame's latent into the cache. SSA form (returns the updated cache value); lowers in-place after bufferization.

```tablegen
def Mirage_LatentCacheWrite : Mirage_Op<"latent_cache_write"> {
  let summary = "Write a frame latent into the session's paged latent cache.";
  let arguments = (ins
    Mirage_CacheType:$cache,
    Mirage_SessionType:$session,
    I32:$frame_id,
    AnyRankedTensor:$value         // [C, H, W] or [1, C, H, W]
  );
  let results = (outs Mirage_CacheType:$out);
  let assemblyFormat = [{
    $cache `[` $session `]` `,` `frame` `=` $frame_id `,` $value
    attr-dict `:` qualified(type($cache)) `,` type($value)
  }];
  let hasVerifier = 1;
}
```

**Lowering.** Same pass as `_read`. After bufferization, `_write` becomes a `memref.copy` into the paged block; the SSA result value just aliases the input.

---

### 5.5 `mirage.action_inject`

Inject an action conditioning signal into a hidden state.

```tablegen
def Mirage_ActionInject : Mirage_Op<"action_inject", [Pure, SameOperandsAndResultShape]> {
  let summary = "Inject action conditioning into a hidden state.";
  let arguments = (ins
    AnyRankedTensor:$hidden,        // [B, T, ..., D]
    AnyRankedTensor:$action_emb,    // [B, T, D_act]
    Mirage_InjectionModeAttr:$mode,
    OptionalAttr<I64Attr>:$num_layers_to_inject
  );
  let results = (outs AnyRankedTensor:$out);
  let assemblyFormat = [{
    $hidden `,` $action_emb `,` `mode` `=` $mode
    (`,` `layers` `=` $num_layers_to_inject^)?
    attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}
```

**Lowering targets.**

- `AdaLN`: lower to a fused `linalg.generic` that produces (γ, β, α) from a small MLP over `action_emb` and applies them to a `LayerNorm` of `hidden`.
- `CrossAttn`: lower to `frame_stream_attention` with `action_emb` as KV.
- `FiLM`: lower to elementwise scale+shift.
- `Concat`: lower to `tensor.concat` along the channel axis (forces caller to handle dim change).

The fused-AdaLN lowering is one of the biggest perf wins in the system — see `RESEARCH_NOTES.md §9.7` and `ARCHITECTURE.md §4.11`.

---

### 5.6 `mirage.video_tokenize`

VAE encode: pixels → latent.

```tablegen
def Mirage_VideoTokenize : Mirage_Op<"video_tokenize", [Pure]> {
  let summary = "VAE encode frames to latents.";
  let arguments = (ins
    AnyRankedTensor:$frames,                  // [B, T, 3, H, W]
    Mirage_LayoutAttr:$out_layout
  );
  let results = (outs AnyRankedTensor:$latent);  // [B, T', C, H', W']
  let assemblyFormat = [{
    $frames `to` $out_layout attr-dict `:` functional-type(operands, results)
  }];
}
```

**Lowering.** To Linalg `conv_3d_*` + `linalg.generic` for GroupNorm/SiLU. Custom kernel optional for the hot stack of 3D convs.

---

### 5.7 `mirage.video_detokenize`

VAE decode: latent → pixels.

```tablegen
def Mirage_VideoDetokenize : Mirage_Op<"video_detokenize", [Pure]> {
  let summary = "VAE decode latents to frames.";
  let arguments = (ins AnyRankedTensor:$latent);
  let results = (outs AnyRankedTensor:$frames);
  let assemblyFormat = [{
    $latent attr-dict `:` functional-type(operands, results)
  }];
}
```

**Lowering.** Symmetric with `video_tokenize`. The bandwidth-bound decoder is the place where streaming pipelining (overlap decode of frame N with denoising of frame N+1) pays back.

---

### 5.8 `mirage.cfg_split` / `mirage.cfg_combine`

Classifier-free guidance as scheduler-visible ops.

```tablegen
def Mirage_CfgSplit : Mirage_Op<"cfg_split", [Pure]> {
  let summary = "Duplicate batch for CFG (cond + uncond).";
  let arguments = (ins
    AnyRankedTensor:$latent,
    AnyRankedTensor:$cond
  );
  let results = (outs
    AnyRankedTensor:$latent_2x,
    AnyRankedTensor:$cond_2x
  );
}

def Mirage_CfgCombine : Mirage_Op<"cfg_combine", [Pure]> {
  let summary = "Combine cond/uncond noise predictions with guidance scale.";
  let arguments = (ins
    AnyRankedTensor:$noise_pred_2x,   // [2B, ...]
    F32:$scale
  );
  let results = (outs AnyRankedTensor:$noise_pred);  // [B, ...]
}
```

**Why these are ops, not tensor manipulation.** The Frame Scheduler chooses CFG schedule per step. Lifting these to ops lets the scheduler turn CFG on/off and lets the compiler skip the duplication when CFG is off. Canonicalizer folds `cfg_combine(cfg_split(...))` when scale is 0.

---

### 5.9 `mirage.step_distill`

A region op wrapping a multi-step denoiser trajectory. Pass rewrites it to a single-step call when a distilled checkpoint is loaded.

```tablegen
def Mirage_StepDistill : Mirage_Op<"step_distill", [SingleBlock, NoTerminator]> {
  let summary = "Marker region for multi-step denoising trajectory eligible for distillation.";
  let arguments = (ins
    AnyRankedTensor:$latent_in,
    Mirage_DistillKindAttr:$kind,
    I32Attr:$teacher_steps,
    I32Attr:$student_steps
  );
  let results = (outs AnyRankedTensor:$latent_out);
  let regions = (region SizedRegion<1>:$trajectory);
  let assemblyFormat = [{
    $latent_in `,` `kind` `=` $kind
    `,` `steps` `=` `[` $teacher_steps `,` $student_steps `]`
    attr-dict `:` functional-type(operands, results)
    $trajectory
  }];
  let hasVerifier = 1;
}
```

**Verifier.** Region contains only `mirage.diffusion_step` ops; the count of those ops in the region matches `teacher_steps`.

**Lowering pass.** `mirage-step-distill` rewrites the region to a single `mirage.diffusion_step` with `student_steps` substituted, using the schedule transformation appropriate to `kind`.

---

## 6. Interfaces

Three op interfaces ship in v0.1:

- **`InferTypeOpInterface`** — most attention/cache ops infer their result type from inputs and attributes.
- **`MemoryEffectsOpInterface`** — `latent_cache_read/write` declare read/write effects on `!mirage.cache`.
- **`MirageSchedulableOpInterface`** (new) — exposes `getNumDenoisingSteps()`, `getCfgScale()`, `getAttentionConfig()` so the Frame Scheduler can read these without dialect-specific code paths in the runtime.

```cpp
// csrc/ir/include/Mirage/IR/MirageInterfaces.td
def MirageSchedulableOpInterface : OpInterface<"MirageSchedulableOpInterface"> {
  let methods = [
    InterfaceMethod<"Number of denoising steps this op represents.",
                    "int32_t", "getNumDenoisingSteps">,
    InterfaceMethod<"CFG scale used (0 if disabled).",
                    "float", "getCfgScale">
  ];
}
```

---

## 7. Lowering pipeline

Pass order with example commands (`mlir-opt`):

```bash
mirage-opt input.mlir \
  --mirage-canonicalize \
  --mirage-fuse-attention \
  --mirage-step-distill \
  --mirage-cache-bufferize \
  --mirage-to-linalg \
  --mirage-to-triton-kernels \
  --convert-linalg-to-loops \
  --convert-scf-to-cf \
  --convert-vector-to-llvm \
  --convert-func-to-llvm \
  --reconcile-unrealized-casts \
  > out.mlir
```

Each pass has a TableGen entry in `csrc/ir/include/Mirage/Transforms/Passes.td`. Each pass has a `lit/FileCheck` test in `tests/Transforms/`.

---

## 8. Worked example — end-to-end IR

Input (after frontend pass over a small Cosmos-style network):

```mlir
func.func @cosmos_predict_step(
    %latent: tensor<2x60x16x90x60xbf16, #mirage.layout<format="BTCHW", frame_axis=1>>,
    %text_emb: tensor<2x256x4096xbf16>,
    %action_emb: tensor<2x60x32xbf16>,
    %cache: !mirage.cache<bf16, max_frames=64, frame_shape=[16, 90, 60]>,
    %session: !mirage.session,
    %t: i32
) -> tensor<2x60x16x90x60xbf16, #mirage.layout<format="BTCHW", frame_axis=1>> {

  // Read prior latent frames from the session cache.
  %prior = mirage.latent_cache_read %cache[%session], frames = [0, 4]
      : !mirage.cache<bf16, max_frames=64, frame_shape=[16, 90, 60]>
      -> tensor<4x16x90x60xbf16>

  // Single distilled diffusion step (LCM, 8 teacher → 4 student steps).
  %out = mirage.diffusion_step %latent, %t,
      text_cond = %text_emb, action_cond = %action_emb
      : (tensor<2x60x16x90x60xbf16>, i32, tensor<2x256x4096xbf16>, tensor<2x60x32xbf16>)
        -> tensor<2x60x16x90x60xbf16>
  {
  ^bb0(%noisy: tensor<2x60x16x90x60xbf16>):
    // ... denoiser network body (transformer blocks with action_inject) ...
    %injected = mirage.action_inject %noisy, %action_emb,
        mode = #mirage<injection_mode AdaLN>
        : (tensor<2x60x16x90x60xbf16>, tensor<2x60x32xbf16>)
          -> tensor<2x60x16x90x60xbf16>
    %attn = mirage.frame_stream_attention %injected, %injected, %injected,
        window = #mirage.frame_window<size=16, stride=4, causal=true>,
        sparsity = #mirage<sparsity_pattern SVGv2>
        : (tensor<2x60x16x90x60xbf16>, tensor<2x60x16x90x60xbf16>, tensor<2x60x16x90x60xbf16>)
          -> tensor<2x60x16x90x60xbf16>
    // ... etc ...
    "mirage.return"(%attn) : (tensor<2x60x16x90x60xbf16>) -> ()
  }

  // Persist this step's output into the cache for the next frame's attention.
  %cache' = mirage.latent_cache_write %cache[%session], frame = %t, %out
      : !mirage.cache<bf16, max_frames=64, frame_shape=[16, 90, 60]>, tensor<2x60x16x90x60xbf16>

  return %out : tensor<2x60x16x90x60xbf16, #mirage.layout<format="BTCHW", frame_axis=1>>
}
```

After `--mirage-cache-bufferize` + `--mirage-to-triton-kernels` (sketch):

```mlir
func.func @cosmos_predict_step(...) -> ... {
  %prior_view = "mirage.rt.cache_view"(%cache_handle, %session, %c0, %c4)
      : (!mirage.rt.cache_handle, !mirage.rt.session, i32, i32) -> memref<4x16x90x60xbf16>

  call @mirage_rt_diffusion_step(...) : (...) -> ...
  // Inside: calls to Triton kernels:
  //   - mirage_kernel_adaln_fused_bf16_sm90
  //   - mirage_kernel_svg_v2_attn_bf16_sm90
  //   - mirage_kernel_fp8_gemm_dit_sm90
  ...
  call @mirage_rt_cache_write(...)
  return ...
}
```

---

## 9. Effort & timeline

Estimates assume one senior MLIR engineer (ex-IREE / ex-Triton / ex-XLA caliber):

| Phase | Weeks | Deliverable |
|-------|-------|-------------|
| 1 — Dialect skeleton | 2 | Dialect registers; 3 ops (`diffusion_step`, `frame_stream_attention`, `latent_cache_read`) with verifiers; round-trip tests pass. |
| 2 — Complete op surface | 2 | Remaining 6 ops; canonicalizers (`cfg_split/combine`, cache read-after-write); folders. |
| 3 — Linalg lowering | 2 | `mirage-to-linalg` covers `diffusion_step` body, AdaLN action_inject, VAE tokenize/detokenize, cfg_combine. Hooked into bufferization. |
| 4 — Triton lowering | 2 | `mirage-to-triton-kernels` pass; FlashAttn-3 call, SVG-v2 call, fused AdaLN call all working. |
| 5 — Cache bufferization | 1 | `mirage-cache-bufferize` SSA→memref pass; paged runtime calls wired. |
| 6 — Step distillation | 1 | `mirage-step-distill` rewrites; tested with LCM and DMD2 trajectories. |
| 7 — End-to-end on Cosmos | 2 | Compile a real Cosmos Predict 2 2B forward pass through the full pipeline; correctness vs PyTorch within 1e-3 rel error; measure perf vs baseline. |

**Total: ~12 weeks = 3 months for v0.1 of the dialect** (slightly above the 10-week estimate to bake in some end-to-end debugging — always more than you think).

Line-of-code estimate:
- TableGen: ~900 lines.
- C++ verifiers/parsers/folders: ~1,100 lines.
- Passes: ~1,900 lines.
- FileCheck tests: ~1,500 lines.
- Total: ~5,400 lines net new MLIR code, plus integration with kernel library.

---

## 10. Open questions for the dialect author

These need resolution before coding begins (see `ARCHITECTURE.md §12` for cross-cutting ones).

1. **Should `mirage.diffusion_step` always carry its scheduler tail, or split into `diffusion_step` + `scheduler_update` ops?** Recommended: keep them in one op; the scheduler-update sub-graph is small and trivially fused. Splitting hurts pattern-matching for distillation.
2. **Should `latent_cache_read` return a tensor or a memref?** Recommended: tensor (SSA-friendly). Bufferization later promotes to memref view.
3. **Region op semantics for `step_distill`** — should the inner block carry its own SSA values for noise level / timestep, or read them from the parent op? Recommended: read from parent; keeps the region body monomorphic.
4. **Type encoding vs custom type for layouts.** Recommended: encoding attribute (Section 3). Custom types only when SSA semantics differ from tensor.
5. **Cross-dialect canonicalization with StableHLO.** Recommended: run Mirage canonicalizer first, then StableHLO canonicalizer, then Linalg fuser. ADR before changing.

---

## 11. References

- MLIR — Defining a Dialect: <https://mlir.llvm.org/docs/DefiningDialects/>
- MLIR — Op Definition Spec: <https://mlir.llvm.org/docs/DefiningDialects/Operations/>
- MLIR — Pattern Rewrite: <https://mlir.llvm.org/docs/PatternRewriter/>
- MLIR — Dialect Conversion: <https://mlir.llvm.org/docs/DialectConversion/>
- StableHLO: <https://github.com/openxla/stablehlo>
- Linalg: <https://mlir.llvm.org/docs/Dialects/Linalg/>
- TOSA: <https://www.mlplatform.org/tosa/tosa_spec.html>
- IREE: <https://github.com/iree-org/iree>
- IREE Flow/Stream/HAL: <https://iree.dev/developers/design-docs/>
- Triton dialects: <https://github.com/triton-lang/triton/tree/main/include/triton/Dialect>
- Triton MLIR rewrite PR: <https://github.com/triton-lang/triton/pull/1004>
- PJRT: <https://github.com/openxla/xla/tree/main/xla/pjrt>

---

## 12. Conformance & versioning

The `mirage` dialect is **versioned**. v0.1 is the surface above. Breaking changes require an ADR + dialect version bump.

`stablehlo`-style serialization (TableGen-driven, forward/backward compatible) is **deferred to v0.5** — until then, Mirage IR is not a stable serialization format; round-trip is for in-process pipeline only.
