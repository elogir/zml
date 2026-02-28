# Exploration: Adding IREE/XLA Support to ZML

## 1. Current Architecture

ZML is a Zig-based ML inference stack with a clean layered architecture:

```
User Code (Zig)
    ↓
[zml API] — Tensor, Ops, NN ops
    ↓
[MLIR Module Building] — mlir/, dialects/, stablehlo
    ↓
[PJRT Compilation] — pjrtx.zig serializes StableHLO → PJRT compile
    ↓
[Platform Runtime] — platforms/{cpu,cuda,rocm,tpu,neuron}
    ↓
[PJRT Plugin (.so)] — dlopen("libpjrt_<backend>.so") → GetPjrtApi()
    ↓
[Hardware Execution]
```

### Key Integration Points

- **`platforms/platforms.zig`**: Registry of `Platform` enum variants, `load()` dispatches to per-platform loader, `isEnabled()` checks compile-time flags.
- **`platforms/<backend>/<backend>.zig`**: Each platform loads a PJRT `.so` via `pjrt.Api.loadFrom(path)` using Bazel runfiles.
- **`platforms/BUILD.bazel`**: `PLATFORMS` dict controls which platforms exist; `bool_flag` + `config_setting` enable conditional compilation via `--@zml//platforms:<name>=true`.
- **`platforms/<backend>/<backend>.bzl`**: Bazel module extension that downloads prebuilt PJRT plugin `.so` files (from `github.com/zml/pjrt-artifacts` releases).
- **`platforms/<backend>/BUILD.bazel`**: Defines `cc_library` with `defines = ["ZML_RUNTIME_<NAME>"]` plus sandbox directory with the `.so` file.
- **`zml/platform.zig`**: `Platform` struct holds `pjrt_api`, `pjrt_client`, devices, memories. `CompilationOptions` has XLA-specific flags.
- **`zml/pjrtx.zig`**: Serializes MLIR module to StableHLO portable artifact, then calls `pjrt.Client.compile()`.
- **`pjrt/pjrt.zig`**: Zig bindings over PJRT C API. `Api.loadFrom()` does `dlopen` + `dlsym("GetPjrtApi")`.

### How a New Platform Gets Added (Pattern from existing platforms)

1. Create `platforms/<name>/` directory with:
   - `<name>.zig` — `isEnabled()` + `load()` functions
   - `<name>.bzl` — Bazel extension to download prebuilt `.so`
   - `BUILD.bazel` — `cc_library` with define, sandbox, `zig_library`
2. Add to `platforms/BUILD.bazel` `PLATFORMS` dict
3. Add to `platforms/platforms.zig` — import + enum variant + switch arms
4. Add to `zml/platform.zig` — `Target` (auto-derived from `platforms.Platform`), `Memory.isOfKind()`, `auto()` ordering
5. Add to `MODULE.bazel` — `use_extension` + `use_repo` for the Bazel extension
6. Optionally add `CreateOptions` fields

---

## 2. IREE Overview

[IREE](https://iree.dev/) (Intermediate Representation Execution Environment) is an MLIR-based end-to-end compiler and runtime for ML models. It has several properties that make it interesting for ZML:

- **Vulkan backend**: Enables ML inference on any Vulkan-capable GPU (AMD, Intel, NVIDIA, mobile, etc.)
- **Lightweight runtime**: Can be as small as ~30KB in bare-metal environments
- **Multiple backends**: CPU (via LLVM), CUDA, ROCm, Vulkan/SPIR-V, Metal
- **StableHLO input**: Accepts StableHLO (same IR that ZML already produces)
- **PJRT plugin**: Has an experimental PJRT plugin at [`integrations/pjrt/`](https://github.com/iree-org/iree/tree/main/integrations/pjrt)

### IREE PJRT Plugin Status

- Located at `iree-org/iree/integrations/pjrt/`
- Supports backends: **CPU**, **CUDA**, **ROCm**, **Vulkan** (source directories exist for all four)
- Uses CMake build system (not Bazel)
- Exposes `GetPjrtApi()` entry point — same as all PJRT plugins
- As of IREE v3.10.0 (Feb 2025): memory APIs, logging, latest PJRT API version
- **No prebuilt binaries** — must be built from source
- **Experimental** — actively developed but not production-hardened

---

## 3. Integration Approaches

### Approach A: IREE via PJRT Plugin (Recommended)

Since ZML's entire runtime is built around PJRT, the most natural integration path is using IREE's PJRT plugin.

**How it works:**
- IREE's PJRT plugin implements the standard PJRT C API
- It accepts StableHLO input (same format ZML already produces)
- Internally it uses `iree-compile` to lower StableHLO → IREE bytecode (`.vmfb`)
- Then uses the IREE runtime to execute on the target backend
- All of this is transparent to ZML — it just sees a PJRT API

**Pros:**
- Minimal changes to ZML (~100-200 lines of new code)
- Follows the exact same pattern as existing platforms
- Entire compilation pipeline (MLIR → StableHLO → PJRT) is reused
- Vulkan support comes "for free" via the IREE Vulkan PJRT plugin

**Cons:**
- IREE PJRT plugin is still experimental
- No prebuilt `.so` binaries — ZML would need to build them (or set up a CI job)
- PJRT API version compatibility may drift between XLA's PJRT headers (used by ZML) and IREE's implementation
- Some PJRT extensions ZML uses (FFI, GPU, stream, memory) may not be implemented in IREE's plugin

### Approach B: Direct IREE Runtime Integration

Instead of going through PJRT, integrate the IREE C runtime API directly.

**How it works:**
- Add `iree-compile` as a build tool to convert StableHLO → `.vmfb` files
- Use IREE's C API (`iree_vm_invoke`, `iree_hal_buffer_view_*`, etc.) to load and execute `.vmfb` files
- Create a new runtime abstraction layer that sits alongside (not inside) the PJRT path

**Pros:**
- Full access to all IREE features (fine-grained control, deployment options)
- Not dependent on the experimental PJRT plugin
- More lightweight — IREE runtime is much smaller than XLA
- Better suited for embedded/edge deployment scenarios

**Cons:**
- Major architectural change — ZML is deeply coupled to PJRT
- Would require an abstraction layer above PJRT (currently hardcoded everywhere)
- Much more code to write: buffer management, device handling, compilation, execution
- Every `.zig` file that references `pjrt.*` types would need to be generalized
- Significantly higher maintenance burden

### Approach C: IREE Compiler Only (Offline Compilation)

Use IREE's compiler to produce `.vmfb` files offline, then use a thin Zig wrapper around the IREE C runtime to execute them.

**Pros:**
- Separates compilation from execution
- Very lightweight runtime footprint
- Good for deployment scenarios where models are pre-compiled

**Cons:**
- Doesn't integrate with ZML's JIT compilation model
- Requires a completely separate execution path
- Limited benefit for the "interactive development" workflow ZML targets

---

## 4. Recommended Plan: Approach A (IREE via PJRT Plugin)

### Step 1: Build IREE PJRT Plugin Libraries

Build the IREE PJRT plugin for the desired backends:

```bash
# Clone IREE
git clone https://github.com/iree-org/iree.git
cd iree/integrations/pjrt

# Build CPU plugin
cmake -B build-cpu -G Ninja \
  -DIREE_PJRT_BACKEND=cpu \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu

# Build Vulkan plugin
cmake -B build-vulkan -G Ninja \
  -DIREE_PJRT_BACKEND=vulkan \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan
```

Produce `libpjrt_iree_cpu.so` and `libpjrt_iree_vulkan.so`.

### Step 2: Host Prebuilt Binaries

Create a release on `github.com/zml/pjrt-artifacts` (or a new repo) with:
- `pjrt-iree-cpu_linux-amd64.tar.gz`
- `pjrt-iree-vulkan_linux-amd64.tar.gz`
- (future: darwin, arm64 variants)

### Step 3: Add Platform Files

**3a. `platforms/iree/iree.zig`**
```zig
const pjrt = @import("pjrt");
// ...

pub fn isEnabled() bool {
    return @hasDecl(c, "ZML_RUNTIME_IREE");
}

pub fn load(allocator: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
    if (comptime !isEnabled()) return error.Unavailable;
    // Load libpjrt_iree_<variant>.so from sandbox
    const r = try bazel.runfiles(io, bazel_builtin.current_repository);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try r.rlocation("zml/platforms/iree/sandbox/lib", &path_buf) orelse return error.FileNotFound;
    var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "libpjrt_iree.so" });
    var future = io.async(pjrt.Api.loadFrom, .{path});
    return future.await(io);
}
```

**3b. `platforms/iree/iree.bzl`** — Bazel extension to download prebuilt `.so`

**3c. `platforms/iree/BUILD.bazel`** — cc_library with `ZML_RUNTIME_IREE` define

### Step 4: Wire Up the Platform

**4a. `platforms/BUILD.bazel`**: Add `"iree": False` to `PLATFORMS` dict

**4b. `platforms/platforms.zig`**: Add `iree` import + enum variant + switch arms

**4c. `zml/platform.zig`**:
- `Memory.isOfKind()`: Add `.iree => return true` (or handle IREE memory kinds)
- `auto()`: Add `.iree` to the target ordering (between .rocm and .cpu)

**4d. `MODULE.bazel`**: Add `use_extension` for the IREE Bazel module

### Step 5: Handle IREE-Specific Concerns

- **PJRT API version mismatch**: IREE's PJRT plugin may implement a different PJRT API version than what ZML's `pjrt.zig` bindings expect. Need to verify compatibility.
- **Compilation options**: IREE accepts different flags than XLA. The `CompilationOptions` struct in `platform.zig` currently has XLA-specific fields (`xla_dump_to`, `xla_dump_fusion_visualization`). IREE would need its own options (passed via `IREE_PJRT_IREE_COMPILER_OPTIONS` env var or PJRT named values).
- **StableHLO version**: ZML uses `stablehlo.smallerVersion()` to negotiate the StableHLO version. IREE's PJRT plugin should report its supported version via `stablehloCurrentVersion()`.
- **Missing extensions**: ZML uses several PJRT C API extensions (FFI, GPU, stream, layouts, memory descriptions, profiler, raw buffer, triton). IREE likely doesn't implement all of these. Need to handle gracefully.

---

## 5. Estimated Effort

| Component | Files to Create/Modify | Complexity |
|-----------|----------------------|------------|
| Build IREE PJRT plugin `.so` files | External (CI/build script) | Medium |
| Host prebuilt binaries | Release artifacts | Low |
| `platforms/iree/iree.zig` | 1 new file (~50 lines) | Low |
| `platforms/iree/iree.bzl` | 1 new file (~30 lines) | Low |
| `platforms/iree/BUILD.bazel` | 1 new file (~40 lines) | Low |
| `platforms/BUILD.bazel` | 1 line change | Trivial |
| `platforms/platforms.zig` | ~10 lines | Low |
| `zml/platform.zig` | ~5 lines | Low |
| `MODULE.bazel` | ~5 lines | Low |
| PJRT version compatibility testing | Investigation | Medium |
| IREE-specific compilation options | `platform.zig` additions | Low |
| **Total new ZML code** | ~150-200 lines | **Low** |

---

## 6. Key Risks and Open Questions

1. **PJRT API version compatibility**: ZML's `pjrt.zig` bindings are generated from XLA's PJRT C API headers. IREE's PJRT plugin bundles its own copy of these headers. If the versions diverge, function pointers may not align. **Mitigation**: Check IREE's PJRT API version at load time; pin to compatible IREE release.

2. **IREE PJRT plugin maturity**: The plugin is explicitly labeled "experimental". It may not handle all StableHLO operations that ZML emits, or may have bugs in buffer management. **Mitigation**: Start with CPU backend (simplest); run ZML's test suite against IREE; report issues upstream.

3. **No prebuilt binaries**: Unlike XLA PJRT plugins (hosted on `zml/pjrt-artifacts`), IREE PJRT plugins must be built from source. **Mitigation**: Set up CI to build and publish artifacts, similar to what ZML already does for XLA plugins.

4. **Missing PJRT extensions**: ZML's BUILD.bazel for `pjrt` depends on many PJRT extension headers (FFI, GPU, stream, layouts, etc.). IREE may not implement these. **Mitigation**: The PJRT API handles this via `struct_size` — if a method offset exceeds `struct_size`, it's not available. ZML already checks this in `Api.innerCall()`.

5. **Vulkan-specific considerations**: IREE's Vulkan backend may have limitations (e.g., specific SPIR-V capabilities required, max buffer sizes, precision differences). **Mitigation**: Test with real models; document known limitations.

6. **IREE compiler dependency**: Unlike XLA (where compilation happens inside the PJRT plugin), IREE's PJRT plugin may need the `iree-compile` tool available at runtime. The plugin takes a "hard dependency on the IREE runtime and a dynamic dependency on the IREE compiler." **Mitigation**: Bundle `iree-compile` alongside the `.so` in the sandbox directory.

---

## 7. Implementation Order

If proceeding with implementation:

1. **Phase 1 — Proof of Concept**: Build IREE CPU PJRT plugin manually. Create `platforms/iree/` directory. Run ZML's MNIST example against IREE CPU backend. Validate StableHLO compilation works end-to-end.

2. **Phase 2 — Vulkan Support**: Build IREE Vulkan PJRT plugin. Add Vulkan device detection (check for `/dev/dri/renderD*` or Vulkan ICD). Test with real models.

3. **Phase 3 — CI & Binary Hosting**: Set up CI job to build IREE PJRT plugins for linux-amd64. Publish to `pjrt-artifacts` or similar. Add to ZML's release process.

4. **Phase 4 — Polish**: Handle IREE-specific compilation options. Add documentation. Test on multiple GPU vendors. Handle edge cases.

---

## 8. Alternative Future Direction: Direct IREE Runtime

For a future where ZML wants to support deployment scenarios beyond what PJRT provides (bare-metal, embedded, WebAssembly, mobile), a direct IREE runtime integration (Approach B) would be valuable. This would require:

1. Abstracting the `Platform`/`Exe` types to not be PJRT-specific
2. Adding an IREE runtime backend alongside PJRT
3. Supporting offline compilation (StableHLO → `.vmfb`)
4. Using IREE's C API for buffer management and execution

This is a significantly larger effort (~1000+ lines, architectural changes) but would unlock capabilities that PJRT alone cannot provide (especially embedded deployment and Vulkan on mobile).

---

## Sources

- [IREE Project](https://iree.dev/)
- [IREE PJRT Plugin](https://github.com/iree-org/iree/tree/main/integrations/pjrt)
- [IREE C API Reference](https://iree.dev/reference/bindings/c-api/)
- [IREE VM Invocation Header](https://github.com/iree-org/iree/blob/main/runtime/src/iree/vm/invocation.h)
- [IREE HAL API Header](https://github.com/iree-org/iree/blob/main/runtime/src/iree/hal/api.h)
- [IREE Simple Embedding Samples](https://github.com/iree-org/iree/tree/main/samples/simple_embedding)
- [IREE Vulkan Deployment Guide](https://iree.dev/guides/deployment-configurations/gpu-vulkan/)
- [PJRT Integration Guide (OpenXLA)](https://openxla.org/xla/pjrt/pjrt_integration)
- [PJRT Plugin RFC](https://github.com/openxla/community/blob/main/rfcs/20230123-pjrt-plugin.md)
- [Google Blog: PJRT Simplifying ML Hardware Integration](https://opensource.googleblog.com/2023/05/pjrt-simplifying-ml-hardware-and-framework-integration.html)
- [Eerie: Rust IREE Bindings](https://github.com/gmmyung/eerie)
- [ZML PJRT Artifacts Releases](https://github.com/zml/pjrt-artifacts/releases)
