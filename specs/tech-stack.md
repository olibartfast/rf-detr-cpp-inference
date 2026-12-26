# Tech Stack

**Every third-party version is pinned once, in [`versions.env`](../versions.env).** The tables
below name the `versions.env` variable, never its value, so a bump needs no edit here. The
"Pin location" columns name the *consumer* that reads the value, not a second place to edit.

Two loaders read that file:

| Loader | Consumers |
|--------|-----------|
| `cmake/versions.cmake` | Included by `CMakeLists.txt` before `cmake/deps/Deps.cmake`, so every `cmake/deps/packages/*.cmake` interpolates the values. Each pin is a `CACHE STRING`, so `-DTENSORRT_VERSION=…` overrides it. Editing `versions.env` in an **existing** build tree updates the cache on reconfigure — an INTERNAL stamp per pin distinguishes "still the file default" from "overridden with `-D`", so no build directory wipe is needed and no `-D` is clobbered |
| `scripts/versions.sh` | `source`d by `scripts/fetch_dali.sh`, `scripts/generate_dali_pipelines.sh`, `scripts/ci/stage_gpu_headers.sh`, `scripts/run_gate.sh` (for the `environment.txt` provenance record), `scripts/export_trt.sh`, and `gpu-compile.yml` (to derive the CUDA apt coordinates). Never clobbers a value already in the environment, so `TRITON_IMAGE=… ./scripts/fetch_dali.sh` still works |

Five formats cannot read a file — the backend Dockerfiles' `ARG` defaults, `conanfile.txt`,
`deploy/requirements.txt`, the argparse defaults in `deploy/export_*.py`, and the two version
tables in `README.md` (the only prose allowed to state a pinned value). They restate the values,
and `scripts/check_version_sync.sh` (the `Version Sync` job in `lint.yml`) fails the build when a
restatement drifts. Run it after editing `versions.env`.

| Layer | Choice | Version | Notes |
|-------|--------|---------|-------|
| Language | C++20 | — | `CMakeLists.txt:17`; CUDA C++20 for `.cu` (`:252`) |
| Build | CMake | ≥ 3.12 | `CMakeLists.txt:1`; **3.17+** if ExecuTorch falls back to the source build |
| Compiler | Clang 15+ / GCC 12+ | — | CI and Docker use clang-18 |
| Generator | Ninja | — | Optional but assumed by every documented command |
| Testing | GoogleTest | `GTEST_VERSION` | `versions.env`; used by `GTest.cmake`, `conanfile.txt` |
| Benchmarks | Google Benchmark | `GOOGLE_BENCHMARK_VERSION` | `versions.env`; opt-in `-DBENCHMARKS=ON`; covers CPU and GPU preprocessing, the CPU decode path (scoring, top-k, drawing) and segmentation postprocessing |
| Dependencies | apt / conan / vcpkg facade | — | `find_dependency_unified()`, `DEPS_MODE` default `apt` (`cmake/deps/Deps.cmake:6`) |
| Format | clang-format | 18 | `.clang-format`: LLVM base, indent 4, column 120 |
| Static analysis | clang-tidy 18, cppcheck | — | `.clang-tidy`, **enforced**: `WarningsAsErrors: '*'`, so any finding fails the `Clang-Tidy` job; CI excludes `tensorrt_backend.cpp` |
| Export tooling | `rfdetr[onnx]` | `RFDETR_VERSION` | `versions.env`, mirrored into `deploy/requirements.txt`; ONNX opset `ONNX_OPSET_VERSION` |
| LiteRT export converter | `litert-torch` | `LITERT_TORCH_VERSION` | `versions.env`; used by direct LiteRT export and the keypoint reshape adapter |
| Vendored | stb, font8x8 | unversioned | `third_party/` — no install step |

## Inference backends

Exactly one is compiled in.

| Backend | Version | Pin location | Device | Model format |
|---------|---------|--------------|--------|--------------|
| ONNX Runtime (default) | `ONNX_RUNTIME_VERSION` | `versions.env` | **CPU only** | `.onnx` |
| TensorRT | `TENSORRT_VERSION` (11.x only) | `versions.env` | NVIDIA GPU | `.engine`, `.trt`, `.onnx` |
| ExecuTorch | `EXECUTORCH_VERSION` | `versions.env` | CPU (XNNPACK or portable) | `.pte` |
| LiteRT | `LITERT_VERSION` | `versions.env` | CPU | `.tflite` (direct LiteRT export) |

`TENSORRT_VERSION` is the full four-component number. NVIDIA truncates it differently per
artefact, so the loaders *derive* the rest rather than pinning them separately:

| Derived | Form | Derived by | Used for |
|---------|------|-----------|----------|
| `TENSORRT_SHORT_VERSION` | `<major>.<minor>.<patch>` | both loaders | download-URL directory, Conan recipe |
| `TENSORRT_DEB_VERSION` | `<TENSORRT_VERSION>-1+cuda<CUDA_VERSION>` | `versions.sh` only | apt packages CI stages headers from |
| `TRITON_IMAGE`, `TENSORRT_IMAGE` | `nvcr.io/nvidia/{tritonserver,tensorrt}:<NGC_CONTAINER_TAG>-py3` | `versions.sh` only | container-based staging and export |

The TensorRT download name is derived too, by `cmake/deps/packages/TensorRT.cmake`:
`TensorRT-Enterprise-<v>-Linux-x86_64-cuda-<cuda>-Release-external.tar.zst` ("Enterprise" is
NVIDIA's name for standard TensorRT from 11.x, under the same license).

- **ONNX Runtime** downloads the official CPU NuGet package (`Microsoft.ML.OnnxRuntime`) selected from the *target* platform (`CMAKE_SYSTEM_NAME` / `CMAKE_SYSTEM_PROCESSOR`), covering Linux x64/aarch64 and Windows x64/arm64. The package is flat, so the resolver aliases `build/native/include` to `include/` and the platform runtime directory to `lib/`; a supplied `ONNXRUNTIME_ROOTDIR` keeps the same `include/` + `lib/` layout. Other targets require a compatible provided prefix or package-manager build; catalog loading permits them when ONNX Runtime is disabled. It registers no execution provider, so even a CUDA build runs on CPU.
- **TensorRT** implies the CUDA Toolkit series `CUDA_VERSION` pins, which must be installed manually. The backend supports TensorRT 11 only (`NV_TENSORRT_MAJOR < 11` is a compile error, `TENSORRT_VERSION < 11` a configure error). TensorRT 11 is strongly typed only: an `.onnx` build takes the model's own precision (FP16 needs a converted ONNX). Engine I/O must be float32.
- **ExecuTorch** requires a prefix built with `EXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON` (it defaults `OFF`): `.pte` files from rfdetr 1.9.1+ call `aten::linear.out`, registered only by `optimized_native_cpu_ops_lib`. The linked delegate must match the one baked into the `.pte`.

- **LiteRT** uses the native C API with CPU acceleration and a supplied `LITERT_ROOTDIR` SDK prefix. `scripts/fetch_litert.sh` stages official release headers and the matching ai-edge-litert wheel’s native library on Linux. Direct RF-DETR LiteRT export is fixed NCHW float32, batch 1; detection, pose and segmentation. Python is for staging/export, never inference. No automatic source build; `dockerfile.litert` builds the CPU image against the staged prefix.

## Media and GPU stack

| Layer | Choice | Version | Notes |
|-------|--------|---------|-------|
| Media (default) | FFmpeg + SDL2 + stb | unpinned in CMake | pkg-config; conan pins `FFMPEG_VERSION`, `SDL_VERSION` |
| Media (alternative) | OpenCV 4.x | unpinned | `-DUSE_OPENCV=ON`; replaces FFmpeg, SDL2 **and** stb. `OPENCV_VERSION` tracks only the commented swap instruction in `conanfile.txt`, not a live pin |
| GPU preprocessing (default) | CUDA kernel + nvJPEG | `CUDA_VERSION` (nvJPEG ships in the toolkit; no pin of its own) | `-DUSE_CUDA_PREPROCESS=ON`; `CUDA::nvjpeg`, CI installs `libnvjpeg-dev-<cuda>` |
| GPU preprocessing (alternative) | NVIDIA DALI | `DALI_VERSION` (2.x only; CI header staging) | `-DUSE_DALI=ON`, exclusive with the CUDA preprocessor. Staged from `TRITON_IMAGE` (`NGC_CONTAINER_TAG`) via `scripts/fetch_dali.sh` — NVIDIA ships no standalone C++ distribution |
| GPU postprocessing | CUDA Toolkit + CUB | `CUDA_VERSION` | `FindCUDAToolkit`; `CMAKE_CUDA_ARCHITECTURES` defaults to `CUDA_ARCHITECTURES` |

The CUDA preprocessor runs at any resolution. For DALI, only resolutions **432** and **576** have checked-in `.dali` pipelines (`data/dali/`). Others must be regenerated with `./scripts/generate_dali_pipelines.sh <res>`.

## CMake options

| Option | Default | Where |
|--------|---------|-------|
| `USE_ONNX_RUNTIME` | **ON** | `CMakeLists.txt` |
| `USE_TENSORRT` | OFF | `CMakeLists.txt` |
| `USE_EXECUTORCH` | OFF | `CMakeLists.txt` |
| `USE_LITERT` | OFF | `CMakeLists.txt` |
| `LITERT_ROOTDIR` | supplied prefix | `cmake/deps/packages/LiteRT.cmake` |
| `USE_OPENCV` | OFF | `CMakeLists.txt` |
| `EXECUTORCH_DELEGATE` | `xnnpack` (or `portable`) | `CMakeLists.txt` |
| `USE_DALI` | OFF (alternative to `USE_CUDA_PREPROCESS`) | `CMakeLists.txt` |
| `USE_CUDA_PREPROCESS` | OFF | `CMakeLists.txt` |
| `USE_CUDA_POSTPROCESS` | OFF | `CMakeLists.txt` |
| `USE_GPU_PIPELINE` | OFF (enables `USE_CUDA_PREPROCESS`, or DALI if `USE_DALI` is given, plus `USE_CUDA_POSTPROCESS`) | `CMakeLists.txt` |
| `WERROR` | OFF | `CMakeLists.txt` |
| `SANITIZERS` (ASan+UBSan) | OFF | `:66` |
| `STRICT_UBSAN` | OFF | `:67` |
| `THREAD_SANITIZER` | OFF | `:68` |
| `BENCHMARKS` | OFF | `CMakeLists.txt`; benchmark target built from `tests/CMakeLists.txt` when `RFDETR_BUILD_TESTS=ON` |
| `RFDETR_BUILD_TESTS` | ON at top level, OFF when embedded | `CMakeLists.txt`; gates tests, benchmarks, developer tools and GoogleTest discovery |
| `PROFILING` | OFF (frame pointers + debug info on every target, for `perf`/Valgrind call graphs; orthogonal to `CMAKE_BUILD_TYPE`) | `:110` |
| `DEPS_MODE` | `apt` (`apt\|conan\|vcpkg\|auto`) | `cmake/deps/Deps.cmake:6` |
| `DEPS_DEBUG` | OFF | `cmake/deps/Deps.cmake` |
| `RFDETR_VERSIONS_ENV` | `<repo>/versions.env` | `cmake/versions.cmake` |

`CMakePresets.json` provides seven presets: `default`, `debug-sanitizers`, `debug-tsan`, `debug-strict-ubsan`, `debug-valgrind`, `gpu-pipeline` (TensorRT + CUDA preprocess + CUDA postprocess), and `gpu-pipeline-dali` (TensorRT + DALI preprocess + CUDA postprocess). ExecuTorch and OpenCV require explicit options. Public headers live under `include/rfdetr/` (with legacy forwarding headers under `include/`), implementation domains under `src/{core,media,video,backends,gpu}/`, the app and CLI under `apps/`, and tests/tools under `tests/` and `tools/`; CMake targets are defined per area while build artifacts remain at the `build/` root.

## Constraints

These are enforced at configure time or by the runtime — not style preferences.

- Exactly one of `USE_ONNX_RUNTIME` / `USE_TENSORRT` / `USE_EXECUTORCH` / `USE_LITERT`. Two is a `FATAL_ERROR`.
- The three sanitizer modes are mutually exclusive. Valgrind needs a plain Debug build — ASan and TSan conflict with it.
- `USE_CUDA_PREPROCESS`, `USE_DALI` and `USE_CUDA_POSTPROCESS` require the TensorRT backend. Any of them with ONNX Runtime is a `FATAL_ERROR`.
- `USE_CUDA_PREPROCESS` and `USE_DALI` are alternative GPU preprocessors. Both together is a `FATAL_ERROR`.
- `--gpu-postprocess` additionally requires `--segmentation`.
- **CI runners have no GPU.** `gpu-compile.yml` *compiles* the TensorRT, DALI, nvJPEG and CUDA paths under `-DWERROR=ON` against headers-only prefixes, but nothing links and nothing runs there; ExecuTorch is not built by CI at all. Behaviour — parity, sanitizers, benchmarks — you **must** verify manually: see [AGENTS.md](../AGENTS.md).

## CI coverage

| Workflow | Jobs |
|----------|------|
| `ci.yml` — Build & Test | Build & Unit Tests (+ benchmarks), LiteRT CPU Build & Unit Tests, Sanitizers (ASan+UBSan), ThreadSanitizer, Valgrind Memcheck |
| `lint.yml` — C++ Lint & Build | Version Sync (`scripts/check_version_sync.sh`), Format Check, Clang-Tidy (warnings are errors), Cppcheck, Build with Strict Warnings (`-DWERROR=ON`) |
| `gpu-compile.yml` — GPU Backend Compile | Compile-only matrix, `-DWERROR=ON`: TensorRT alone, +CUDA preprocess, +DALI preprocess, +CUDA postprocess, full pipeline (CUDA), full pipeline (DALI), all against the pinned `TENSORRT_VERSION`/`DALI_VERSION` headers and the `CUDA_VERSION` toolkit; the TensorRT entry also checks that both preprocessors together fail at configure. Builds `rfdetr_inference_lib` only — the staged shared objects are stubs, so no target that links is reachable |
| `deps-modes.yml` — Dependency Modes | `workflow_dispatch` only; matrix over apt / conan / vcpkg |

All three push/PR workflows (`ci.yml`, `lint.yml`, `gpu-compile.yml`) trigger on `master` and `develop`. Integration tests are not run by CI.

## Bumping a version

1. Edit the one line in `versions.env`.
2. Run `./scripts/check_version_sync.sh`. It reports the restatements that must follow — the
   backend Dockerfile `ARG` defaults, `conanfile.txt`, `deploy/requirements.txt`, the `deploy/export_*.py`
   opset, and the README version tables — and fails until they match.
3. Nothing else: `docs/`, `specs/` and the rest of the README name the variable, not the value.
   Only prose that describes *behaviour* tied to a version (a removed API, a changed default)
   needs reading when the major changes.

## Known pin duplications

- The README version tables restate `versions.env` for readers at a glance; `AGENTS.md`
  requires them, and `check_version_sync.sh` verifies them. No other prose states a pinned value.
- The root [`VERSION`](../VERSION) file declares `0.7.3`; CMake's `project()` reads it, and
  `vcpkg.json`, the README badge/link and the latest released `CHANGELOG.md` heading agree
  (`check_version_sync.sh` verifies them). This is a *project* version, not a dependency pin, so
  `versions.env` does not cover it.
- `dockerfile.trt` forwards `--build-arg TENSORRT_VERSION` to CMake as `-DTENSORRT_VERSION`, because the TensorRT shim directory it creates must match what CMake looks for. Any future build arg that names a pin needs the same forwarding.
- `scripts/run_gate.sh` defaults `CUDA_ARCH=89` rather than the build default
  `CUDA_ARCHITECTURES=86`. Deliberate, and not a pin: the value is a property of whichever
  card the gate runs on, so it stays out of `versions.env`. `specs/rented-gpu-runbook.md`
  carries the card-to-arch table and expects it to be set per run.
