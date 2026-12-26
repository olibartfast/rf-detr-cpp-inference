# Validation — Modernize C++ project layout

Every tolerance is a number. Anything not run is reported as `UNRUN` with the reason, never implied
to pass.

Environment: Linux x86-64, no NVIDIA GPU. GCC 15.2.0; `clang-format`/`clang-tidy` 18.1.8 via
`uvx`; `cppcheck` 2.19.0; CUDA Toolkit 13.0 (`nvcc` 13.0.88); staged TensorRT 11.2.1.2 and DALI 2.2.0
headers; LiteRT 2.3.0 staged at `/tmp/rfdetr-litert-prefix`; ONNX Runtime 1.28.0.

## Baseline

- [x] Pre-migration `build/`: 11 CTest entries (`OnnxRuntimeCatalog-*` ×9, `UnitTests`,
      `IntegrationTests`), targets `inference_app`, `unit_tests`, `integration_tests`,
      `gpu_parity_gen`, `rfdetr_inference_lib`, artifacts at `build/<target>`.
- [x] Post-migration `build/` with `-DBENCHMARKS=ON`: 11/11 tests, same artifact paths plus
      `benchmarks`; static libs at `build/librfdetr_inference_lib.a` and
      `build/librfdetr_cli.a`.

## Automated — no GPU

- [x] `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
      -DBENCHMARKS=ON` + `cmake --build build --parallel` — all targets built.
- [x] `ctest --test-dir build --output-on-failure` — 11/11 passed (0.22 s).
- [x] `./build/benchmarks --benchmark_min_time=0.01s --benchmark_filter='BM_(Sigmoid|CxCyWhToXyxy)'`
      — ran, benchmarks build without GoogleTest.
- [x] `./scripts/check_version_sync.sh` — all pins agree.
- [x] `./scripts/check_dockerfile_parity.sh` — 5 shared blocks agree across all 4 Dockerfiles.
- [x] `find include src apps tests -name '*.cpp' -o -name '*.hpp' | xargs clang-format-18
      --dry-run --Werror` (18.1.8) — clean.
- [x] `find include src apps -name '*.cpp' ! -name 'tensorrt_backend.cpp' | xargs clang-tidy-18
      -p build` (18.1.8) — no diagnostics; 553 403 non-user-code warnings suppressed, 6 NOLINT.
- [x] `cppcheck --enable=all --check-level=exhaustive --std=c++20 --suppress=missingIncludeSystem
      --suppress=unmatchedSuppression --suppress=unusedFunction --error-exitcode=1
      -I include -I src -I apps include/ src/ apps/` (2.19.0) — no findings.
- [x] `python3 tests/python/test_export_scripts.py -q` — 7/7 passed.
- [x] Public headers compile standalone with `g++ -std=c++20 -fsyntax-only -I include`:
      `rfdetr/{rfdetr_types,media,rfdetr_inference,video_pipeline,backends/inference_backend}.hpp`
      and legacy shims `rfdetr_inference.hpp`, `media.hpp`, `video_pipeline.hpp`,
      `rfdetr_types.hpp`, `backends/inference_backend.hpp` — all pass.
- [x] `-DRFDETR_BUILD_TESTS=OFF` clean configure/build in `/tmp/opencode/build-notests`: GTest is
      not discovered, `inference_app` and `librfdetr_inference_lib.a` build at the build root.
- [x] Embedded subproject configure (`add_subdirectory(... rfdetr)`): `RFDETR_BUILD_TESTS`
      defaults `OFF`, `rfdetr::inference_lib` alias links an external consumer, and
      `inference_app`/`librfdetr_inference_lib.a` land under the subproject binary dir.
- [x] `bash -n scripts/export_trt.sh scripts/check_display.sh scripts/scoreboard.sh` — syntax clean.
- [x] `git diff --check` — clean.

## Optional configurations / compile checks

- [x] LiteRT build: `cmake -S . -B build-litert -DUSE_ONNX_RUNTIME=OFF -DUSE_LITERT=ON
      -DLITERT_ROOTDIR=/tmp/rfdetr-litert-prefix` + build + `ctest` — 11/11 passed.
- [x] TensorRT + DALI library compile with staged headers (`-DUSE_TENSORRT=ON -DUSE_DALI=ON
      -DRFDETR_BUILD_TESTS=OFF`) — `rfdetr_inference_lib` built, including the new GPU PImpl.
- [x] CUDA C++ branches syntax-checked with `g++ -std=c++20 -fsyntax-only
      -DUSE_CUDA_PREPROCESS -DUSE_CUDA_POSTPROCESS -I include -I src -I /usr/local/cuda/include`
      on `src/core/rfdetr_inference.cpp`, `src/gpu/gpu_context.cpp`, `src/gpu/jpeg_decoder.cpp` —
      pass.
- [ ] Full NVCC `.cu` compile — `UNRUN`: CMake rejects the local CUDA 13.0 `nvcc` + GCC 15
      combination while compiling the compiler-id probe (`bits/mathcalls.h:206` `rsqrt`
      exception-specification conflict in CUDA's `math_functions.h`). `gpu-compile.yml` covers
      CUDA and CUB compilation in CI on its pinned toolchain.
- [ ] GPU runtime tests — `UNRUN` (no CUDA device; compile-only environment).
- [ ] Docker image builds — `UNRUN` (no Dockerfile or build-argument change; artifact path
      `build/inference_app` preserved and checked in CMake output).

## Documentation and hygiene

- [x] Active tooling paths updated: `.clang-tidy`, `.pre-commit-config.yaml`,
      `.github/workflows/lint.yml`, `scripts/scoreboard.sh`.
- [x] Active docs/specs updated: `AGENTS.md`, `README.md`, `docs/advanced-usage.md`,
      `docs/development.md`, `docs/export.md`, `specs/mission.md`, `specs/tech-stack.md`,
      `specs/gpu-pipeline.md`, `specs/roadmap.md`, `specs/rented-gpu-runbook.md`,
      `deploy/dali/generate_preprocess_pipeline.py`, `scripts/check_display.sh`,
      `tests/data/gpu_parity/README.md`; historical `specs/features/` and CHANGELOG history left
      unchanged.
- [x] Tracked `output_image.jpg` removed; `export_trt.sh` moved to `scripts/` and parameterized;
      obsolete `build_trt.sh` removed; `.dockerignore` and `.gitignore` cleaned.

## Definition of done

- [x] `CHANGELOG.md` updated.
- [x] Active docs and tooling contain no stale moved-path references.
- [x] Branch merged to `develop` and deleted.
