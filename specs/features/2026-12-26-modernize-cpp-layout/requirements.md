# Modernize C++ project layout

## Scope

Apply the layout findings from the `modernize-cpp-project-layout` review while preserving behavior,
target names, presets, and the existing build artifact paths used by Dockerfiles, scripts, and docs.

| In | Paths |
|---|---|
| Public header boundary | new `include/rfdetr/` tree, legacy forwarding headers under `include/` |
| Responsibility-based sources | `src/core/`, `src/media/`, `src/video/`; `src/backends/` and `src/gpu/` stay |
| Application and CLI split | `apps/inference_app.cpp`, `apps/cli_options.{hpp,cpp}`, `apps/CMakeLists.txt` |
| Tests/tools/support | `tests/support/`, `tools/gpu_parity_fixture_gen.cpp`, `tools/CMakeLists.txt`, `tests/CMakeLists.txt` |
| CMake orchestration | root `CMakeLists.txt`, `src/CMakeLists.txt`, project-scoped sanitizer/profiling flags, `RFDETR_BUILD_TESTS` |
| GPU boundary | `RFDETRInference` GPU state behind PImpl (no GPU headers in public header) |
| Tooling/docs/hygiene | lint/format/cppcheck paths, AGENTS, README, docs, active specs, tracked output removal, root scripts |

Out: changing target names, harness flags, tensor contracts, backend SDK behavior, install/export
packaging rules, or implementing the `modernize-cpp-boundaries` backend-header PImpl handoff beyond
the GPU state needed by the public boundary.

## Decisions

| Decision | Reason |
|---|---|
| Public headers use `include/rfdetr/` with `<rfdetr/...>` includes | Makes the consumer contract explicit and removes `src/` from `PUBLIC` include directories. |
| Legacy forwarding headers under `include/` for documented public spellings | Keeps existing downstream `#include "rfdetr_inference.hpp"` and related public includes compiling during migration. |
| GPU state behind `RFDETRInference::GpuState` PImpl | Prevents `include/rfdetr/rfdetr_inference.hpp` from transitively exposing `gpu/*.hpp` while keeping public GPU method signatures unchanged. |
| Internal headers stay under `src/` beside implementations | White-box tests get a private `src/` include root; internals are not promoted into `include/rfdetr/`. |
| `cli_options` becomes internal `rfdetr_cli` static target | Keeps CLI parsing out of the reusable inference library while preserving unit test coverage. |
| `tests/support/` holds shared test helpers; `MockDeviceBackend` split from GTest macro | Removes cross-directory relative includes and lets benchmarks link without GoogleTest. |
| Flat artifact paths preserved with output directory properties | `build/inference_app`, `build/unit_tests`, `build/integration_tests`, `build/benchmarks`, `build/gpu_parity_gen` and static libraries remain where Docker/CI/scripts expect them. |
| Tests/tools gated by `RFDETR_BUILD_TESTS`; GTest only discovered when enabled | Allows embedding and Docker builds to disable test dependencies cleanly; default remains ON at top level. |
| Sanitizer/profiling flags target-scoped | Stops project flags from being applied to FetchContent dependencies. |

## Context

- Root `CMakeLists.txt` previously defined all targets and used `${CMAKE_SOURCE_DIR}` throughout.
- `src/rfdetr_inference.hpp` conditionally included `gpu/*.hpp` for private GPU members.
- `tests/integration/integration_test_rfdetr_inference.cpp` wrote temporary files into tracked `data/`.
- `output_image.jpg` was tracked despite being in `.gitignore`.
- Historical `specs/features/` records and `CHANGELOG.md` history are left unchanged; active docs and
  tooling are updated in the same change.
