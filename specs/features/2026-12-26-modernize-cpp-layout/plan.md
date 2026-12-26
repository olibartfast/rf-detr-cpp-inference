# Plan — Modernize C++ project layout

Numbered groups are ordered so the tree remains buildable after the complete migration commit. No
task requires a GPU; GPU compile checks use staged headers where available.

## 1. Specification and baseline

1. Write `requirements.md`, `plan.md` and `validation.md` under
   `specs/features/2026-12-26-modernize-cpp-layout/`.
2. Record baseline targets, CTest list, and artifact paths from the current `build/` tree.

## 2. Public/internal header boundary and source domains

3. `git mv` public headers to `include/rfdetr/`: `rfdetr_types.hpp`, `media.hpp`,
   `rfdetr_inference.hpp`, `video_pipeline.hpp`, `backends/inference_backend.hpp`.
4. Add legacy forwarding headers under `include/` for the documented public spellings and
   `include/backends/inference_backend.hpp`.
5. `git mv` internal implementation units to `src/core/` (`rfdetr_inference.cpp`,
   `processing_utils.{hpp,cpp}`), `src/media/` (`media.cpp`, `exif_orientation.{hpp,cpp}`,
   `display.{hpp,cpp}`) and `src/video/` (`video_pipeline.cpp`, `video_reader.{hpp,cpp}`,
   `video_writer.{hpp,cpp}`).
6. Move GPU implementation state in `src/core/rfdetr_inference.cpp` behind
   `RFDETRInference::GpuState`; remove GPU includes and members from the public header and add an
   out-of-line destructor.
7. Update all public and internal includes to `<rfdetr/...>` and src-root-relative internal paths.
8. Move `src/main.cpp` and `src/cli_options.{hpp,cpp}` to `apps/`; update includes.

## 3. Tests, tools, support

9. `git mv` `tests/unit/gpu_parity_fixture_gen.cpp` to `tools/gpu_parity_fixture_gen.cpp`.
10. `git mv` `mock_backend.hpp`, `gpu_parity_fixtures.hpp`, and `gpu_test_utils.hpp` to
    `tests/support/`; split `MockDeviceBackend` into `tests/support/mock_device_backend.hpp` without
    GoogleTest; update includes in tests and benchmarks.
11. Use a temporary directory in `tests/integration/integration_test_rfdetr_inference.cpp` instead
    of writing fixtures under `data/`.
12. Update white-box tests to use canonical public includes and private support/src include roots.

## 4. CMake split and build hygiene

13. Rewrite root `CMakeLists.txt` as orchestration; add `RFDETR_BUILD_TESTS` (ON top-level, OFF
    embedded), scope sanitizer/profiling flags to project targets via a helper, remove source-tree
    `data/` directory creation and `CMAKE_SOURCE_DIR` uses in favor of `PROJECT_SOURCE_DIR`.
14. Add `src/CMakeLists.txt` (`rfdetr_inference_lib`, alias `rfdetr::inference_lib`, private links),
    `apps/CMakeLists.txt` (`rfdetr_cli`, `inference_app`), `tests/CMakeLists.txt` (unit, integration,
    benchmarks, CTest, Valgrind), `tools/CMakeLists.txt` (`gpu_parity_gen`). Preserve artifact paths
    with `*_OUTPUT_DIRECTORY` properties; remove GTest link from benchmarks.
15. Add missing self-contained includes in public headers.

## 5. Tooling, documentation, hygiene

16. Update `.clang-tidy`, `.pre-commit-config.yaml`, `.github/workflows/lint.yml`,
    `scripts/scoreboard.sh`.
17. Update active docs/specs: `AGENTS.md`, `README.md`, `docs/advanced-usage.md`,
    `docs/architecture.md`, `docs/development.md`, `docs/export.md`, `specs/mission.md`,
    `specs/tech-stack.md`, `specs/gpu-pipeline.md`, `deploy/dali/generate_preprocess_pipeline.py`,
    `scripts/check_display.sh`, `tests/data/gpu_parity/README.md`, `CHANGELOG.md`.
18. Remove tracked `output_image.jpg`; move `export_trt.sh` to `scripts/` and delete obsolete
    `build_trt.sh`; update references and `.dockerignore`.

## 6. Validation

19. Clean configure/build/ctest with default preset; compare target list and artifact paths against
    baseline.
20. Run version sync, format check, clang-tidy, cppcheck, and Python tests.
21. Compile LiteRT and TensorRT/DALI configurations locally where SDK headers/packages allow; record
    any unavailable check as `UNRUN`.
22. Verify no stale source paths in active docs/tooling, `git diff --check`, fill `validation.md`,
    merge to `develop` and delete the branch.
