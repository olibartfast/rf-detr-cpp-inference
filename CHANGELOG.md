# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Validation records live in `specs/features/`, not here.

## [Unreleased]

## [v0.7.3] - 2026-12-27

### Added
- Root `VERSION` file as the project version source, read by CMake and checked against the latest `CHANGELOG.md` release plus `vcpkg.json`, the README badge/link and `specs/tech-stack.md` by `scripts/check_version_sync.sh`.

### Changed
- Export tooling aligned with [RF-DETR 1.14.1](https://github.com/roboflow/rf-detr/releases/tag/1.14.1), including [1.14.0](https://github.com/roboflow/rf-detr/releases/tag/1.14.0) and [1.13.2](https://github.com/roboflow/rf-detr/releases/tag/1.13.2); Python 3.11+ is now required for export, and the exported tensor contract is unchanged.
- Project layout modernized: public headers under `include/rfdetr/` with legacy forwarding shims, responsibility-based source folders, `apps/` and `tools/`, per-area CMake files with `RFDETR_BUILD_TESTS`, and unchanged `build/<target>` artifact paths.

### Fixed
- Backend and GPU feature definitions reach the CLI, application and tests after the layout split, restoring GPU CLI flags and backend-specific test compilation.
- GPU parity integration test matches detections by class and nearest location instead of output order, so DALI preprocessing that reorders near-tied scores still passes.
- The GPU parity unit test includes the DALI preprocessor header directly after the public header stopped exposing GPU internals.
- ExecuTorch runtime, optimized op library and XNNPACK delegate link options propagate to consumers again, restoring delegate and kernel self-registration for `.pte` inference after the layout split.
- The `run_tests` build target runs CTest from the build directory instead of silently finding no tests in the source directory.
- Editing the root `VERSION` file reconfigures existing CMake build trees.
- Integration tests auto-detect the model resolution instead of forcing 224, fixing LiteRT fixed-shape failures and making `EmptyLabelFile` exercise label-file handling.
- `scripts/run_gate.sh` reports skipped GPU parity tests as `UNRUN` and resolves relative model paths when running integration tests from the repository root.
- Formatting, clang-tidy and cppcheck cover `tools/`, and the GPU parity fixture generator handles exceptions in `main`.


## [v0.7.2] - 2026-12-12

### Added
- `dockerfile.litert` builds the CPU LiteRT backend with FFmpeg or OpenCV media.

### Changed
- Export tooling aligned with [RF-DETR 1.13.1](https://github.com/roboflow/rf-detr/releases/tag/1.13.1), including [1.13.0](https://github.com/roboflow/rf-detr/releases/tag/1.13.0) and the skipped [1.12.1](https://github.com/roboflow/rf-detr/releases/tag/1.12.1) patch.
- ExecuTorch runtime updated to v1.5.1, matching the version `rfdetr[executorch]` exports with.

### Fixed
- Photos with an EXIF orientation tag are decoded upright instead of rotated or mirrored, including the CUDA and DALI encoded still-image paths.
- ONNX Runtime is downloaded from the `Microsoft.ML.OnnxRuntime` NuGet package after the upstream GitHub release assets were removed; supplied `ONNXRUNTIME_ROOTDIR` prefixes keep the `include/` + `lib/` layout.

## [v0.7.1] - 2026-11-08

### Added
- `--onnx-threads <n>` option to control ONNX Runtime intra-op threads (0 = automatic).
- `scripts/gate_in_container.sh` runs the GPU gate inside the pinned NGC TensorRT image, so the build uses the project's TensorRT and CUDA instead of the host's.

### Changed
- Export tooling aligned with [RF-DETR 1.12.0](https://github.com/roboflow/rf-detr/releases/tag/1.12.0), including updated ONNX dependencies and export guidance.
- ONNX Runtime uses automatic intra-op thread selection by default instead of one thread.
- Keypoint score fusion matches upstream RF-DETR PostProcess (findability-weighted covariance trace, sigmoid normalization, threshold on the fused score).

### Fixed
- Experimental LiteRT pose export handles upstream's early keypoint rejection while preserving keypoint metadata and sampling.
- LiteRT export dependencies pinned for a reproducible, compatible environment.
- TensorRT backend throws `std::runtime_error` instead of segfaulting when no CUDA device is present.

## [v0.7.0] - 2026-11-06

### Added
- LiteRT CPU inference for RF-DETR detection and instance segmentation using `.tflite` models.
- Scripts to install the matching LiteRT SDK and export float32 models, including experimental pose export.

### Changed
- Image drawing and saving helpers can be called directly on `RFDETRInference` without loading a model.

### Fixed
- Static-analysis failures in image utilities and OpenCV preview cleanup.
- Format Check and Clang-Tidy CI jobs install clang 18 explicitly on a pinned Ubuntu 24.04 runner, after `ubuntu-latest` moved to Ubuntu 26.04 and stopped shipping `clang-format-18`/`clang-tidy-18`. `lint.yml` now also runs on `v*` tags.

## [v0.6.1] - 2026-10-09

### Added
- `-DPROFILING=ON`: frame pointers and debug info on every target, for `perf`/Valgrind call graphs.
- CPU decode-path benchmarks (`tests/benchmark/bench_cpu_pipeline.cpp`).
- GPU gate on Google Colab (`scripts/colab/gpu_gate.ipynb`) and headless `--display` check (`scripts/check_display.sh`).
- `DALI_SOURCE=pip ./scripts/fetch_dali.sh` stages DALI without Docker.
- `run_gate.sh`: `CUDA_ARCH` defaults to the card's compute capability; `SKIP_BUILD_MATRIX=1`.

### Changed
- clang-tidy is enforced (`WarningsAsErrors: '*'`); all findings fixed or suppressed per line.
- CLI parsing moved to `rfdetr::cli::parse_cli` (`src/cli_options.*`) with 47 unit tests; `main()` split up.
- `std::endl` replaced with `'\n'`: stdout is no longer flushed per line when piped.

### Fixed
- `run_gate.sh` failed engine builds on a fresh machine (TensorRT libs not yet downloaded).
- `run_gate.sh` reported a missing DALI as `FAIL` instead of `UNRUN`.
- Documented clang-tidy command now excludes `tensorrt_backend.cpp`, as CI does.

## [v0.6.0] - 2026-10-07

### Breaking
- TensorRT 11 required; TensorRT 8.x–10.x and DALI 1.x dropped. Rebuild `.engine` files.
- `-DUSE_GPU_PIPELINE=ON` now builds CUDA preprocessing; add `-DUSE_DALI=ON` for DALI.
- `dockerfile.trt`: `GPU_PIPELINE=cuda` removed (use `post`); `on` = CUDA pre + post, `dali-on` = DALI pre + CUDA post.

### Added
- CUDA GPU preprocessing (`-DUSE_CUDA_PREPROCESS=ON`), the default GPU preprocessor, with nvJPEG decode for JPEGs.
- `gpu-pipeline-dali` CMake preset; `dockerfile.trt` `GPU_PIPELINE=pre|post|dali-on`.
- GPU parity tests and benchmarks for the CUDA preprocessor, greyscale and CMYK JPEGs.

### Changed
- GPU stack on NGC 26.08: TensorRT 11, CUDA 13, DALI 2.x.
- ONNX Runtime 1.21.0 → 1.28.0.
- Export tooling aligned with [rfdetr 1.11.2](https://github.com/roboflow/rf-detr/releases/tag/1.11.2); exported tensors unchanged.
- TensorRT backend rejects engines with non-float32 I/O.
- End-to-end GPU-preprocess parity tolerances: score `0.06`, box centre 1 % of the longer side, mask IoU `0.95`.
- `gpu-compile.yml` compiles six GPU configurations.
- Pinned versions stated only in `versions.env`; `check_version_sync.sh` also checks the README tables.

### Fixed
- Reconfiguring after an `ONNX_RUNTIME_VERSION` change reused the stale download.
- `benchmarks` target failed to compile with `-DUSE_CUDA_POSTPROCESS=ON` or without a GPU preprocessor.
- DALI 2.x staging now includes nvImageCodec (`dlopen libnvimgcodec.so failed!`).

## [v0.5.1] - 2026-09-19

### Changed
- Docs restructured: README is a quick start; full reference in `docs/advanced-usage.md` ([#13](https://github.com/olibartfast/rf-detr-cpp-inference/pull/13)).
- Maintainer procedures moved from `docs/` to `specs/`.

### Fixed
- README quick start did not install `python3-venv`.
- Docs: missing CMake cache variables, wrong `Config::resolution` default, wrong per-mode flag claims.

## [v0.5.0] - 2026-09-08

### Added
- TensorRT-only GPU pipeline: DALI preprocessing and CUDA segmentation postprocessing (`USE_DALI`, `USE_CUDA_POSTPROCESS`, `USE_GPU_PIPELINE`).
- Compile-only GPU CI matrix; `scripts/run_gate.sh` for hardware verification.
- CLI: resolution, max detections, mask threshold, background-class slot, `--keypoint-counts`, `--output`.
- Segmentation export in `deploy/export_executorch.py`.
- GPU parity fixtures, tests and per-stage benchmarks.

### Changed
- Export tooling aligned with rfdetr 1.9.1–[1.10.1](https://github.com/roboflow/rf-detr/releases/tag/1.10.1); decoding ranks the full query/class score grid.
- ExecuTorch v1.4.0 with optimized kernels.
- Third-party pins centralized in `versions.env`.
- `Dockerfile` replaced by `dockerfile.onnxrt`, `dockerfile.executorch`, `dockerfile.trt`.

### Fixed
- ONNX Runtime download selects the archive by target OS/arch; catalog no longer rejects unsupported targets when ONNX Runtime is off.
- TensorRT build: CUDA include path, archive URL, strict-warning cleanups.
- CPU/CUDA postprocessing contract mismatches (score filter, background, mask borders).
- Hardcoded image/video output paths.


## [v0.4.0] - 2026-08-04

### Added
- ExecuTorch backend for `.pte` (XNNPACK and portable delegates).
- Unified dependency resolver (apt, Conan, vcpkg, vendored, download, FetchContent).
- ThreadSanitizer and Valgrind targets.

### Changed
- Enabling more than one inference backend is a configure-time error.
- Export tooling on rfdetr 1.9.0.

## [v0.3.0] - 2026-07-03
- FFmpeg, SDL2 and stb replace OpenCV as the default media stack (`USE_OPENCV=ON` keeps OpenCV).
- Inference-backend × media-backend Docker matrix.

## [v0.2.2] - 2026-07-01
- Aligned with rfdetr 1.8.3.

## [v0.2.1] - 2026-07-01
- Decoded boxes clamped to image bounds (rfdetr 1.8.3 fix).

## [v0.2.0] - 2026-06-17
- Keypoint models: export, decoding, drawing, video.
- Export tooling on rfdetr 1.8.0; `--simplify` removed.

## [v0.1.3] - 2026-05-29
- Export tooling on rfdetr 1.7.0.

## [v0.1.2] - 2026-05-12
- `rfdetr[onnx]` 1.6.5.post0; export-device selection.

## [v0.1.1] - 2026-02-17
- Export tooling on rfdetr 1.4.3.

## [v0.1.0] - 2026-02-14
- Initial release.

[Unreleased]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.7.3...develop
[v0.7.3]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.7.2...v0.7.3
[v0.7.2]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.7.1...v0.7.2
[v0.7.1]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.7.0...v0.7.1
[v0.7.0]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.6.1...v0.7.0
[v0.6.1]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.6.0...v0.6.1
[v0.6.0]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.5.1...v0.6.0
[v0.5.1]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.5.0...v0.5.1
[v0.5.0]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.4.0...v0.5.0
[v0.4.0]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.3.0...v0.4.0
[v0.3.0]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.2.2...v0.3.0
[v0.2.2]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.2.1...v0.2.2
[v0.2.1]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.2.0...v0.2.1
[v0.2.0]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.1.3...v0.2.0
[v0.1.3]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.1.2...v0.1.3
[v0.1.2]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.1.1...v0.1.2
[v0.1.1]: https://github.com/olibartfast/rf-detr-cpp-inference/compare/v0.1.0...v0.1.1
[v0.1.0]: https://github.com/olibartfast/rf-detr-cpp-inference/releases/tag/v0.1.0
