# Validation — release v0.7.3

## Automated — no GPU

- [x] `./scripts/check_version_sync.sh` — every pin restatement and project-version coupling agrees
      at `0.7.3` (`VERSION`, `CHANGELOG.md`, `vcpkg.json`, README badge/link, `specs/tech-stack.md`).
- [x] `./scripts/check_dockerfile_parity.sh` — all 5 shared blocks agree across the four files.
- [x] Default ONNX Runtime build (`-DWERROR=ON -DBENCHMARKS=ON`) and
      `ctest --test-dir build --output-on-failure` — 11/11; `run_tests` target — 11/11.
- [x] clang-format 18.1.8, clang-tidy 18.1.8 (excluding `tensorrt_backend.cpp`) and cppcheck
      (exhaustive) — clean.
- [x] `./scripts/scoreboard.sh` — PASS.
- [x] Version statements agree at `0.7.3` in `VERSION`, `vcpkg.json`, the README badge/link,
      `specs/tech-stack.md`, `AGENTS.md` and the `CHANGELOG.md` release heading; `CMakeLists.txt`
      reads `VERSION` via `project(VERSION ...)`.

## CI before the branch

- [x] `develop` at `5491249` green: C++ Lint & Build `52017167137`, GPU Backend Compile
      `52017167129`, Build & Test `52017167098`.

## Hardware

Not re-run for the release commit; release changes are version statements and documentation only.
Existing verification records:

- [Jetson CUDA/TensorRT/DALI](../2026-12-26-jetson-gpu-verification/validation.md): CUDA and DALI
  builds, unit tests, four-combination parity, CLI and 1000-frame non-sanitized video pass.
  `compute-sanitizer` 10-frame CUDA memcheck passed with `0 errors`; 1000-frame runs started
  2026-12-26 22:23 UTC and were **still in progress** at release cut. They completed
  post-release: CUDA **PASS** (`ERROR SUMMARY: 0 errors`, 1h08m31s) and DALI **FAIL against the
  no-findings gate** (`ERROR SUMMARY: 4 errors`, four `CUDA_ERROR_OUT_OF_MEMORY` on
  `cuMemAddressReserve` during DALI/nvjpeg2k initialization, 1h06m34s; 1000 frames processed,
  zero kernel memory-access/leak findings). Details in the Jetson validation record.
- [Brev A6000 CUDA/DALI](../2026-12-26-brev-gpu-verification/validation.md): builds, unit
  tests, parity and 1000-frame non-sanitized video pass; 10-frame memcheck reported 2 (CUDA) /
  20 (DALI) IMEX CUDA API init errors with zero memory-access findings; 1000-frame memcheck UNRUN.
- [optiplex LiteRT/ExecuTorch](../2026-12-26-optiplex-cpu-backends/validation.md): builds, unit
  tests, CLI and same-machine LiteRT parity pass; integration tests pass after the resolution
  auto-detect fix.

## Cut and publication

- [x] `release/v0.7.3` merged to `master`, tagged `v0.7.3`, merged back to `develop`, branch
      deleted. Release commit `18658d0`; annotated tag `v0.7.3` -> `76e0e43`; `master` at
      `76e0e43`; `develop` merge `c0525d4`.
- [x] `master`, `develop` and the tag pushed after maintainer approval; CI green on all three:
      - `develop` `c0525d4`: Build & Test `52022538975`, GPU Backend Compile `52022539042`,
        C++ Lint & Build `52022539026`.
      - `master` `76e0e43`: Build & Test `52022540431`, GPU Backend Compile `52022540487`,
        C++ Lint & Build `52022540451`.
      - tag `v0.7.3` (`76e0e43`): C++ Lint & Build `52022540312`.
- [x] Fresh clone of tag `v0.7.3` (`76e0e43d8ff6c52310ce70179a0307f0ef12e1af`) configured, built
      and passed 11/11 CTest under the default ONNX Runtime backend; contains `dockerfile.litert`
      and the `[v0.7.3] - 2026-12-27` changelog entry.
- [x] [GitHub release `v0.7.3`](https://github.com/olibartfast/rf-detr-cpp-inference/releases/tag/v0.7.3)
      published after the tag's CI was green.

## Post-publication changelog redo

- [x] `CHANGELOG.md` `[v0.7.3]` replaced with a cleaned entry: breaking requirements surfaced,
      in-branch layout noise removed, internal tooling separated; the GitHub release notes were
      updated from the revised entry and the verification paragraph removed (validation remains
      recorded in this directory).
- [x] Tag `v0.7.3` recreated on `master` commit `14341ce` (annotated tag object `a6f5c97`),
      replacing `76e0e43`; `master` pushed at `14341ce`; merge back to `develop` at `907b37b`.
- [x] CI green on the redone refs:
      - `develop` `907b37b`: Build & Test `52031169166`, GPU Backend Compile `52031169173`,
        C++ Lint & Build `52031169168`.
      - `master` `14341ce`: Build & Test `52031169180`, GPU Backend Compile `52031169228`,
        C++ Lint & Build `52031169200`.
      - tag `v0.7.3` (`14341ce`): C++ Lint & Build `52031173122`.

## Definition of done

- [x] `[Unreleased]` moved to `[v0.7.3] - 2026-12-27`, a fresh `[Unreleased]` opened.
- [x] Version statements agree at `0.7.3` everywhere.
- [x] Roadmap baseline and status bullet reflect v0.7.3.
- [x] This record updated with the tag commit, CI results and publication state.
