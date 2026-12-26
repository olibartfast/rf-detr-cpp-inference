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
  2026-12-26 22:23 UTC and were **still in progress** at release cut (CUDA run active, DALI
  queued). They remain **unverified** in this record and are not claimed as passing.
- [Brev A6000 CUDA/DALI](../2026-12-26-brev-gpu-verification/validation.md): builds, unit
  tests, parity and 1000-frame non-sanitized video pass; 10-frame memcheck reported 2 (CUDA) /
  20 (DALI) IMEX CUDA API init errors with zero memory-access findings; 1000-frame memcheck UNRUN.
- [optiplex LiteRT/ExecuTorch](../2026-12-26-optiplex-cpu-backends/validation.md): builds, unit
  tests, CLI and same-machine LiteRT parity pass; integration tests pass after the resolution
  auto-detect fix.

## Cut and publication

- [ ] `release/v0.7.3` merged to `master`, tagged `v0.7.3`, merged back to `develop`, branch
      deleted.
- [ ] `master`, `develop` and the tag pushed after maintainer approval; CI green on all three.
- [ ] Fresh clone of tag `v0.7.3` configured, built and passed 11/11 CTest under the default ONNX
      Runtime backend.
- [ ] GitHub release `v0.7.3` published after the tag's CI is green.

## Definition of done

- [x] `[Unreleased]` moved to `[v0.7.3] - 2026-12-27`, a fresh `[Unreleased]` opened.
- [x] Version statements agree at `0.7.3` everywhere.
- [x] Roadmap baseline and status bullet reflect v0.7.3.
- [ ] This record updated with the tag commit, CI results and publication state.
