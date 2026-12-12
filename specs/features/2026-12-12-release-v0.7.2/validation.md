# Validation — release v0.7.2

## Automated — no GPU

- [x] `./scripts/check_version_sync.sh` — every pin restatement agrees with `versions.env`.
- [x] `./scripts/check_dockerfile_parity.sh` — all 5 shared blocks agree across the three files.
- [x] Default ONNX Runtime build and `ctest --test-dir build --output-on-failure` — 11/11.
- [x] clang-format 18.1.8, clang-tidy 18.1.8 (excluding `tensorrt_backend.cpp`) and cppcheck —
      clean.
- [x] Version statements agree at `0.7.2` in `CMakeLists.txt`, `vcpkg.json`, the README badge,
      `specs/tech-stack.md` and `AGENTS.md`.

## CI before the branch

- [x] `develop` at `e4d2850` green: C++ Lint & Build 48907664618, GPU Backend Compile 48907664642,
      Build & Test 48907664660.

## Hardware

Not re-run for this release; the decision and reason are in
[`requirements.md`](requirements.md) and the
[alignment validation](../2026-12-11-rfdetr-1.13.1-alignment/validation.md). The last GPU evidence
is the 1.13.0 pass on an RTX A4000 (driver 580.196.07, TensorRT 11.2.1.2, CUDA 13.4).

## Cut and publication

- [ ] `release/v0.7.2` merged to `master`, tagged `v0.7.2`, merged back to `develop`, branch deleted.
- [ ] `master`, `develop` and the tag pushed after maintainer approval.
- [ ] CI on `master`, `develop` and the `v0.7.2` tag green.
- [ ] Fresh clone of the tag builds under the default ONNX Runtime backend and passes CTest.
- [ ] GitHub release published from the tag (if the maintainer wants publication).

## Definition of done

- [x] `[Unreleased]` moved to `[v0.7.2] - 2026-12-12`, a fresh `[Unreleased]` opened.
- [x] Version statements agree at `0.7.2` everywhere.
- [x] Roadmap baseline and status bullet reflect v0.7.2.
- [ ] This record updated with the tag commit, CI results and publication state.
