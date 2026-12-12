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

- [x] `release/v0.7.2` merged to `master`, tagged `v0.7.2`, merged back to `develop`, branch deleted.
- [x] `master`, `develop` and the tag pushed after maintainer approval.
- [x] The tag was re-cut twice before any GitHub release existed: first for the consolidated
      changelog, then at the maintainer's request to fold in the LiteRT Docker image. Final
      annotated tag `v0.7.2` `6c10538` -> `e34a9ba`; `master` at `e34a9ba`; `develop` at
      `539eeb5`. The superseded refs (`d844526` -> `f996c6e`, then `4a1c129` -> `5a323d1`) were
      replaced with `--force-with-lease`.
- [x] CI on the final refs, all green: `develop` `539eeb5` — Build & Test 48911459404, GPU Backend
      Compile 48911459433 (first attempt hit the runner's `packages.microsoft.com` 403; the rerun
      passed), C++ Lint & Build 48911459385; `master` `e34a9ba` — 48911459353, 48911459359,
      48911459308; tag `v0.7.2` — C++ Lint & Build 48911464961.
- [x] Fresh clone of the final tag configured, built and passed 11/11 CTest under the default ONNX
      Runtime backend; it contains `dockerfile.litert` and the changelog entry under `[v0.7.2]`.
- [x] [v0.7.2 published](https://github.com/olibartfast/rf-detr-cpp-inference/releases/tag/v0.7.2)
      after the tag's CI was green.

## Definition of done

- [x] `[Unreleased]` moved to `[v0.7.2] - 2026-12-12`, a fresh `[Unreleased]` opened.
- [x] Version statements agree at `0.7.2` everywhere.
- [x] Roadmap baseline and status bullet reflect v0.7.2.
- [x] This record updated with the tag commit, CI results and publication state.
