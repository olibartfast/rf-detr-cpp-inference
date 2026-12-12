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
- [x] The tag was re-cut before any GitHub release existed, to carry the consolidated changelog:
      final annotated tag `v0.7.2` `4a1c129` -> `5a323d1`; `master` at `5a323d1`; `develop` at
      `0182a4e`. The superseded refs (`d844526` -> `f996c6e` and the branch heads carrying the
      duplicate bullets) were replaced with `--force-with-lease`.
- [x] CI on the final refs, all green: `develop` `0182a4e` — Build & Test 48910529158, GPU Backend
      Compile 48910529289, C++ Lint & Build 48910529212; `master` `5a323d1` — 48910529091,
      48910529143, 48910529016; tag `v0.7.2` — C++ Lint & Build 48910529136.
- [x] Fresh clone of the final tag configured, built and passed 11/11 CTest under the default ONNX
      Runtime backend; its `CHANGELOG.md` carries the single consolidated 1.13.1 bullet.
- [ ] GitHub release — not published; the maintainer has not asked for one.

## Definition of done

- [x] `[Unreleased]` moved to `[v0.7.2] - 2026-12-12`, a fresh `[Unreleased]` opened.
- [x] Version statements agree at `0.7.2` everywhere.
- [x] Roadmap baseline and status bullet reflect v0.7.2.
- [x] This record updated with the tag commit, CI results and publication state.
