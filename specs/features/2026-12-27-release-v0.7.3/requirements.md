# Requirements — release v0.7.3

Implements the [release checklist](../../AGENTS.md#checklist-release). Maintainer selected
**v0.7.3** (patch) on 2026-12-27 and authorized the release after CI went green on `5491249`.

## Scope

| In | Path |
|----|------|
| Version statement reconciliation to `0.7.3` | [`VERSION`](../../../VERSION), `vcpkg.json`, `README.md`, [`specs/tech-stack.md`](../../tech-stack.md), [`AGENTS.md`](../../../AGENTS.md) |
| `[Unreleased]` → `[v0.7.3] - 2026-12-27` | `CHANGELOG.md` |
| Release baseline and status | [`specs/roadmap.md`](../../roadmap.md) |
| Release spec triple | this directory |
| Release branch, master merge, annotated tag | `release/v0.7.3` |

**Out:** any runtime, backend or dependency-pin change in the release commit, or any change under
`src/`, `include/`, `apps/`, `cmake/`, `deploy/` or `data/`. The release contains the
[RF-DETR 1.14.1 alignment](../2026-12-26-rfdetr-1.14.1-alignment/requirements.md), the
[C++ layout modernization](../2026-12-26-modernize-cpp-layout/requirements.md) with the root
`VERSION` source, the GPU layout/parity and ExecuTorch link-option fixes, and the pre-release
review fixes recorded in `CHANGELOG.md`.

## Decisions

| Decision | Reason |
|----------|--------|
| Version **v0.7.3** | Maintainer's decision. The changes since v0.7.2 are hardening, a behavior-preserving layout refactor with legacy forwarding headers, tooling, and fixes — a patch release by policy (`AGENTS.md`, release checklist). |
| README needs only badge/link changes in this release commit | The 1.14.1 alignment and layout changes already updated README's Python/tooling and `RFDETR_BUILD_TESTS` sections; version tables are checked by `scripts/check_version_sync.sh`, and build options, presets, Dockerfile arguments and export guidance were verified against the tree in the pre-release review. |
| Release without a new upstream export or hardware run | No tensor-contract, exporter-source, or runtime-pin change since the 1.14.1 alignment; hardware results are in the Jetson, Brev A6000 and optiplex records under `specs/features/2026-12-26-*`. The 1000-frame `compute-sanitizer` runs started on Jetson on 2026-12-26 were still in progress at release cut and are recorded as unverified in `validation.md`; they are not claimed as passed. |
| No `Known issues` section | Continuing the v0.7.1/v0.7.2 release-line decision: unverified paths and validation limits are recorded in `specs/features/`, not in the changelog. |

## Context

- `develop` at `5491249`; CI green on that commit: C++ Lint & Build run `52017167137`, GPU Backend
  Compile run `52017167129`, Build & Test run `52017167098`.
- `master` at `e34a9ba` (tag `v0.7.2`), level with `origin/master`.
- Pre-release review fixes merged to `develop` as `5491249`; local gates on that tree passed
  (format, clang-tidy, cppcheck, version sync, Dockerfile parity, default build + CTest 11/11,
  ASan+UBSan/TSan unit tests, LiteRT build + unit/integration tests).
- Hardware records: [Jetson CUDA/TensorRT/DALI](../2026-12-26-jetson-gpu-verification/validation.md),
  [Brev A6000 CUDA/DALI](../2026-12-26-brev-gpu-verification/validation.md), and
  [optiplex LiteRT/ExecuTorch](../2026-12-26-optiplex-cpu-backends/validation.md).
- Release spec triple in this directory.
