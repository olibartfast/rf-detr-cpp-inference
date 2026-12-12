# Requirements — release v0.7.2

Implements the [release checklist](../../AGENTS.md#checklist-release). Maintainer selected
**v0.7.2** (patch) on 2026-12-12 and authorized the release after CI went green on `e4d2850`.

## Scope

| In | Path |
|----|------|
| Version statement reconciliation to `0.7.2` | `CMakeLists.txt`, `vcpkg.json`, `README.md`, [`specs/tech-stack.md`](../../tech-stack.md), [`AGENTS.md`](../../../AGENTS.md) |
| `[Unreleased]` → `[v0.7.2]` | `CHANGELOG.md` |
| Release baseline and status | [`specs/roadmap.md`](../../roadmap.md) |
| Release branch, master merge, annotated tag | `release/v0.7.2` |

**Out:** any change to `src/`, `cmake/`, `deploy/`, `data/` or the pins. The release commit carries
version state and documentation only. The only content being released is the
[RF-DETR 1.13.1 alignment](../2026-12-11-rfdetr-1.13.1-alignment/requirements.md) and the
pre-existing 1.13.0 work (ExecuTorch v1.5.1, EXIF-upright decoding, NuGet ONNX Runtime source).

## Decisions

| Decision | Reason |
|----------|--------|
| Version **v0.7.2** | Maintainer's decision. Everything since v0.7.1 is a dependency-pin alignment plus documentation, with no C++ behavior change — a patch release by policy. |
| Release without re-running the GPU gate | No `src/`, `deploy/` or `data/dali/` file changed, and the upstream `_onnx`, `_executorch` and `_litert` exporters are identical to 1.13.0. The 1.13.0 hardware results remain the last GPU verification; the decision is recorded in the alignment's `validation.md`. |
| No re-export on TensorRT, ExecuTorch or LiteRT | Same reason: no exporter source or runtime pin moved, so no artifact contract changed. The ONNX export was re-verified end to end on 1.13.1. |
| No `Known issues` section | Continuing the v0.7.1 release-line decision: unverified paths are recorded in `specs/features/`, not in the changelog. Nothing in this release is known broken. |

## Context

- `develop` at `e4d2850`; CI green on that commit: C++ Lint & Build run 48907664618, GPU Backend
  Compile run 48907664642, Build & Test run 48907664660.
- `master` at `01d57f0` (tag `v0.7.1`), level with `origin/master`.
- Pre-push gate on `e4d2850`: version sync, clang-format 18.1.8, clang-tidy 18.1.8 (exact pinned
  versions via `uvx`), cppcheck and CTest 11/11 all pass.
- Release spec triple in this directory; `docs/export.md` already documents the 1.13.1 pin.
