# Plan — RF-DETR 1.14.1 alignment

No task needs a GPU.

## 1. Specification

1. Write `requirements.md`, this `plan.md` and `validation.md` under
   `specs/features/2026-12-26-rfdetr-1.14.1-alignment/`.

## 2. Pin and restatements

2. `versions.env`: set `RFDETR_VERSION=1.14.1`; update the ExecuTorch comment to name 1.14.1's
   `>=1.5,<1.7` range and the kept v1.5.1 runtime, and the LiteRT converter comment to note that
   upstream native keypoint support needs 0.12.0 while this pin stays 0.10.0.
3. `deploy/requirements.txt`: `rfdetr[onnx]==1.14.1`.
4. `deploy/requirements-litert.txt`: `rfdetr[litert]==1.14.1`.
5. `README.md`: the four `rfdetr[*]` rows to `==1.14.1`; the Python export tooling floor to 3.11+;
   the `[executorch]` row to describe the 1.5–1.6 range and explicit 1.5.1 pin.

## 3. Documentation

6. `docs/export.md`:
   - Requirements bullet: Python 3.11+ (with torch 2.5+/torchvision 0.20+).
   - Upstream export changes: add 1.13.2, 1.14.0 and 1.14.1 notes covering the unchanged square
     tensor contract, non-square/four-channel/TTA out of scope, the new dependency floors, the
     `[executorch]` range, the `[tensorrt]` metadata change, class-name indexing, CUDA-less export
     and LiteRT keypoint support.
   - ExecuTorch section: replace the "extra pins one minor" note and install the exact pinned
     `executorch` version alongside the extra.
   - LiteRT section: explain upstream's native keypoint path (requires 0.12.0) versus the project's
     pinned 0.10.0 + adapter, and move the upstream contract link to the 1.14.1 tag.
7. `docs/building.md`: replace the "extra pins a single ExecuTorch minor" wording with the widened
   range and kept v1.5.1 runtime.
8. `docs/advanced-usage.md`: update the LiteRT keypoint-adapter paragraph for 1.14.1's conditional
   refusal.
9. `specs/roadmap.md`: add the `Unreleased on develop` status line naming the 1.14.1 alignment.
10. `CHANGELOG.md`: one `Changed` bullet under `[Unreleased]`.

## 4. Verification

11. `./scripts/check_version_sync.sh`.
12. Default ONNX Runtime configure/build and `ctest --test-dir build --output-on-failure`.
13. Format check, clang-tidy and cppcheck per `AGENTS.md` (no C++ changed, but the pre-commit gate
    is mandatory; use clang 18 through `uvx` where the host ships clang 21).
14. Python export-script unit tests (`tests/python/test_export_scripts.py`).
15. Fresh Python 3.11 environment: install `deploy/requirements.txt`, verify `rfdetr 1.14.1`,
    export a real model and run `inference_app` on `data/dog.jpg`.
16. Fresh Python 3.11 environment from `deploy/requirements-litert.txt`: run the LiteRT keypoint
    adapter tests against 1.14.1 and litert-torch 0.10.0; record a real LiteRT export if the
    environment and weights allow, else `UNRUN` with the reason.
17. Fill in `validation.md`, merge to `develop` and delete the branch.
