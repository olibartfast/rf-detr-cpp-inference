# Plan — RF-DETR 1.13.1 alignment

No task needs a GPU.

## 1. Specification

1. Write `requirements.md`, this `plan.md` and `validation.md` under
   `specs/features/2026-12-11-rfdetr-1.13.1-alignment/`.

## 2. Pin and restatements

2. `versions.env`: set `RFDETR_VERSION=1.13.1`; update the ExecuTorch comment to name 1.13.1 as the
   release the extra exports with.
3. `deploy/requirements.txt`: `rfdetr[onnx]==1.13.1`.
4. `deploy/requirements-litert.txt`: `rfdetr[litert]==1.13.1`.
5. `README.md`: the four `rfdetr[*]` rows in the Python export tooling table to `==1.13.1`.

## 3. Documentation

6. `docs/export.md`: add the 1.13.1 patch note (training/packaging only, no exporter or tensor
   contract change; `pyDeprecate` requirement; compact `rfdetr_plus` models out of scope) and move
   the upstream LiteRT contract link to the pinned 1.13.1 tag.
7. `specs/roadmap.md`: refresh the `Unreleased on develop` status line to name the 1.13.1
   alignment as the current baseline.
8. `CHANGELOG.md`: one `Changed` bullet under `[Unreleased]`.

## 4. Verification

9. `./scripts/check_version_sync.sh`.
10. Default ONNX Runtime build and `ctest --test-dir build --output-on-failure -R UnitTests`.
11. Format check, clang-tidy and cppcheck per `AGENTS.md` (no C++ changed, but the pre-commit gate
    is mandatory).
12. Create a fresh Python 3.11 environment, install `deploy/requirements.txt`, export segmentation
    medium at 432x432, and run `inference_app` on `data/dog.jpg`; compare with the 1.13.0 record.
13. Fill in `validation.md` with what ran and what did not, then merge to `develop` and delete the
    branch.
