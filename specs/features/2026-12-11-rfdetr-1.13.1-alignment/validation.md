# Validation — RF-DETR 1.13.1 alignment

Every tolerance is a number. Anything not run is reported as `UNRUN` with the reason, never implied
to pass; work this alignment cannot affect is recorded as not applicable, with the reason.

Environment: Linux x86-64, no NVIDIA GPU. Python 3.11.15 in a fresh environment from
`deploy/requirements.txt`; `rfdetr 1.13.1`, `pyDeprecate 0.16.0`, `torch 2.15.0+cpu`,
`onnxruntime 1.32.0`. C++ built with clang 18.1.8 (`uvx --from clang-format==18.1.8`,
`uvx --from clang-tidy==18.1.8`; the host has only clang 21 installed system-wide).

## Upstream analysis

- [x] Release verified against <https://github.com/roboflow/rf-detr/releases/tag/1.13.1> (`62aa476`).
      Compare `1.13.0...1.13.1`: 19 commits. No file under `src/rfdetr/export/_onnx/`,
      `_executorch/` or `_litert/` changed. The only model-code change is a UTF-8 `open()` in
      `models/backbone/dinov2.py`; no graph change.
- [x] `pyproject.toml` moves `pyDeprecate` to `>=0.12,<0.17`; version is 1.13.1.
- [x] `RFDETR.export()` signature and the exported contract are unchanged; `detr.py` changes are
      training, auto-batch and post-`train()` checkpoint selection only.

## Automated — no GPU

- [x] `./scripts/check_version_sync.sh` — all pins agree with `RFDETR_VERSION=1.13.1`, including
      `deploy/requirements.txt`, `deploy/requirements-litert.txt` and the four README rows.
- [x] `cmake --build build --parallel` and `ctest --test-dir build --output-on-failure` — 11/11
      passed (UnitTests + IntegrationTests + catalog tests).
- [x] `find src tests -name '*.cpp' -o -name '*.hpp' | xargs clang-format-18 --dry-run --Werror`
      (18.1.8) — clean.
- [x] `find src -name '*.cpp' ! -name 'tensorrt_backend.cpp' | xargs clang-tidy-18 -p build`
      (18.1.8) — no diagnostics; 554 455 non-user-code warnings suppressed, 6 line-scoped NOLINT.
- [x] `cppcheck --enable=all --check-level=exhaustive --std=c++20 --suppress=missingIncludeSystem
      --suppress=unmatchedSuppression --suppress=unusedFunction --error-exitcode=1 -I src src/` —
      no findings.

## Real-model end to end — 1.13.1

Fresh Python 3.11 environment, `pip install -r deploy/requirements.txt` (resolves
`rfdetr[onnx]==1.13.1`), cached `rf-detr-seg-medium.pt` weights.

- [x] `python deploy/export_segmentation.py --model_type medium --input_size 432 --device cpu`
      succeeded; artifact `rfdetr-seg-medium.onnx`, 133 MiB.
- [x] Exported model I/O, read back with ONNX: opset 17; `input [1,3,432,432]` float32;
      `dets [1,200,4]`, `labels [1,200,91]`, `masks [1,200,108,108]` float32. Names, order and
      shapes match the 1.13.0 record.
- [x] `./build/inference_app rfdetr-seg-medium.onnx data/dog.jpg data/coco-labels-91.txt
      --segmentation` reports exactly the 1.13.0 baseline:
      bicycle 0.946496, dog 0.86607, car 0.805829, motorbike 0.571806, with identical boxes
      (`[124.998, 136.096, 565.975, 416.012]`, `[131.877, 220.73, 311.032, 539.584]`,
      `[467.097, 75.1919, 686.844, 171.183]`, `[55.9601, 70.7654, 113.795, 125.325]`) and mask
      pixel counts. `max |Δscore| = 0`, `max |Δbox| = 0 px`.
- [x] `importlib.metadata`: `rfdetr 1.13.1`, `pyDeprecate 0.16.0` (inside `>=0.12,<0.17`).

## Not applicable to this alignment (maintainer decision)

This alignment changes a Python pin and documentation only. No file under `src/`, `deploy/` or
`data/dali/` changed, and the upstream exporter sources this project consumes are identical to
1.13.0, so the hardware paths verified in the
[1.13.0 record](../2026-12-04-rfdetr-1.13.0-alignment/validation.md) remain valid and were
deliberately not re-run:

- [x] TensorRT and the CUDA/DALI GPU pipeline — not required: the pin bump cannot alter a compiled
      artifact, and CI still compiles the GPU surface.
- [x] ExecuTorch — not required: `_executorch` is unchanged and `EXECUTORCH_VERSION` stays v1.5.1,
      so the existing `.pte`/runtime pair is untouched.
- [x] LiteRT — not required: `_litert` and the LiteRT, Pydantic and StrEnum pins are unchanged.
- [x] Atto/Femto/Pico re-export — not applicable: `deploy/` supports nano through 2xlarge only.

## Definition of done

- [x] `CHANGELOG.md` `[Unreleased]` has the alignment bullet.
- [x] `specs/roadmap.md` status line names the current baseline.
- [x] Branch merged to `develop` and deleted.
