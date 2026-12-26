# Validation — RF-DETR 1.14.1 alignment

Every tolerance is a number. Anything not run is reported as `UNRUN` with the reason, never implied
to pass; work this alignment cannot affect is recorded as not applicable, with the reason.

Environment: Linux x86-64, no NVIDIA GPU. Python 3.11.15 in fresh environments for
`deploy/requirements.txt` (`rfdetr 1.14.1`, `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`,
`onnx 1.24.0`, `onnxruntime 1.32.0`, `pyDeprecate 0.16.0`, `supervision 0.34.3`) and
`deploy/requirements-litert.txt` (`rfdetr 1.14.1`, `torch 2.14.1+cpu`,
`torchvision 0.29.2+cpu`, `litert-torch 0.10.0`, `litert-converter 0.5.0`,
`ai-edge-litert 2.3.0`, `pydantic 2.11.7`, `backports.strenum 1.2.8`, `jax 0.10.2`).
C++ built with GCC 15.2.0; `clang-format` and `clang-tidy` 18.1.8 via `uvx`, `cppcheck` 2.19.0.

## Upstream analysis

- [x] Release verified against <https://github.com/roboflow/rf-detr/releases/tag/1.14.1>
      (`6382cb04`), plus the skipped [1.13.2](https://github.com/roboflow/rf-detr/releases/tag/1.13.2)
      (`0a3c21b3`) and [1.14.0](https://github.com/roboflow/rf-detr/releases/tag/1.14.0)
      (`768216f5`). Compare `1.13.1...1.14.1`: 134 commits. Export, packaging and contract
      differences classified in `requirements.md`.
- [x] `pyproject.toml` at 1.14.1: Python `>=3.11`, `torch>=2.5.0`, `torchvision>=0.20.0`,
      `supervision>=0.34.0`; `[onnx]` removes the Python 3.10 `onnxruntime` split; `[executorch]`
      accepts `>=1.5,<1.7`; `[litert]` stays `>=0.9.4,<1.0` with `jax<0.12.1`.
- [x] LiteRT exporter hooks used by `deploy/litert_keypoint_export.py` keep their signatures in
      1.14.1; upstream's keypoint refusal is now conditional on `litert-torch < 0.12.0`.

## Automated — no GPU

- [x] `./scripts/check_version_sync.sh` — all pins agree with `RFDETR_VERSION=1.14.1`, including
      `deploy/requirements.txt`, `deploy/requirements-litert.txt` and the README tables.
- [x] `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`,
      `cmake --build build --parallel`, `ctest --test-dir build --output-on-failure` — 11/11 passed
      (UnitTests + IntegrationTests + ONNX Runtime catalog tests).
- [x] `find src tests -name '*.cpp' -o -name '*.hpp' | xargs clang-format-18 --dry-run --Werror`
      (18.1.8) — clean.
- [x] `find src -name '*.cpp' ! -name 'tensorrt_backend.cpp' | xargs clang-tidy-18 -p build`
      (18.1.8) — no diagnostics; 554 455 non-user-code warnings suppressed, 6 line-scoped NOLINT.
- [x] `cppcheck --enable=all --check-level=exhaustive --std=c++20 --suppress=missingIncludeSystem
      --suppress=unmatchedSuppression --suppress=unusedFunction --error-exitcode=1 -I src src/` —
      no findings.
- [x] `python3 tests/python/test_export_scripts.py -v` — 7/7 passed.

## Real-model end to end — 1.14.1

Fresh Python 3.11 environment, `pip install -r deploy/requirements.txt`, cached
`rf-detr-nano.pth` weights.

- [x] `python deploy/export_detection.py --model_type nano --input_size 384 --device cpu`
      succeeded; artifact `rfdetr-nano.onnx`, 114 524 813 bytes.
- [x] Exported model I/O, read back with ONNX: opset 17; `input [1,3,384,384]` float32;
      `dets [1,300,4]`, `labels [1,300,91]` float32. Names, order, shapes and dtypes match the
      1.13.x contract.
- [x] `./build/inference_app rfdetr-nano.onnx data/dog.jpg data/coco-labels-91.txt` reports
      bicycle 0.950795, dog 0.940137, car 0.854236 with boxes
      `[127.272, 126.449, 567.319, 420.594]`, `[131.379, 222.512, 311.584, 541.425]`,
      `[468.141, 73.3005, 692.542, 170.28]`.
- [x] Contract equivalence against a 1.13.1 export of the same weights at 384x384, on one random
      `[1,3,384,384]` float32 input through ONNX Runtime 1.32.0: `dets` and `labels` both
      `max |Δ| = 0`, `array_equal = True`; `inference_app` detections identical to every printed
      digit.
- [x] `importlib.metadata`: `rfdetr 1.14.1`, `torch 2.15.0+cpu`, `onnxruntime 1.32.0`,
      `supervision 0.34.3`.

## ExecuTorch pin decision

- [x] `uv pip compile` for Python 3.11: `rfdetr[executorch]==1.14.1` alone resolves
      `executorch==1.6.0` + `torch==2.15.0`; adding `executorch==1.5.1` resolves
      `executorch==1.5.1` + `torch==2.15.0`, satisfying the extra and matching
      `EXECUTORCH_VERSION=v1.5.1`.

## LiteRT keypoint adapter against 1.14.1

Fresh Python 3.11 environment from `deploy/requirements-litert.txt`.

- [x] `python -m unittest discover -s tests/python -v` — 11/11 passed: 7 export-script tests and
      all 4 adapter tests, including the upstream refusal check, hook restoration, metadata/save
      retention and the `atol=rtol=1e-5` Linear reshape parity check.
- [x] `python deploy/export_litert.py --keypoint --input_size 384 --output_name rfdetr-keypoint`
      succeeded with the adapter: `rfdetr-keypoint.tflite` (143 977 560 bytes). Interpreter input
      `[1,3,384,384]` float32; outputs `[1,100,4]`, `[1,100,2]`, `[1,100,34,8]` float32. Sidecar
      metadata: `task="keypoints"`, `format="litert"`, `outputs` maps `pred_boxes=0`,
      `pred_logits=1`, `pred_keypoints=2`.
- [x] `./scripts/fetch_litert.sh /tmp/rfdetr-litert-prefix` staged the native 2.3.0 runtime; the
      existing `build-litert/inference_app` loaded the 1.14.1 keypoint `.tflite`, auto-detected
      384x384, and ran `--keypoint --threshold 0.05` on `data/dog.jpg` (0 detections: no person in
      the image), proving the exported artifact executes in the C++ LiteRT backend.

## Not applicable to this alignment (maintainer decision)

This alignment changes a Python pin and documentation only. No file under `src/`, `deploy/` or
`data/dali/` changes, and the exporter sources this project consumes preserve the square-input
contract and the adapter hooks, so the hardware paths verified in the
[1.13.0 record](../2026-12-04-rfdetr-1.13.0-alignment/validation.md) remain valid:

- [x] TensorRT and the CUDA/DALI GPU pipeline — not required: no compiled or tensor contract changes.
- [x] ExecuTorch — not required: `EXECUTORCH_VERSION` stays v1.5.1 and the export path is unchanged
      when installed at 1.5.1.
- [x] Atto/Femto/Pico re-export — not applicable: `deploy/` supports nano through 2xlarge only.
- [x] Non-square, four-channel and TTA features — out of scope: the C++ runtime is scalar-resolution,
      square-input (LiteRT contract), three-channel and single-view; `deploy/` keeps exporting
      square models.

## Definition of done

- [x] `CHANGELOG.md` `[Unreleased]` has the alignment bullet.
- [x] `specs/roadmap.md` status line names the current baseline.
- [x] Branch merged to `develop` and deleted.
