# RF-DETR 1.14.1 alignment

## Scope

Align `RFDETR_VERSION` and the export tooling with official
[RF-DETR 1.14.1](https://github.com/roboflow/rf-detr/releases/tag/1.14.1) (`6382cb04`), folding in
the skipped [1.13.2](https://github.com/roboflow/rf-detr/releases/tag/1.13.2) (`0a3c21b3`) and
[1.14.0](https://github.com/roboflow/rf-detr/releases/tag/1.14.0) (`768216f5`) releases, fulfilling
the roadmap standing obligation. Baseline upstream tag is 1.13.1 (`62aa476`).

| In | Paths |
|---|---|
| Python pin and restatements | `versions.env`, `deploy/requirements.txt`, `deploy/requirements-litert.txt`, `README.md` |
| Export and build guidance | `docs/export.md`, `docs/building.md`, `docs/advanced-usage.md` |
| Alignment evidence | `CHANGELOG.md`, `specs/roadmap.md`, this directory |

Out: any C++ change; any exported tensor-contract change; non-square input support in the C++
runtime or export scripts; four-channel input; TTA; a `litert-torch`/`ai-edge-litert`/native SDK
bump or switch away from the project LiteRT keypoint adapter; an ExecuTorch runtime bump; TensorRT
INT8/FP16 engine work; training or dataset behaviour; new model sizes; batch > 1.

## Contract classification

Evidence: upstream compare `1.13.1...1.14.1`, 134 commits, inspected by subsystem, with every file
under `src/rfdetr/export/` and `pyproject.toml` diffed explicitly.

| Question | Answer |
|---|---|
| Exported inputs | Unchanged for this runtime's square models: `input [1,3,H,H]` float32, ImageNet normalisation, opset 17. 1.14.0 adds an optional non-square `(height, width)` shape from construction through export; it is out of scope here because `Config::resolution` is scalar, `src/backends/litert_contract.cpp` requires square NCHW input, and the DALI pipelines are square (432/576). `deploy/` passes square shapes. |
| Exported outputs | Unchanged: `dets [1,N,4]`, `labels [1,N,C]`, `masks` for segmentation, `keypoints` for pose; names, order, shapes, dtypes and decode semantics are the same. The TensorRT exporter was split into internal modules (`_fp16.py`, `_int8_plan.py`) and still keeps float32 graph I/O. C++ postprocessing is untouched; the Python `PostProcess` dict gaining `query_indices` is not its contract. |
| Required runtime operators | Unchanged for ONNX (opset 17) and ExecuTorch/XNNPACK. `[executorch]` widens from `>=1.5,<1.6` to `>=1.5,<1.7`; ExecuTorch 1.6 pins `torch==2.15.0`, so `EXECUTORCH_VERSION` stays `v1.5.1` — the release upstream validates the extra on — and the export docs install `executorch==1.5.1` explicitly to match the runtime, since `.pte` schema is not guaranteed across releases. `[litert]` keeps its `>=0.9.4,<1.0` range, so the pinned `litert-torch 0.10.0` remains valid. |
| Public Python APIs used by `deploy/` | Unchanged. `RFDETR.export()` keeps every keyword the scripts pass (`output_dir`, `output_name`, `opset_version`, `batch_size`, `shape`, `format`, `backend`, `soc`), and returns the artifact path. Top-level model classes (`RFDETR*`, `RFDETRSeg*`, `RFDETRKeypointPreview`) stay exported from `rfdetr`. `write_export_metadata()` now rejects unknown keywords, but no script here calls it. `model.model.resolution` still exists (now `int` or `(h, w)`). |
| Training/dataset-only | Most of the range: 1.13.2 CoreML Neural Engine and keypoint-checkpoint fixes, HTTPS/SHA-256 COCO downloads, DDP evaluation sharding; 1.14.0 non-square training, full-step CUDA graph, byte transfer, four-channel prediction, TTA/WBF defaults, WebDataset ranges, matcher/dataset validation, `torch-hungarian` bump; 1.14.1 Kornia/Albumentations changes, resume/schedule fixes, class names indexed by COCO category ID, head size from highest category ID, crowd-region metrics, YOLO polygon masks. No C++ impact. |

Two export-relevant details from 1.14.1:

- Upstream LiteRT keypoint export now works natively when `litert-torch>=0.12.0`, but 0.12.0
  requires `ai-edge-litert>=2.5.0` (forcing a native SDK/`LITERT_VERSION` bump) and its
  `litert-converter 0.7` has no Linux arm64 wheel. This project pins `litert-torch 0.10.0` with
  `LITERT_VERSION=2.3.0` and keeps `deploy/litert_keypoint_export.py`; the private hooks it binds
  (`_prepare_module_for_tracing`, `_convert`, `_import_converter`, `_prepare_output_dir`,
  `_resolve_export_name`, `_convert_and_save`) have unchanged signatures in 1.14.1.
- 1.14.1 accepts a CUDA-configured model on a CUDA-less export host and rejects unknown
  `write_export_metadata()` keywords; neither changes artifacts produced here. TensorRT
  `trt_metadata=True` no longer overwrites a `<engine>.json` written by 1.12/1.13; our `export_trt.sh`
  uses `trtexec` and is unaffected.

## Decisions

| Decision | Reason |
|---|---|
| One alignment covers 1.13.2, 1.14.0 and 1.14.1 | 1.13.2 and 1.14.0 were never aligned; neither changes the square-input ONNX/ExecuTorch/LiteRT tensor contract our runtime consumes. |
| Pin and documentation change only; no C++ or `deploy/` edit | Exported inputs/outputs are unchanged for square models, the `deploy/` API surface is unchanged, and the LiteRT keypoint adapter hooks still bind. |
| Keep `EXECUTORCH_VERSION=v1.5.1` | Upstream still validates `[executorch]` on 1.5.1; the extra now merely allows 1.6.0 as well. A `.pte` and native runtime must share one ExecuTorch release, so the docs pin `executorch==1.5.1` explicitly instead of relying on the widened range. |
| Keep `LITERT_TORCH_VERSION=0.10.0`, `LITERT_VERSION=2.3.0` and the keypoint adapter | Avoids a native LiteRT SDK bump to 2.5.0 and a converter with no Linux arm64 wheel; upstream's supported LiteRT range still admits 0.10.0, and the adapter still passes its parity checks. Upstream's new native path is recorded in the export docs for a future deliberate LiteRT bump. |
| Non-square resolution, four-channel input and TTA stay out of scope | They would change the runtime contract (`resolution` scalar, fixed 3-channel NCHW, square LiteRT validation, single-view C++ decode). |
| Python 3.11 minimum, `torch>=2.5`, `torchvision>=0.20`, `supervision>=0.34` documented | Required by upstream 1.14.0; `deploy/requirements.txt` resolves them and the README/exports guide no longer claim 3.10 support. |
| README change limited to the version tables, Python floor and ExecuTorch row | No build option, backend runtime version, Docker image or C++ behaviour moves; the tables are checked by `check_version_sync.sh`. |

## Context

- `versions.env` owns `RFDETR_VERSION`, `EXECUTORCH_VERSION`, `LITERT_VERSION` and
  `LITERT_TORCH_VERSION`; `scripts/check_version_sync.sh` verifies the restatements in
  `deploy/requirements.txt`, `deploy/requirements-litert.txt` and the README tables.
- `docs/export.md` carries the per-release history under "Upstream export changes", the ExecuTorch
  install note (which assumed the extra pins one minor) and the LiteRT keypoint note (which assumed
  upstream always rejects keypoints); all three are updated here.
- `docs/building.md` repeats the "extra pins one ExecuTorch minor" claim in the install-prefix
  section and must match the new `>=1.5,<1.7` range.
- `docs/advanced-usage.md` describes the LiteRT adapter as adapting an unconditional upstream
  refusal; 1.14.1 makes that refusal conditional on `litert-torch < 0.12.0`.
- Verification without a GPU: version sync, default ONNX Runtime build and CTest, format check,
  clang-tidy and cppcheck, Python export-script unit tests, a fresh Python 3.11 `rfdetr[onnx]`
  1.14.1 environment exporting a real model and running `inference_app`, and the LiteRT adapter
  tests in a fresh `rfdetr[litert]` 1.14.1 environment.
