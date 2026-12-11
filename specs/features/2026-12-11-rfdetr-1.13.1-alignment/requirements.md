# RF-DETR 1.13.1 alignment

## Scope

Align `RFDETR_VERSION` and the export tooling with official
[RF-DETR 1.13.1](https://github.com/roboflow/rf-detr/releases/tag/1.13.1) (`62aa476`), fulfilling the
roadmap standing obligation. This is a patch release over the
[1.13.0 alignment](../2026-12-04-rfdetr-1.13.0-alignment/requirements.md).

| In | Paths |
|---|---|
| Python pin and restatements | `versions.env`, `deploy/requirements.txt`, `deploy/requirements-litert.txt`, `README.md` |
| Export guidance | `docs/export.md` |
| Alignment evidence | `CHANGELOG.md`, `specs/roadmap.md`, this directory |

Out: any C++ change, the exported ONNX/ExecuTorch/LiteRT tensor contract, the ExecuTorch runtime
pin, CoreML/OpenVINO export, `rfdetr_plus` compact models (Atto/Femto/Pico), training or dataset
behaviour, new model sizes, batch > 1.

## Contract classification

Evidence: upstream compare `1.13.0...1.13.1`, 19 commits, inspected file by file.

| Question | Answer |
|---|---|
| Exported inputs | Unchanged: `input [1,3,H,W] float32`, ImageNet normalisation, opset 17. No file under `src/rfdetr/export/_onnx/` changed. |
| Exported outputs | Unchanged: `dets`, `labels`, and `masks` for segmentation. No `_onnx`, `_executorch` or `_litert` exporter file changed; no `validate_output_order()` change. |
| Required runtime operators | Unchanged. The `[executorch]` extra and ExecuTorch range did not move; `EXECUTORCH_VERSION` stays v1.5.1. ONNX opset and LiteRT conversion are untouched. |
| Public Python APIs used by `deploy/` | Unchanged. `RFDETR.export()` keeps its signature. `_coreml` gains a float16 RoPE-order pass (CoreML only); `_openvino`/`_tensorrt` inference facades only rename a `pyDeprecate` keyword. |
| Training/dataset-only | Yes: geometric `aug_config` transforms before the square resize, best-checkpoint hand-off to `predict()`/`export()` after `train()`, corrected `batch_size="auto"` probing, Albumentations keypoint alignment, UTF-8 annotation reads, per-class AP grouping, boolean `NestedTensor` padding mask. No C++ impact. |

The release is explicitly non-breaking. Two packaging notes:

- `pyDeprecate` moves from `>=0.9,<0.10` to `>=0.12,<0.17`, and `rfdetr.detr` imports
  `deprecate.messaging.deprecation_warning`. A fresh `pip install -r deploy/requirements.txt`
  resolves it; an existing 1.13.0 environment must upgrade rather than leave 0.9 installed.
- Upstream's ONNX guide notes that `rfdetr_plus` 1.3.1 changes the exported graph for Atto, Femto
  and Pico. Those three models are outside this project's export scripts, whose `--model_type`
  choices are nano through 2xlarge, so no re-export applies here.

## Decisions

| Decision | Reason |
|---|---|
| Pin bump only, no C++ edit | The exporter sources and the exported contract are byte-unchanged between 1.13.0 and 1.13.1; the C++ runtime consumes artifacts, not the Python package. |
| No `EXECUTORCH_VERSION` move | 1.13.1 keeps the `[executorch]` requirement that 1.13.0 introduced; v1.5.1 remains the release the exporter is validated against. |
| No LiteRT dependency move | `_litert` is untouched and `litert-torch` / Pydantic / StrEnum pins are unchanged. |
| `rfdetr_plus` compact-model note documented but out of scope | The project exports only the six standard sizes; the note cannot change an artifact produced by `deploy/`. |
| README change limited to the version tables | No build option, backend version, Docker image or user-visible behavior moves. |

## Context

- `versions.env` is the single source of truth; the pin appears as `RFDETR_VERSION` and in the
  ExecuTorch comment that names the release the extra exports with.
- `scripts/check_version_sync.sh` verifies the restatements in `deploy/requirements.txt`,
  `deploy/requirements-litert.txt` and the README version tables.
- `docs/export.md` carries the version history; 1.13.0 statements are historical and stay, with one
  1.13.1 note added and the pinned upstream LiteRT contract link moved to 1.13.1.
- Verification without a GPU: default ONNX Runtime build, CTest, a fresh 1.13.1 export of the
  cached segmentation-medium weights at 432x432, and the recorded 1.13.0 detections on
  `data/dog.jpg` as the end-to-end baseline.
