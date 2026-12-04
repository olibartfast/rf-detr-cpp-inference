# RF-DETR 1.13.0 alignment

## Scope

Align `RFDETR_VERSION` and the export tooling with official
[RF-DETR 1.13.0](https://github.com/roboflow/rf-detr/releases/tag/1.13.0), and fold in the skipped
[1.12.1](https://github.com/roboflow/rf-detr/releases/tag/1.12.1) patch, fulfilling the roadmap
standing obligation. Baseline upstream tags: `1.12.1` = `f29e2a8`, `1.13.0` = `db547ad8`.

| In | Paths |
|---|---|
| Python pin and guidance | `versions.env`, `deploy/requirements.txt`, `README.md`, `docs/export.md`, `docs/building.md` |
| ExecuTorch runtime pin | `versions.env`, `dockerfile.executorch`, `README.md`, `docs/export.md` |
| EXIF-upright image decoding | `src/exif_orientation.{hpp,cpp}` (new), `src/media.cpp`, `src/rfdetr_inference.cpp`, `CMakeLists.txt`, `tests/unit/test_exif_orientation.cpp`, `tests/data/exif/` |
| Alignment evidence | `CHANGELOG.md`, `specs/tech-stack.md` (if a restatement moves), this directory |

Out: TTA, the new ExecuTorch TensorRT delegate, INT8, Core ML/OpenVINO export, training or dataset
behaviour, new model sizes, batch > 1, and any change to the exported tensor contract.

## Contract classification

| Question | Answer |
|---|---|
| Exported inputs | Unchanged: `input [1,3,H,W] float32`, ImageNet normalisation, half-pixel bilinear resize, opset 17 (`OnnxConfig.opset_version` at `src/rfdetr/export/_onnx/exporter.py:48`). |
| Exported outputs | Unchanged: `dets [1,N,4]`, `labels [1,N,C]`, `masks` for segmentation. Names, order, dtype and semantics match 1.12.0; no `validate_output_order()` change. |
| Runtime operators | ExecuTorch only. `[executorch]` moves to `executorch>=1.5,<1.6` with `torch>=2.14,<2.16`, so the C++ runtime moves to v1.5.1 with it. ONNX opset and LiteRT conversion are unchanged. |
| Public Python APIs used by `deploy/` | Unchanged. `model.export(opset_version=, batch_size=, output_name=, shape=, backend=)` keeps its signature; `_onnx/exporter.py` only adds the opt-in `int8_keep_mlp_float`. The `_litert` exporter our pose adapter hooks into is byte-identical to 1.12.0. |
| Training/dataset-only | TTA, `WeightedMultiSourceBatchSampler`, class-support gating, class-agnostic mAP, `eval_ema_only` removal, Kornia/Albumentations validation, `num_queries` padding, query-layout validation, corrupt-image errors, `numpy.complex_`. No C++ impact. |

### Why the ExecuTorch pin moves in lockstep

1.13.0's exporter requires ExecuTorch 1.5. ExecuTorch 1.5 adds PTE schema and extended-header
checks, and moved the Python runtime extension out of the wheel's link line. A 1.5-exported `.pte`
on the pinned v1.4.0 runtime is unverified at best. Pinning the runtime to **v1.5.1** — the release
upstream validated `[executorch]` against — makes exporter and runtime share one release for the
first time since 1.9.x. `EXECUTORCH_BUILD_KERNELS_OPTIMIZED` and
`executorch/extension/module/module.h` still exist at v1.5.1, so `dockerfile.executorch` and
`src/backends/executorch_backend.cpp` keep their current shape.

### Why EXIF orientation is in scope

Upstream 1.13.0 decodes tagged photos upright in `predict()`, the dataset readers and export
tracing (`rfdetr/utilities/exif.py`, `_prediction/core.py:426`). It is explicit that nvJPEG cannot
apply the tag, so an oriented image is decoded on the CPU instead of being left encoded for the
GPU.

This project currently disagrees with itself:

| Path | 1.12.0 behaviour | 1.13.0 upstream |
|---|---|---|
| `USE_OPENCV`, `src/media.cpp:123` | upright (OpenCV applies the tag) | upright |
| stb, `src/media.cpp:144` | ignored | upright |
| CUDA nvJPEG, `src/gpu/jpeg_decoder.cpp` | ignored | decoded on CPU and turned |
| DALI encoded, `preprocess_encoded_*.dali` | ignored | not used upstream |

Two media backends of the same application therefore report different detections for the same
phone photo. The fix restores internal consistency, matches upstream, and is testable without a
model.

## Decisions

| Decision | Reason |
|---|---|
| One alignment pass covers 1.12.1 and 1.13.0 | 1.12.1's only source diff is `_prediction/core.py` (batching, NaN/config validation, mask-copy memory); no export or postprocess change, so it is a pin bump. |
| EXIF parsing is hand-rolled, no new dependency | `specs/tech-stack.md` owns the pins and a new dependency needs approval. The needed subset — JPEG APP1/TIFF IFD0 tag `0x0112`, PNG `eXIf` — is ~150 lines. XMP-only orientation and PNG `Raw profile type exif` are documented as out of scope; they are rare and Pillow-only. |
| `load_image` applies the turn for stb, not OpenCV | OpenCV already honours the tag; re-applying would double-rotate. The `USE_OPENCV` branch stays untouched. |
| GPU encoded paths fall back to CPU decode when orientation ≠ 1 | Mirrors upstream's stated nvJPEG policy: the GPU decoders cannot apply the tag, and a host-side decode plus one H2D is cheap for the rare tagged still. The steady-state video path never carries EXIF. |
| DALI still-image fallback uses the existing `preprocess_frame_*.dali` pipeline | The pipeline is already checked in for 432/576 and constructed lazily by the video path; reusing it avoids a second preprocessor implementation. |
| Postprocess change (#1767) needs no C++ edit | Upstream widens FP16/BF16 boxes before `cxcywh→xyxy`. This project's decode is FP32 and TensorRT engine I/O is FP32 by contract (`specs/tech-stack.md`), so the half-precision path does not exist here. |
| ExecuTorch TensorRT export is out of scope | `backend="tensorrt"` writes a `.pte` carrying a Torch-TensorRT engine. The C++ backend links only the XNNPACK/portable delegate; running it would need the Torch-TensorRT executorch runtime and a CUDA device. `[executorch-tensorrt]` also conflicts with `[executorch]` upstream. |
| TTA is out of scope | Multi-view fusion happens around the model; the exported graph and C++ `predict` path are single-view, and no tensor contract moves. |

## Context

- `src/media.cpp:144` is the only stb decode site; `src/media.cpp:123` is the OpenCV site.
- `src/rfdetr_inference.cpp:700` (`run_gpu_image`, CUDA) already has a host fallback: `probe()` false
  → `load_image` → upload. Orientation ≠ 1 can select that branch.
- `src/rfdetr_inference.cpp:748` (`run_gpu_image`, DALI) has no fallback and feeds
  `process_encoded`; `src/rfdetr_inference.cpp:809` (`run_gpu_frame`, DALI) lazily builds
  `preprocess_frame_*.dali`, which the fallback can reuse.
- Unit tests: `tests/unit/test_cli_options.cpp` shows the GTest style; `CMakeLists.txt:457` is the
  `UNIT_TEST_SOURCES` list to extend. `tests/data/` already carries checked-in image fixtures.
- `scripts/check_version_sync.sh` guards `dockerfile.executorch` `ARG` defaults, `deploy/requirements.txt`
  and the README version tables.
- CI compiles but never runs TensorRT, DALI, CUDA or ExecuTorch (`specs/tech-stack.md`); those
  checks are hardware work recorded in `validation.md`.

## Open questions resolved during implementation

- Whether ExecuTorch v1.5.1's source build still needs the `extension/evalue_util` install-path
  sed (documented as fixed in v1.4.0). Keep the sed; it is a no-op when the pattern is absent.
- Whether re-exported ONNX graphs are byte-identical to 1.12.0's. Not a contract requirement; the
  check is detection/segmentation/keypoint outputs and names.
