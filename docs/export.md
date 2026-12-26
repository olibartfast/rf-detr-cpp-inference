# **RF-DETR Export Instructions**  

Follow the procedure listed at https://rfdetr.roboflow.com/learn/deploy/
## Requirements

> [!IMPORTANT]
> - Python version: **3.11+** (required by upstream `rfdetr` 1.14.0+; PyTorch >= 2.5 and TorchVision >= 0.20)
> - Starting with RF-DETR 1.6.0, the export extra was renamed: use `pip install rfdetr[onnx]`
> - **Export package**: the `rfdetr[onnx]` pin in [`deploy/requirements.txt`](../deploy/requirements.txt) (`RFDETR_VERSION` in [`versions.env`](../versions.env))
> - Starting with RF-DETR 1.7.0, ONNX exports use variant filenames (e.g. `rfdetr-medium.onnx`, `rfdetr-seg-medium.onnx`) instead of the generic `inference_model.onnx`
> - The `--simplify` flag was removed in 1.8.0 (already deprecated in 1.7.0). Export scripts no longer accept it.
> - RF-DETR 1.8.x adds keypoint model export support via `RFDETRKeypointPreview`.
> - 1.9.0 relaxes the `onnxsim` pin to `>=0.7.0`. Earlier releases pinned `<0.6.0`, which had no prebuilt wheels for CPython 3.11/3.13 and made `pip install rfdetr[onnx]` hang building it from source — relevant here because this guide recommends a 3.11 venv.
> - 1.9.0 fixes ONNX export at a non-native resolution, which previously crashed.
> - 1.9.0 adds ExecuTorch (`.pte`) export via `rfdetr[executorch]`; see [ExecuTorch Model Export](#executorch-model-export).
> - 1.9.2 changes hierarchical COCO label mapping: unannotated grouping categories no longer consume a class slot, and all splits share the training split mapping. Retrain pre-1.9.2 checkpoints when adopting the re-filtered label space; otherwise per-class metrics can be misaligned. Exported model I/O is unchanged.
> - 1.9.1 gates the extras to interpreters that ship wheels: `[onnx]` pins `onnxruntime<1.24` on Python 3.10 (newer releases dropped cp310 wheels), and `[executorch]` installs empty on Python 3.14 (ExecuTorch ships cp310–cp313 only). On the recommended 3.11 venv both resolve exactly as before.
> - 1.9.1 makes the exported models' own inference helpers resize the way `predict()` does (bilinear, half-pixel centers, `antialias=False`) instead of PIL's antialiased filters. This C++ project already resizes that way — see [Preprocessing parity](#preprocessing-parity) — so exported ONNX/`.pte` models score here exactly as they did before; only upstream's Python-side ONNX/TFLite inference and INT8 calibration change. Re-export INT8 TFLite models if you ship any (not consumed by this project).
> - 1.9.1 speeds up ExecuTorch/XNNPACK export ~2.5× by recombining undelegated `addmm` into `aten.linear`. **This changes which kernels the `.pte` needs at run time** — see [ExecuTorch Model Export](#executorch-model-export).
> - 1.9.2 changes nothing on the export or inference path — it is a training/dataset release. One item to know before retraining: hierarchical COCO datasets (Roboflow exports carrying a synthetic unannotated root category) no longer let that root consume a label slot, and `train`/`valid`/`test` now share one label mapping derived from `train`. A model retrained after that change has a different class layout than one trained before it, so **the label file you pass to `inference_app` must come from the same side of the change as the checkpoint**.
> - 1.9.3 makes exported-model decoding multi-label. Its ONNX/TFLite reference decoders had been taking a per-query `argmax`, so any query scoring above threshold on more than one class silently lost the rest; they now rank the flattened *(query, class)* grid the way `PostProcess._select_topk` does. `PostProcess` itself switched from `torch.topk` to a stable `argsort`, fixing the tie order to descending score, then ascending flattened index. **This project's C++ postprocessing mirrors both changes** — see [How detections are selected](advanced-usage.md#how-detections-are-selected).
> - 1.9.3 also fixes `SegmentationHead`'s `skip_blocks` branch to apply the learned `spatial_features_proj`. That is a training-loss fix only: the export path already applied the projection unconditionally, so exported models are byte-identical and no re-export is needed.
> - 1.9.4 makes the background logit slot explicit, via a `background_class_id` argument on the same reference decoders (`-1` default, `None` to keep every slot, `0` for background-first checkpoints). Mirrored here as `--background-class-id`. Note upstream's `-1` default mis-decodes the official pretrained COCO weights — a real foreground category occupies their final slot — which is why the C++ default is `0`; see the flag's README entry.
> - 1.9.4 also stops the TFLite helper from treating any lone rank-4 output as a segmentation mask (a keypoint export's `pred_keypoints` could be upsampled into `Detections.mask`). Not reachable here: this project selects output tensors by position under an explicit `--segmentation` / `--keypoint` mode, never by guessing from rank.
> - 1.10.0 is primarily training and Python `predict()` performance work. Exported input/output names, order, shapes, dtypes, and decode semantics are unchanged. It adds `output_name` to `RFDETR.export()`; this repository's scripts pass it explicitly and report the returned path so their documented filenames stay stable.
> - Without `output_name`, 1.10.0 encodes load-bearing details in generated names: ExecuTorch adds its delegate (for example `_xnnpack.pte`) and TensorRT adds its resolved precision (`_fp16.trt` or `_fp32.trt`).
> - The remaining 1.9.2–1.9.4 fixes are training, augmentation, dataset, and TFLite-conversion changes with no bearing on an exported detection/segmentation/keypoint model.
> - 1.11.0 restructures export internals into one `Exporter` class per format (`rfdetr.export._onnx.exporter.export_onnx` → `OnnxExporter`, and so on) and removes `RFDETR.optimize_for_inference()`. `RFDETR.export()` is unchanged, and it is the only export API the `deploy/` scripts call. It also adds OpenVINO, LiteRT and Core AI export and dynamic-batch TensorRT engines; this project now consumes direct LiteRT exports, while every tensor contract here remains batch 1.
> - 1.11.0 makes `export(format="tensorrt", fp16=True)` build a real FP16 engine on TensorRT 11 by casting the ONNX graph to FP16 with float32 I/O; see [TensorRT 11 and FP16](#tensorrt-11-and-fp16).
> - 1.11.2 rewrites three ONNX patterns that ONNX Runtime's CoreML provider rejects, including the segmentation head's `Einsum` (now a `MatMul`), and 1.11.0 reshapes the keypoint decode. Exported input/output names, order, shapes, dtypes and opset are unchanged, and detection, segmentation and keypoint exports give bit-identical outputs to 1.10.1.
> - 1.11.2 caps the `[executorch]` extra at ExecuTorch `>=1.3,<1.4`; see [ExecuTorch Model Export](#executorch-model-export).
> - The rest of 1.11.0–1.11.2 is training, dataset, evaluation, threading and Python-side inference work (LoRA checkpoint loading, crowd-region mAP, `predict()` thread safety, `class_names` validation) with no bearing on an exported model.

### Upstream export changes

The alignment to [RF-DETR 1.14.1](https://github.com/roboflow/rf-detr/releases/tag/1.14.1)
(folding in [1.14.0](https://github.com/roboflow/rf-detr/releases/tag/1.14.0) and the skipped
[1.13.2](https://github.com/roboflow/rf-detr/releases/tag/1.13.2) patch) keeps the default
ImageNet preprocessing and raw boxes/class-logits/masks/keypoints contract for square models.
Names, order, shapes, dtypes and opset 17 are unchanged.

1.14.1 adds native LiteRT keypoint export when `litert-torch>=0.12.0` is installed. This project
keeps its `litert-torch` 0.10.0 / `ai-edge-litert` 2.3.0 pins and the
`deploy/litert_keypoint_export.py` Linear reshape adapter: 0.12.0 requires
`ai-edge-litert>=2.5.0` (a native SDK bump) and its `litert-converter 0.7` has no Linux arm64
wheel, while the adapter's private hooks are unchanged in 1.14.1. The `[executorch]` extra widens
to `>=1.5,<1.7`; ExecuTorch 1.6 pins `torch==2.15.0`, and upstream still validates 1.5.1, so this
project keeps `EXECUTORCH_VERSION=v1.5.1` and installs it explicitly in the export environment.
Upstream also fixes ONNX export of a CUDA-configured model on a machine without CUDA, rejects
unknown `write_export_metadata()` keywords, ignores COCO crowd regions in F1/precision/recall, and
fixes training/resume and Kornia augmentation behaviour. Detection and segmentation `class_names`
for `dataset_file="coco"` and `"o365"` are now indexed by category ID (91 entries for standard COCO
instead of 80); this C++ application still uses its own label file, and the export metadata sidecar
is not consumed here.

1.14.0 is a minor release: non-square `(height, width)` resolution from construction through
export, four-channel prediction, byte image transfer, full-step CUDA graph training, and TTA/WBF
default changes. The C++ runtime contract is unchanged because none of these are consumed here:
`Config::resolution` is scalar, the LiteRT contract requires square NCHW input, the DALI pipelines
are square (432/576), and the C++ path is single-view RGB. The `deploy/` scripts keep exporting
square models. Breaking Python requirements for `deploy/` are Python 3.11+, `torch>=2.5.0`,
`torchvision>=0.20.0` and `supervision>=0.34.0`. The `[onnx]` extra drops its Python 3.10
`onnxruntime` split. The `[tensorrt]` extra adds `onnxconverter-common`/`onnx` alongside
TensorRT `<11.5`; the TensorRT exporter internals were split into modules without changing
float32 I/O, and `trt_metadata=True` no longer overwrites a `<engine>.json` written by rfdetr 1.12
or 1.13 (rename or remove it first). `write_export_metadata()` accepts only keywords `export()`
accepts, and metadata sidecars are removed when conversion cannot publish new metadata.

1.13.2 is a drop-in patch: Core ML Neural Engine query selection, keypoint checkpoint class names,
HTTPS/SHA-256 COCO downloads, DDP evaluation sharding, 16-bit grayscale handling in calibration
images, and a `query_indices` tensor added to Python `PostProcess` result dicts (Python-only;
the exported tensors and their decoding are unchanged).

The alignment to [RF-DETR 1.13.0](https://github.com/roboflow/rf-detr/releases/tag/1.13.0)
(which also folds in the skipped [1.12.1](https://github.com/roboflow/rf-detr/releases/tag/1.12.1)
patch) keeps the default ImageNet preprocessing and raw boxes/class-logits/masks/keypoints
contract. Names, order, shapes, dtypes and opset 17 are unchanged from 1.12.0.

1.13.1 is a training and packaging patch with no exporter change: the `_onnx`, `_executorch` and
`_litert` exporter sources this project uses are unchanged from 1.13.0, so the exported graph is
unchanged.
It raises the `pyDeprecate` requirement to `>=0.12,<0.17` (an existing environment must upgrade,
not leave 0.9 installed) and adjusts the float16 CoreML graph for Atto, Femto and Pico; CoreML is
not consumed here. Upstream also notes that `rfdetr_plus` 1.3.1 changes the ONNX graph for those
three compact models — outside this project's `--model_type` choices (nano through 2xlarge).

- 1.13.0 reads tagged photos **upright** in `predict()`, the dataset readers and export tracing.
  Upstream states that nvJPEG cannot apply the tag, so an oriented image is decoded on the CPU
  instead of being left encoded for the GPU. This project now applies the same turn in its stb
  decoder and takes the same CPU fallback on the CUDA and DALI encoded paths; see
  [Preprocessing parity](#preprocessing-parity).
- 1.13.0 moves the `[executorch]` extra to a newer ExecuTorch minor with a matching torch
  range. `EXECUTORCH_VERSION` moves to the release upstream validates, so the exporter and the
  C++ runtime now share one version. That release adds PTE schema and extended-header checks;
  do not mix a `.pte` with a runtime from a different ExecuTorch release.
- 1.13.0 adds `backend="tensorrt"` to ExecuTorch export: a `.pte` carrying a Torch-TensorRT
  engine, built with `rfdetr[executorch-tensorrt]`. This project's C++ backend links only the
  XNNPACK/portable delegate, so that artifact cannot run here; use `format="tensorrt"` for a
  native TensorRT engine or `backend="xnnpack"` for a portable `.pte`.
- 1.13.0 adds test-time augmentation (`predict(tta=...)`) and an ExecuTorch TensorRT backend.
  TTA fuses several views around the model; the exported graph and this project's single-view
  path are unchanged. Neither adds a C++ runtime feature.
- 1.13.0 drops `transformers` from the core install. Released models build, export and predict
  without it; this project's `deploy/` scripts never imported it. `pillow>=11.0` is now a core
  requirement and comes in with `rfdetr[onnx]`.
- 1.13.0 moves the model-weight cache to `$XDG_CACHE_HOME/roboflow/models` (default
  `~/.cache/roboflow/models`), keeping an existing `~/.roboflow/models` until the new directory
  exists. `RF_HOME` still pins an exact directory. Nothing in this project reads the cache path.
- 1.12.1 is a drop-in patch: it touches only `_prediction/core.py` (fixed-batch batching, NaN and
  `TrainConfig` validation, a lighter segmentation mask copy). No export or postprocess change.
- 1.13.0 widens half-precision boxes before `cxcywh→xyxy` in `PostProcess` and the Python ONNX
  decoder, so a narrow FP16 box no longer collapses to zero width. This project decodes FP32 and
  requires float32 TensorRT engine I/O, so the change does not reach the C++ postprocessors.

The 1.12.0 changes below still apply:

- ONNX export no longer runs the old optimizer/simplifier. The `[onnx]` extra no longer installs
  `onnxsim`, `polygraphy` or `onnx_graphsurgeon`; use `[tensorrt]` for Python engine export and
  `[tflite]` for the separate ONNX conversion route. Existing plain ONNX export helpers need no
  replacement dependency.
- Export metadata is embedded in ONNX and written as `<artifact>.rfdetr.json` beside other
  formats. The C++ application does not consume it: continue supplying the matching labels,
  task flags and keypoint schema. Keep sidecars when using upstream's Python runtime.
- XNNPACK export decomposes attention and folds constants before delegation. Re-exporting can
  change delegate coverage and required runtime operators, so verify new `.pte` files against
  the pinned native runtime rather than extending earlier parity measurements to them.
- Direct LiteRT export uses pixel-row deformable-attention sampling. The experimental pose
  helper adapts the early keypoint rejection when `litert-torch` is older than 0.12.0, retains
  real keypoint output metadata and applies the existing Linear reshape check. Upstream 1.14.1
  accepts keypoint models natively from 0.12.0, but this project still pins 0.10.0 with the
  helper. Detection and segmentation use upstream conversion.

New Python inference/streaming APIs, TTA and optional INT8 exports do not add C++ runtime
features. Compatibility of regenerated models must be established by the alignment's real-model
checks; see [the validation record](../specs/features/2026-12-04-rfdetr-1.13.0-alignment/validation.md).

## Setup Virtual Environment

```bash
# install python3.11 on Ubuntu 24.04
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.11

sudo apt install python3.11-venv python3.11-distutils -y

# Create virtual environment with Python 3.11
python3.11 -m venv rfdetr_venv
source rfdetr_venv/bin/activate

# Install RF-DETR with export dependencies (tested version)
pip install -r deploy/requirements.txt
```

---

## Preprocessing parity

An exported model only reproduces `predict()`'s numbers if the caller resizes the way `predict()`
does: **bilinear, half-pixel centers, no antialias filter**, on the raw tensor, then ImageNet
mean/std normalization. 1.9.1 added `rfdetr/export/_resize.py` and routed upstream's own ONNX/TFLite
inference helpers, INT8 calibration, and benchmark paths through it, replacing
`PIL.Image.resize(BILINEAR)` — which low-pass filters on downscale and drifts from training.

This project's C++ preprocessing (`media.cpp::preprocess_bgr_image`) uses exactly that convention:
`src = (dst + 0.5) * scale - 0.5`, clamped into the source extent, with a plain 2×2 bilinear tap and
no area averaging. Segmentation mask upsampling (`resize_threshold_mask`, and the CUDA kernel behind
`--gpu-postprocess`) uses the same formula.

### Image orientation

Since 1.13.0 upstream turns a photo upright for its EXIF orientation before resizing, in
`predict()`, the dataset readers and export tracing. The tag is metadata, not pixels, so every
decoder has to apply it itself. This project now does the same:

- The stb decoder (`load_image`, the default media backend) parses the JPEG APP1 / PNG `eXIf`
  TIFF block and applies the corresponding transpose to the decoded BGR buffer.
- The OpenCV backend already applies the tag in `cv::imread`; it is left alone rather than turned
  twice.
- The CUDA nvJPEG and DALI encoded still-image paths cannot apply the tag. When it is present they
  take the same CPU decode-and-upload fallback upstream documents for nvJPEG. The DALI fallback
  feeds the already-decoded frame through `preprocess_frame_*.dali`.
- Video frames carry no EXIF; the video path is unchanged.

XMP-only orientation and PNG `Raw profile type exif` are not read. Pillow applies those too, so a
file that stores orientation only in XMP can still display upright in Python and rotated here; the
ordinary EXIF block — what cameras actually write — is covered.

Writing the convention down exposed one divergence, fixed in this release: the C++ clamped the
derived *sample index* rather than the *source coordinate*, so output pixels mapping before the first
source pixel kept a negative interpolation weight and extrapolated past the edge instead of holding
it. Mask upsampling always upscales, so this affected the leading rows and columns of every mask.
The convention is now locked in by `PreprocessFrame.ResizeIsAntialiasFree`,
`MaskResize.HalfPixelCenterBilinear`, `MaskResize.LeadingEdgeClampsInsteadOfExtrapolating`, and
`PreprocessFrame.UpscaleDoesNotExtrapolatePastEdge`.

---

## Detection Model Export

### ONNX Export for ONNX Runtime

RF-DETR supports exporting detection models to the ONNX format, which enables interoperability with various inference frameworks and can improve deployment efficiency.

```python
from rfdetr import RFDETRMedium  # or RFDETRNano/Small/Medium/Large

model = RFDETRMedium(pretrain_weights=<CHECKPOINT_PATH>)

model.export()
```

**Model Outputs:**
- `dets`: Bounding boxes `[batch, num_queries, 4]` in cxcywh format (normalized)
- `labels`: Class logits `[batch, num_queries, num_classes]`

This command saves the ONNX model to the `output` directory as `rfdetr-medium.onnx` (filename includes the model variant).

---

## Segmentation Model Export

### ONNX Export for Instance Segmentation

For instance segmentation, use the sized `RFDETRSeg*` model classes or the provided export script.

#### Using Python Script

```bash
python deploy/export_segmentation.py --model_type medium --input_size 432
```

**Available Options:**
- `--model_type`: Model type: `nano`, `small`, `medium`, `large`, `xlarge`, `2xlarge` (default: medium)
- `--output_dir`: Path to save exported model (default: `output`)
- `--opset_version`: ONNX opset version (default: 17)
- `--batch_size`: Batch size for export (default: 1)
- `--input_size`: Input image size (default: 640)

#### Using Python API

```python
from rfdetr import RFDETRSegMedium  # or RFDETRSegNano/Small/Large/XLarge/2XLarge

model = RFDETRSegMedium(pretrain_weights=<CHECKPOINT_PATH>)

model.export(
    opset_version=17,
    batch_size=1
)
```

**Model Outputs:**
- `dets`: Bounding boxes `[batch, num_queries, 4]` in cxcywh format (normalized)
- `labels`: Class logits `[batch, num_queries, num_classes]`
- `masks`: Segmentation masks `[batch, num_queries, mask_h, mask_w]` (e.g., 108x108)

This command saves the ONNX segmentation model to the `output` directory as `rfdetr-seg-medium.onnx`.

---

## Keypoint Model Export

### ONNX Export for Keypoint Detection

RF-DETR 1.8.x adds keypoint detection via `RFDETRKeypointPreview`. Export with the provided script:

```bash
python deploy/export_keypoint.py
```

**Available Options:**
- `--output_dir`: Path to save exported model (default: `output`)
- `--opset_version`: ONNX opset version (default: 17)
- `--batch_size`: Batch size for export (default: 1)
- `--input_size`: Input image size (default: 576, model resolution). Must be divisible by 24 (`patch_size=12` × `num_windows=2`).
- `--device`: Device for export, e.g. `cpu` or `cuda` (default: RF-DETR auto)

**Model Outputs:**
- `dets`: Bounding boxes `[batch, num_queries, 4]` in cxcywh format (normalized)
- `labels`: Class logits `[batch, num_queries, num_keypoint_classes]` (preview model: 2 classes for COCO person)
- `keypoints`: Keypoints `[batch, num_queries, C*K_max, 8]` where C = keypoint classes, K_max = max keypoints per class

This command saves the ONNX keypoint model to the `output` directory as `rfdetr-keypoint-preview.onnx`. The export script also writes a compatibility copy as `rfdetr-keypoint.onnx`.

> [!NOTE]
> **Keypoint schema: the official checkpoint is background-first; active-first needs a flag.**
> The `RFDETRKeypointPreview` checkpoint this script exports is background-first
> (`num_keypoints_per_class=[0, 17]`): `labels` has 2 classes and `keypoints` has `2 × 17 = 34`
> channels, which the default `Config::keypoint_counts {0, 17}` decodes directly.
> Upstream 1.8.2 changed the *default* schema to active-first `[17]`
> ([#1160](https://github.com/roboflow/rf-detr/pull/1160)) for models configured that way — a
> single keypoint class with `17` channels and no background slot. Decode such an export with
> `--keypoint-counts 17 --background-class-id none`.
> Separately, re-export any keypoint model built with 1.8.0: 1.8.1
> [#1135](https://github.com/roboflow/rf-detr/pull/1135) fixed eval-mode query routing, and
> export traces the eval graph.

> [!NOTE]
> `RFDETRKeypointPreview` is a Preview API — tensor layout may change in future releases.

---

## ExecuTorch Model Export

RF-DETR 1.9.0 adds ExecuTorch (`.pte`) export for on-device inference. The C++ side runs these
through the ExecuTorch backend (`-DUSE_EXECUTORCH=ON`).

```bash
source scripts/versions.sh   # exports RFDETR_VERSION and EXECUTORCH_VERSION
pip install "rfdetr[executorch]==${RFDETR_VERSION}" "executorch==${EXECUTORCH_VERSION#v}"
pip show executorch   # confirm the pinned runtime version was installed
```

`deploy/export_executorch.py` passes an explicit `output_name`, preserving names such as
`rfdetr-medium.pte`. Calling upstream 1.10.0 directly without that argument produces
`rfdetr-medium_xnnpack.pte` for the default delegate.

> [!IMPORTANT]
> Since rfdetr 1.14.1 the `[executorch]` extra accepts `executorch>=1.5,<1.7`, so a plain install
> can resolve ExecuTorch 1.6.0 (which pins `torch==2.15.0`). `EXECUTORCH_VERSION` in
> [`versions.env`](../versions.env) stays on v1.5.1 — the release upstream validates the extra
> against — and the exporter and the C++ runtime must share one ExecuTorch release. Install that
> exact version alongside the extra (`executorch==${EXECUTORCH_VERSION#v}`) rather than relying on
> the range.
>
> ExecuTorch 1.5 adds PTE schema and extended-header checks, so a `.pte` from one release may not
> load on a runtime from another. Re-export after any pin change and run the alignment's native
> check. Results matched the ONNX export to 1e-6 on earlier releases; see
> [the 1.11.2 record](../specs/features/2026-10-06-rfdetr-1.11.2-alignment/validation.md).
> Run the export with the venv activated: ExecuTorch calls the `flatc` binary installed in the
> venv's `bin/`, and fails with `No such file or directory: 'flatc'` when that is not on `PATH`.

> [!WARNING]
> **A 1.9.1+ `.pte` needs the optimized kernel set.** 1.9.1 recombines the `addmm` ops XNNPACK
> leaves un-delegated back into `aten.linear` — 6 such calls in an `RFDETRNano` export at 384×384,
> which is where its ~2.5× XNNPACK speedup comes from. `aten::linear.out` is registered only by
> ExecuTorch's optimized kernels; the portable set registers `addmm.out` and `mm.out` but not
> `linear.out`, so a portable-only runtime fails at load with an unregistered-operator error.
> Build the ExecuTorch prefix with `-DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON` (it defaults to `OFF`);
> see [Building the ExecuTorch install
> prefix](building.md#building-the-executorch-install-prefix). The C++ build links
> `optimized_native_cpu_ops_lib` when the prefix has it and warns at configure time when it does not.

### Using Python Script

```bash
python deploy/export_executorch.py --model_type medium --input_size 640
```

**Available Options:**
- `--model_type`: Model type: `nano`, `small`, `medium`, `large`, `xlarge`, `2xlarge` (default: medium)
- `--output_dir`: Path to save exported model (default: `output`)
- `--batch_size`: Batch size for export (default: 1)
- `--input_size`: Input image size (default: 640)
- `--backend`: `xnnpack` (CPU, fp32), `coreml` (Apple, fp16), or `qnn` (Qualcomm HTP, fp16) (default: xnnpack)
- `--soc`: Target SoC identifier, required when `--backend qnn` (e.g. `SM8650`)

> [!IMPORTANT]
> **Only `--backend xnnpack` produces a `.pte` this project can run.** The delegate is baked into
> the program and must be linked into the runtime to self-register, but `-DEXECUTORCH_DELEGATE`
> accepts only `xnnpack` or `portable` — there is no `coreml` or `qnn` delegate in this build. A
> CoreML or QNN `.pte` therefore fails at load with `Backend ... is not registered`. Those options
> exist for exporting to a *different* ExecuTorch runtime; the script warns before and after export.
> Note also that `portable` is only useful for a `.pte` exported with no delegate at all — every
> `rfdetr` ExecuTorch export applies one, so `xnnpack` is the setting that matches this workflow.

### Using Python API

```python
from rfdetr import RFDETRMedium  # or RFDETRNano/Small/Large/XLarge/2XLarge

model = RFDETRMedium(pretrain_weights=<CHECKPOINT_PATH>)

model.export(format="executorch", backend="xnnpack")
```

**Model Outputs** (same layout and order as the ONNX detection export):
- `dets`: Bounding boxes `[batch, num_queries, 4]` in cxcywh format (normalized)
- `labels`: Class logits `[batch, num_queries, num_classes]`

This saves the model to the `output` directory as `rfdetr-medium.pte`.

> [!IMPORTANT]
> The delegate is baked into the `.pte` at export time, and the C++ build must link the matching
> delegate library for it to self-register. Export with `--backend xnnpack` (the default) and build
> with `-DEXECUTORCH_DELEGATE=xnnpack` (also the default). A mismatch fails at run time, not at link
> time. The ExecuTorch backend checks at load that the program returns `dets` before `labels` and
> refuses to run otherwise, rather than decoding class logits as box coordinates.

> [!NOTE]
> ExecuTorch's `format="executorch"` with `backend="coreml"` produces a `.pte` and is distinct from
> `format="coreml"`, which produces a native `.mlpackage`. This project consumes `.pte` only.

> [!WARNING]
> **`FileNotFoundError: [Errno 2] No such file or directory: 'flatc'`** — `.pte` serialization shells
> out to the `flatc` FlatBuffers compiler, which ships in the venv's `bin/`. ExecuTorch resolves it
> from `PATH`, so invoking the interpreter by absolute path (`/path/to/venv/bin/python export.py`)
> without activating the venv fails. Either `source <venv>/bin/activate` first, or put the venv's
> `bin` on `PATH` for the command.

### Verified ONNX / ExecuTorch parity

`rf-detr-nano.pth` exported at 384×384 to both formats and run through `inference_app` produced
identical detections — same count, classes, and order at thresholds 0.5 and 0.05, with a maximum
box delta of 1e-4 px and score delta of 1e-6. The ExecuTorch backend requires no preprocessing or
postprocessing differences from the ONNX Runtime path.

Re-run for 1.9.1 (`rfdetr[onnx,executorch]==1.9.1`, ExecuTorch runtime v1.4.0 built with
`EXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON`, `data/dog.jpg`): both backends found the same 3 detections
with boxes equal to every printed digit and scores differing by at most 1e-6 (`car` 0.854236 vs
0.854237). Against the previous portable-only prefix the same `.pte` refused to run:

```
E executorch:method.cpp:819] Missing operator: [29] aten::linear.out
E executorch:method.cpp:1125] There are 6 instructions don't have corresponding operator registered
Error: ExecuTorch forward() failed with error code 20
```

Re-run for 1.13.0 with the runtime and exporter on the same ExecuTorch release
(`EXECUTORCH_VERSION`, optimized kernels, XNNPACK, detection Nano at 384): the `.pte` and the ONNX
export of the same weights produce the same 3 detections, boxes equal to every printed digit and
scores differing by at most 1e-6 (`dog` 0.940137 vs 0.940138). The earlier cross-version split is
gone.

---

## LiteRT Model Export

Install the checked LiteRT export requirements in a fresh Python 3.11 environment:

```bash
python3.11 -m venv .venv-litert
source .venv-litert/bin/activate
python -m pip install -r deploy/requirements-litert.txt
python deploy/export_litert.py --model_type nano --output_dir output
python deploy/export_litert.py --model_type nano --segmentation --output_dir output
python deploy/export_litert.py --keypoint --input_size 384 --output_name rfdetr-keypoint --output_dir output
./build-litert/inference_app output/rfdetr-nano.tflite data/dog.jpg data/coco-labels-91.txt
./build-litert/inference_app output/rfdetr-seg-nano.tflite data/dog.jpg data/coco-labels-91.txt --segmentation
./build-litert/inference_app output/rfdetr-keypoint.tflite person.jpg data/coco-labels-91.txt --keypoint
```

`deploy/requirements-litert.txt` restates `RFDETR_VERSION`, `LITERT_VERSION`,
`LITERT_TORCH_VERSION`, `LITERT_PYDANTIC_VERSION` and `LITERT_STRENUM_VERSION` from
`versions.env`; version sync checks all five. The Pydantic constraint is required because the converter constrains
`typing-extensions` to a release without `Sentinel`, which newer Pydantic core imports.
Install these requirements together so the resolver chooses a compatible Pydantic core;
do not edit installed packages or bypass their dependency requirements. The StrEnum backport
constraint selects a release whose declared Python range includes Python 3.11; the newer
backport release excludes it.
For a CPU-only export environment, select the matching PyTorch CPU wheels using the
[official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

This uses upstream `model.export(format="litert", batch_size=1)`, directly from PyTorch through
litert-torch. Keep its default model resolution or set `--input_size` to a supported square size.
Use `--output_name` to override the filename stem. Unlike the ONNX-to-TFLite conversion route,
this direct export preserves NCHW input and needs no custom ONNX operator kernels.

The [upstream LiteRT contract](https://github.com/roboflow/rf-detr/blob/1.14.1/docs/exports/litert.md)
is fixed float32 input `[1,3,H,H]` with the same ImageNet normalization as other backends;
positional outputs are normalized cxcywh boxes, class logits and optional NQHW mask logits.
The C++ backend validates these shapes before compilation. Quantized inputs/outputs, GPU/NPU delegates, dynamic shapes and batch sizes above 1 are unsupported.
For pose, use this project's `deploy/export_litert.py --keypoint` helper. Upstream 1.14.1 accepts
keypoint models when `litert-torch>=0.12.0`, which needs `ai-edge-litert>=2.5.0` and whose
`litert-converter 0.7` has no Linux arm64 wheel. This project pins `litert-torch 0.10.0` and
`ai-edge-litert 2.3.0`, so the helper still bypasses upstream's older-converter refusal only
inside its export context, keeps the upstream pixel-row sampling conversion and keypoint metadata,
and reshapes Linear inputs to rank 2 and restores their output shape in the private export copy;
weights and live models are unchanged. Before conversion it checks the full model's eager outputs
at `atol=rtol=1e-5`.
The runtime consumes the same keypoint tensor contract as the other backends. The exported
filename follows the upstream variant name; `--output_name` can override it.

Export remains experimental upstream; a `.tflite` extension alone does not imply compatibility.

## TensorRT Export (Optional)

For GPU deployment, you can convert the ONNX model to TensorRT format for optimized performance.

### Native Export (RF-DETR 1.9.0+)

1.9.0 can build the engine itself, without a separate `trtexec` step:

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium(pretrain_weights=<CHECKPOINT_PATH>)
model.export(format="tensorrt", fp16=True)  # alias: format="trt"
```

Requires `pip install "rfdetr[tensorrt]==${RFDETR_VERSION}"` (after `source scripts/versions.sh`), which provides `tensorrt` + `polygraphy`. The engine is built in-process through the polygraphy API rather than by shelling out to `trtexec`, so no `trtexec` binary is needed, and it is built for the local GPU architecture. Pass `fp16=False` on TensorRT builds that do not expose the FP16 builder flag. On **TensorRT 11**, `fp16=True` builds an FP16 engine from rfdetr 1.11.0 on. Earlier releases fell back to FP32 without an error ([roboflow/rf-detr#1453](https://github.com/roboflow/rf-detr/issues/1453)); see [TensorRT 11 and FP16](#tensorrt-11-and-fp16).

In 1.10.0 the default filename records the resolved precision, for example
`rfdetr-medium_fp16.trt`. Pass `output_name="model"` when an exact `model.trt` path is required.
The repository's `scripts/export_trt.sh <model.onnx> [output.engine]` remains explicit through `trtexec --saveEngine`.

Note that `[tensorrt]` no longer installs `pycuda` as of 1.9.0 — that moved to the separate `[tensorrt-bench]` extra and is only needed for `TRTInference`'s async benchmarking mode. The standard export-to-engine path is unaffected.

The `trtexec` recipes below remain valid and are what `scripts/export_trt.sh` in this repo uses; prefer them when you want to build an engine on a machine without the Python package installed.

### Detection or Segmentation Models

```bash
trtexec --onnx=/path/to/model.onnx \
        --saveEngine=/path/to/model.engine \
        --memPoolSize=workspace:4096 \
        --useCudaGraph \
        --useSpinWait \
        --warmUp=500 \
        --avgRuns=1000 \
        --duration=10
```

### Using TensorRT Docker Container

```bash
source scripts/versions.sh   # exports TENSORRT_IMAGE, derived from NGC_CONTAINER_TAG

docker run --rm -it --gpus=all \
    -v $(pwd)/exports:/exports \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v $(pwd)/model.onnx:/workspace/model.onnx \
    -w /workspace \
    "${TENSORRT_IMAGE}" \
    /bin/bash -cx "trtexec --onnx=model.onnx \
                            --saveEngine=/exports/model.engine \
                            --memPoolSize=workspace:4096 \
                            --useCudaGraph \
                            --useSpinWait \
                            --warmUp=500 \
                            --avgRuns=1000 \
                            --duration=10"
```

The recipes target the pinned TensorRT 11, which has no `--fp16`: see the next section for FP16.

### TensorRT 11 and FP16

TensorRT 11 removed weak typing, and with it `BuilderFlag::kFP16` and `trtexec --fp16`. Every
network is strongly typed: each layer runs in the precision the ONNX graph declares. rfdetr exports
are float32, so on TensorRT 11 — through `trtexec` or the C++ backend building from an `.onnx` —
you get an **FP32 engine** unless the ONNX is converted first.

`model.export(format="tensorrt", fp16=True)` does that conversion itself from rfdetr 1.11.0 on: it
casts the graph to FP16 and adds boundary casts that keep the graph inputs and outputs float32.
That is the I/O contract the C++ backend requires. The `.trt` it writes (`*_fp16.trt`) loads directly
in the C++ TensorRT 11 backend: on an RTX 3060, nano detection and segmentation engines exported by
1.11.2 ran 3.6–3.8× faster than their FP32 builds, with scores within 0.004 and mask IoU ≥ 0.998.
Run the export with the **same TensorRT version as the runtime**. The `[tensorrt]` extra only
requires `tensorrt>=8.6.1`, and an engine built by another version fails to deserialize. Inside
`nvcr.io/nvidia/tensorrt:<NGC_CONTAINER_TAG>-py3`, constrain pip to the container's TensorRT:

```bash
pip list | awk '$1=="tensorrt"{print "tensorrt=="$2}' > /tmp/trt.txt
pip install -c /tmp/trt.txt "rfdetr[tensorrt]==${RFDETR_VERSION}"
```

To build with `trtexec` or the C++ backend instead, convert the ONNX to mixed precision with NVIDIA ModelOpt AutoCast, **keeping the graph inputs and
outputs in float32** — the C++ backend exchanges float32 buffers with the engine and refuses to
load one whose I/O tensors are not float32:

```bash
pip install 'nvidia-modelopt[onnx]'
python -m modelopt.onnx.autocast \
    --onnx_path model.onnx \
    --output_path model_fp16.onnx \
    --low_precision_type fp16 \
    --keep_io_types
```

Then build from `model_fp16.onnx` as usual — `trtexec --onnx=model_fp16.onnx --saveEngine=…`
without `--fp16`, or pass it straight to `inference_app`.

> [!NOTE]
> TensorRT optimization works for both detection and segmentation models. The C++ inference engine supports ONNX Runtime, TensorRT, ExecuTorch, and LiteRT backends with compile-time backend selection — exactly one is compiled in.