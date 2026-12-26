# Validation — optiplex-3040 CPU backends (LiteRT, ExecuTorch)

Host: `optiplex-3040` (x86_64, 4-core i5-6500T, 7.2 GiB RAM, Ubuntu, GCC 15.2, CMake 4.2.3).
Source: commit `5d84a43` (develop), plus the ExecuTorch link-option fix below. Models exported
locally with pinned `rfdetr 1.14.1`, `litert-torch 0.10.0`, `ai-edge-litert 2.3.0`,
`executorch 1.5.1+cpu`, `torch 2.14.1+cpu`.

## LiteRT

- Build: `-DUSE_ONNX_RUNTIME=OFF -DUSE_LITERT=ON -DUSE_OPENCV=ON -DLITERT_ROOTDIR=<staged 2.3.0>
  -DWERROR=ON`, Unix Makefiles, GCC 15 — **PASS**.
- Unit tests: **123/123 PASS**.
- `LiteRTIntegration.MatchesPythonInterpreterAndPreservesModelOnFailedReload` against
  optiplex-local `ai-edge-litert 2.3.0` references: **PASS** for detection (384), segmentation
  (432), keypoint (384). Gates: boxes `<= 1e-5`, logits/masks/keypoints `<= 1e-3`.
  - Initial references generated on a different CPU differed by `5.67e-5` (det), `5.55e-4` /
    `9.47e-3` (seg boxes/masks), `4.37e-5` (keypoint), showing CPU-specific numerics rather than
    a backend mismatch; same-machine references pass.
- Real-model CLI (`data/dog.jpg`, labels `data/coco-labels-91.txt`):
  - detection `rfdetr-nano.tflite` (384): **PASS**, 3 detections (bicycle 0.949275, dog 0.94024,
    car 0.85656).
  - segmentation `rfdetr-seg-nano.tflite` (432): **PASS**, 4 instances.
  - keypoint `rfdetr-keypoint.tflite` (384, `--threshold 0.05`): **PASS**, 0 detections
    (no person in dog.jpg).
- Full `integration_tests` with detection+keypoint models: 4 PASS, 2 SKIPPED
  (`PoseScoreReference`, `LiteRTIntegration` without env), 1 **FAIL**:
  `RFDETRIntegrationTest.InvalidImagePath` sets `Config::resolution=224` while the fixed LiteRT
  model is 384, so constructing `RFDETRInference` throws shape mismatch before the test's
  `EXPECT_THROW` on `preprocess_image`. This is a test/config mismatch on fixed-shape models,
  not a LiteRT backend crash.
  - **Fixed in pre-release review:** the integration tests now use `Config::resolution=0`
    (auto-detect). Locally rebuilt LiteRT `-DWERROR=ON` and ran `integration_tests` with the
    detection 384 + keypoint 384 models: **5 PASS, 2 SKIPPED, 0 FAILED**; `unit_tests` 123/123.

## ExecuTorch

- Runtime prefix: local install prefix built from ExecuTorch `v1.5.1` with
  `EXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON`, XNNPACK and module/tensor/data-loader extensions.
- Build: `-DUSE_ONNX_RUNTIME=OFF -DUSE_EXECUTORCH=ON -DUSE_OPENCV=ON
  -DEXECUTORCH_ROOTDIR=<prefix> -DWERROR=ON` — **PASS**.
- Unit tests: **122/122 PASS**.
- Model export (`deploy/export_executorch.py --backend xnnpack --device cpu`):
  - detection nano 384 `.pte` (104 MB) — PASS; 3 detections in CLI (bicycle 0.949275,
    dog 0.940241, car 0.85656), matching the LiteRT/ONNX detections within ~0.002 score.
  - segmentation nano 432 `.pte` (120 MB) — PASS; 4 instances in CLI.
- `integration_tests` with detection `.pte`: **4 PASS**, 2 SKIPPED (keypoint `.pte` not exported
  by the script; pose reference not supplied), 0 FAILED.
- **Finding fixed:** after the layout split `src/CMakeLists.txt` linked `Deps::ExecuTorch`,
  `optimized_native_cpu_ops_lib` and `xnnpack_backend` as `PRIVATE` on the static library, which
  dropped their `INTERFACE_LINK_OPTIONS` (`--whole-archive`). The binary loaded the `.pte` but
  failed at forward with `Backend XnnpackBackend is not registered` (`error code 32`). Restoring
  `PUBLIC` for those three ExecuTorch link targets puts `--whole-archive` back on the link line;
  after the fix unit tests 122/122, integration 4 PASS, and both detection/segmentation CLI runs
  pass. Both Unix Makefiles and Ninja reproduced the regression before the fix.
