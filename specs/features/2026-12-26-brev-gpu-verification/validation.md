# Validation — Brev GPU retest (CUDA/TensorRT and DALI/TensorRT)

Rented NVIDIA RTX A6000 48 GB (compute capability 8.6), driver 595.91.07, CUDA 13.4
(`nvcc` 13.4.59), TensorRT 11.2.1.2, DALI 2.2.0, clang 18, CMake 3.28.3. Source `5d84a43`;
the subsequent ExecuTorch link-option fix and pre-release review fixes do not change the
TensorRT/CUDA/DALI runtime code. Tests ran in Docker containers with `--gpus all --ipc=host
--network host`; raw logs and outputs were collected under `/tmp/opencode/brev-results/` and
the instances were deleted (`brev ls`: no instances remain).

Every unchecked or failing item is recorded as such, never implied to pass.

## CUDA preprocessing + CUDA postprocessing (`-DUSE_GPU_PIPELINE=ON -DWERROR=ON`)

- [x] Configure/build `-DWERROR=ON` — **PASS** (41/41 targets); CLI help reports TensorRT and
      GPU flags.
- [x] Unit tests — **144/144 PASS**, including `GpuParityCudaPreprocess` 9/9 (frame max |Δ|
      `1.07288e-6` small/wide, `8.34465e-7` tall ≤ `1e-5`; encoded JPEG `0.0484678` / `0.0340904`
      / `0.0312861` ≤ `1e-1`; PNG fallback `1.07288e-6` / `1.07288e-6` / `8.34465e-7`;
      greyscale `0.0162284`), `GpuSegPostprocessParity` 6/6, `GpuParityRegression` 2/2, and
      `GpuParityCpuDeterminism` 1/1.
- [x] Four-combination integration parity (segmentation 432) — **PASS**:
      - CUDA preprocess vs CPU: max |score Δ| `0.0103302` (≤ `0.06`), centre Δ `0.404022 px`
        (≤ `7.68 px`), min mask IoU `0.993247` (≥ `0.95`).
      - CUDA postprocess vs CPU postprocess on same input: score Δ `0`, centre Δ `3.05176e-5 px`
        (≤ `1 px`), IoU `1` (≥ `0.999`).
      - PNG fallback: 4 detections, score Δ `0.0126781`, centre Δ `0.0979996 px`, IoU `0.998867`.
- [x] Real-model CLI on `data/dog.jpg`: detection 384 (CPU and `--gpu-preprocess`, 3 detections,
      max score Δ `0.007388`, max centre Δ `0.682258 px`) and segmentation 432 all four
      combinations (4 instances; CPU-post vs GPU-post identical).
- [x] 1000-frame video full CUDA pipeline — **PASS**, `Processed 1000 frames`, `10.706 s`.
- [ ] `compute-sanitizer --tool memcheck` 10-frame run — **FAIL against the no-findings gate**:
      `ERROR SUMMARY: 2 errors`, both identical CUDA API IMEX/fabric-handle errors during
      `createInferRuntime_INTERNAL`; zero kernel memory-access/leak findings.
- [ ] 1000-frame `compute-sanitizer` run — **UNRUN**: cancelled at 8m40s before completion.

## DALI preprocessing + CUDA postprocessing (`-DUSE_DALI=ON -DUSE_GPU_PIPELINE=ON -DWERROR=ON`)

- [x] Configure/build `-DWERROR=ON` — **PASS** (40/40 targets).
- [x] Unit tests — **138/138 PASS**, including `GpuParityPreprocess` 3/3 (resize max |Δ|
      `0.00875384` / `0.00875378` / `0.00875378` ≤ `2e-2`; encoded `0.0497412` / `0.0399573` /
      `0.0358272` ≤ `1e-1`; no-letterbox pass).
- [x] Four-combination integration parity (segmentation 432) — **PASS**:
      - DALI preprocess vs CPU: max |score Δ| `0.00750762` (≤ `0.06`), centre Δ `0.355865 px`
        (≤ `7.68 px`), min mask IoU `0.994363` (≥ `0.95`).
      - Same-input CUDA postprocess vs CPU postprocess: score Δ `0`, centre Δ `3.05176e-5 px`,
        IoU `1`; GPU-pre/CPU-post vs GPU-pre/GPU-post: score Δ `0`, centre Δ `7.62939e-6 px`,
        IoU `1`.
- [x] Segmentation 432 CLI all four combinations — **PASS** (4 instances each; CPU-vs-DALI max
      score Δ `0.007563`, centre Δ `0.362500 px`; CPU-post and GPU-post identical on the same
      preprocessed input).
- [x] Detection 384 CLI `--gpu-preprocess` — **FAIL as expected**: no checked-in
      `preprocess_encoded_384.dali` pipeline (only 432/576 exist). CPU/CPU detection 384 PASS
      (3 detections).
- [x] 1000-frame video DALI + CUDA postprocess — **PASS**, `Processed 1000 frames`, `11.637 s`.
- [ ] `compute-sanitizer --tool memcheck` 10-frame run — **FAIL against the no-findings gate**:
      `ERROR SUMMARY: 20 errors`, all identical CUDA API IMEX/fabric-handle errors during
      TensorRT/DALI/nvImageCodec initialization; zero memory-access/leak findings.
- [ ] 1000-frame `compute-sanitizer` run — **UNRUN**.
