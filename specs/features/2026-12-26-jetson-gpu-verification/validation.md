# Validation — Jetson CUDA / TensorRT / DALI verification

Every tolerance is a number. Anything not run is reported as `UNRUN` with the reason, never implied
to pass.

## Environment

- Remote device via Tailscale: `100.122.149.16` (`jetson-nano`, aarch64 Orin, compute capability 8.7,
  6 cores, 7.3 GiB RAM, L4T R39.2.0, driver 595.78, host CUDA 13.2 / TensorRT 10.16.2).
- Container: `nvcr.io/nvidia/tensorrt:26.08-py3` (arm64 index digest
  `sha256:3b127f45630cd56bf43d2ef70d7f50a7ee37e42bda4ba11adaaa069af2098125`), TensorRT 11.2.1.2
  (`11.2.1.2+cuda13.3`), CUDA 13.4.1, nvcc 13.4.59, clang 18.1.3, Ninja 1.11.1; run with
  `--gpus all --ipc=host --network host`, CUDA forward compatibility enabled.
- DALI: staged from `nvcr.io/nvidia/tritonserver:26.08-py3` arm64 (digest
  `sha256:9185ba5b33d2c85c9204b208957b4bbfc6b2b89066efc9192e0f60c2ab58cec0`) with
  `./scripts/fetch_dali.sh` into `/home/oli/dependencies/dali`, mounted at `/opt/dali`.
- Build: Clang 18.1.3, `-DWERROR=ON`, `-DCMAKE_CUDA_ARCHITECTURES=87`,
  `-DTENSORRT_ROOTDIR=/opt/trt-prefix` (`include` -> `/usr/include/aarch64-linux-gnu`, `lib` ->
  `/usr/lib/aarch64-linux-gnu`), `-DFETCHCONTENT_SOURCE_DIR_GTEST=/workspace/third_party/googletest`,
  `-DCMAKE_C_FLAGS="-isystem /usr/local/cuda/include"`,
  `-DCMAKE_CXX_FLAGS="-isystem /usr/local/cuda/include"`,
  `-DCMAKE_CUDA_FLAGS="-I/usr/local/cuda/include/cccl"`.
- Models: `rfdetr-nano.onnx` (detection, 384×384, pinned rfdetr 1.14.1 export) and
  `rfdetr-seg-nano.onnx` (segmentation, 432×432, same exporter).

## Builds — PASS

- [x] CUDA pipeline `-DUSE_TENSORRT=ON -DUSE_GPU_PIPELINE=ON` built `inference_app`, `unit_tests`
      and `integration_tests` (`-DWERROR=ON`).
- [x] DALI pipeline `-DUSE_TENSORRT=ON -DUSE_GPU_PIPELINE=ON -DUSE_DALI=ON -DDALI_ROOT=/opt/dali`
      built the same targets (`-DWERROR=ON`).
- [x] `inference_app --help` reports TensorRT after the feature-definition fix.
- [x] TensorRT engine builds on the Orin: detection nano (`384×384`, 3 outputs) and segmentation
      nano (`432×432`, 4 outputs) serialized and reloaded successfully.

## Unit tests

- [x] CUDA build GPU tests: `GpuContextTest` 4/4, `GpuSegPostprocessParity` 6/6,
      `GpuParityCudaPreprocess` 9/9, `GpuParityRegression` 2/2 — **PASS**.
      - Frame preprocess max |Δ|: `1.07e-6` small, `1.07e-6` wide, `8.34e-7` tall
        (≤ `1e-5` gate).
      - Encoded nvJPEG max |Δ|: `0.0485` small, `0.0341` wide, `0.0313` tall (≤ `1e-1` gate).
      - PNG fallback max |Δ|: `1.07e-6`, `1.07e-6`, `8.34e-7` (≤ `1e-5`).
      - Greyscale JPEG max |Δ|: `0.0162`; CMYK JPEG takes stb fallback.
    - CLI tests: 10/10 `CliOptionsBasics` pass after the fix.
    - Overall CUDA `unit_tests`: **143/144 PASS**.
- [x] DALI build (with `DALI_DISABLE_NVML=1`): `GpuParityPreprocess` 3/3 pass —
      resize max |Δ| `0.00875` (≤ `2e-2`), encoded max |Δ| `0.0497` / `0.0400` / `0.0358`
      (≤ `1e-1`), no-letterbox pass.
    - Overall DALI `unit_tests`: **137/138 PASS**.
- [ ] `GpuParityCpuDeterminism.FixturesReproduceBitIdentically` — **FAIL on aarch64** (both
      builds): CPU preprocessing differs from the x86-generated stored fixtures by 1 ULP
      (e.g. `-0.0702274` vs `-0.0702273`), consistent with ARM FMA contraction vs x86; CPU
      preprocessing is reproducible within the process. Unrelated to CUDA/TensorRT/DALI.
- [ ] Full DALI unit run without `DALI_DISABLE_NVML=1` — encoded-path tests fail with
      `nvml error (6): A nvml query to find an object was unsuccessful`; the env var avoids the
      unsupported NVML query. `nvtiff` decoder creation logs a non-fatal error and nvimgcodec
      falls back successfully.

## Four-combination real-model parity

All comparisons use the checked-in tolerances: score ≤ `0.06`, box centre ≤ 1 % of the longer image
side (`7.68 px` for `dog.jpg`), mask IoU ≥ `0.95`.

- [x] CUDA build `GpuParityIntegration.FourCombinationsAgree` — **PASS**:
      - CPU postprocess vs CUDA postprocess: max |score Δ| = `0`, max centre Δ = `3.05e-5 px`,
        min mask IoU = `1`.
      - CUDA preprocess vs CPU: max |score Δ| = `0.0121`, max centre Δ = `0.4515 px`,
        min mask IoU = `0.9949`.
      - CUDA preprocess + CUDA postprocess vs CUDA preprocess + CPU postprocess: score Δ = `0`,
        centre Δ = `6.10e-5 px`, IoU = `1`.
- [x] CUDA build `GpuParityIntegration.PngFallbackMatchesCpu` — **PASS** (score Δ `0`, centre Δ
      `0 px`, IoU `1`).
- [x] DALI build `GpuParityIntegration.FourCombinationsAgree` (with `DALI_DISABLE_NVML=1`) —
      **PASS** after set-based detection matching:
      - DALI preprocess vs CPU: max |score Δ| = `0.0199`, max centre Δ = `0.2944 px`,
        min mask IoU = `0.9932`.
      - DALI preprocess + CUDA postprocess vs DALI preprocess + CPU postprocess: score Δ = `0`,
        centre Δ = `3.05e-5 px`, IoU = `1`.
- [x] Real-model CLI runs on both builds on `data/dog.jpg`:
      - Detection nano 384: CPU/CPU and `--gpu-preprocess` both found 3 detections; max score
        difference `0.0071`, max centre difference ≈ `0.64 px`.
      - Segmentation nano 432: all four combinations found 4 instances; CPU/CUDA-postprocess output
        identical; CUDA and DALI preprocess within the same score/centre/IoU bounds above.

## Long-run and memory checks

- [x] Non-sanitized 1000-frame 432×432 segmentation video through CUDA preprocess + CUDA
      postprocess completed (`Processed 1000 frames`, 2m07s).
- [x] Non-sanitized 1000-frame video through DALI preprocess + CUDA postprocess completed
      (`Processed 1000 frames`, 1m20s).
- [x] `compute-sanitizer --tool memcheck` on a 10-frame 432×432 video through the CUDA full
      pipeline completed with `ERROR SUMMARY: 0 errors` (1m37s).
- [x] 1000-frame `compute-sanitizer --tool memcheck` through the CUDA full pipeline — **PASS**:
      `ERROR SUMMARY: 0 errors`, `Processed 1000 frames`, 2026-12-26 22:23:17–23:31:48 UTC
      (1h08m31s); output `/results/jetson-long-cuda-sanitized.mp4` (2.1 MB).
- [ ] 1000-frame `compute-sanitizer --tool memcheck` through the DALI + CUDA pipeline (with
      `DALI_DISABLE_NVML=1`) — **FAIL against the no-findings gate**: `Processed 1000 frames`,
      `ERROR SUMMARY: 4 errors`, 2026-12-26 23:31:48–2026-12-27 00:38:22 UTC (1h06m34s). All four
      are identical `CUDA_ERROR_OUT_OF_MEMORY` errors on `cuMemAddressReserve` raised from
      `dali::mm::cuda_vm_resource::va_allocate` via `dali::imgcodec::static_dali_device_malloc` /
      `nvjpeg2kDecodeStateCreate` during DALI pipeline/decoder initialization; zero kernel
      memory-access or leak findings. Output `/results/jetson-long-dali-sanitized.mp4` (2.0 MB).

## Findings fixed

- `rfdetr_cli` was compiled without backend/GPU feature definitions after the layout split, so the
  CLI rejected `--gpu-preprocess` / `--gpu-postprocess` and backend-specific tests were compiled out.
  Fixed by an internal `rfdetr_features` interface target linked by the library and CLI.
- `tests/unit/test_gpu_parity.cpp` relied on the old public header transitively including
  `gpu/dali_preprocessor.hpp`; added the direct include.
- `GpuParityIntegration` compared detections by output index; DALI reordered near-tied dog/bicycle
  scores. It now matches by class id and nearest centre, per the set-comparison gate rule.

## Dockerfile note

The project `dockerfile.trt` still has two x86-only assumptions that this manual container run had to
work around (not changed here): the TensorRT shim symlinks `/usr/include/x86_64-linux-gnu` and
`/usr/lib/x86_64-linux-gnu`, and `-DCMAKE_CXX_FLAGS=-I/usr/local/cuda/include` is treated as a
user header by clang-18, failing `-Werror` on CUDA 13.4's `-Wnested-anon-types` (use `-isystem`).
CUB also lives at `/usr/local/cuda/include/cccl` in this arm64 image.
