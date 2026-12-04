# Validation — RF-DETR 1.13.0 alignment

Every tolerance is a number. Anything not run is reported as `UNRUN` with the reason, never implied
to pass.

## Automated — no GPU

- [x] `./scripts/check_version_sync.sh` — all pins agree with `versions.env` (1.13.0, ExecuTorch
      v1.5.1).
- [x] Default configure and build with `-DWERROR=ON`. **Caveat:** `github.com/microsoft/onnxruntime`
      has returned 404 since 2026-11-17, so the automatic download cannot work. The build used
      `-DONNXRUNTIME_ROOTDIR` against an existing 1.28.0 prefix. This is a pre-existing breakage of
      the download path, not a result of this change.
- [x] `ctest --test-dir build --output-on-failure` — 11/11 (UnitTests + IntegrationTests).
- [x] OpenCV media backend (`-DUSE_OPENCV=ON`) builds and all 6 EXIF tests pass, including the
      tagged-JPEG round trip.
- [x] `find src tests -name '*.cpp' -o -name '*.hpp' | xargs clang-format-18 --dry-run --Werror`
      (clang-format 18.1.8).
- [x] `find src -name '*.cpp' ! -name 'tensorrt_backend.cpp' | xargs clang-tidy-18 -p build`
      (clang-tidy 18.1.8) — clean.
- [x] `cppcheck --enable=all --check-level=exhaustive --std=c++20 --suppress=missingIncludeSystem
      --suppress=unmatchedSuppression --suppress=unusedFunction --error-exitcode=1 -I src src/`
      (2.19.0) — clean.
- [x] ASan+UBSan: `cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DSANITIZERS=ON`, build, EXIF
      tests run clean.
- [ ] CUDA-preprocess and CUDA-postprocess compile — `UNRUN` locally: no `nvcc`/CUDA toolkit. The
      TensorRT-only and DALI library targets were compiled under `-DWERROR=ON`; `gpu-compile.yml`
      covers the CUDA entries.

## Contract equivalence (1.12.0 vs 1.13.0)

Same cached weights, same export scripts, same shape, outputs compared with ONNX Runtime on an
identical input tensor.

| Export | Input | Outputs | max &vert;&Delta;&vert; |
|---|---|---|---|
| Detection Nano, 384x384 | `input [1,3,384,384]` | `dets [1,300,4]`, `labels [1,300,91]` | 0 for both |
| Segmentation Medium, 432x432 | `input [1,3,432,432]` | `dets [1,200,4]`, `labels [1,200,91]`, `masks [1,200,108,108]` | 0 for all three |
| Keypoint Preview, 576x576 | `input [1,3,576,576]` | `dets [1,100,4]`, `labels [1,100,2]`, `keypoints [1,100,34,8]` | 0 for all three |

Opset stays 17; names, order, shapes and dtypes are unchanged. `inference_app` (ONNX Runtime)
loaded all three 1.13.0 exports; the segmentation model found the same 4 instances as the 1.12.0
export.

Shape rule worth recording: `rfdetr` requires both export dimensions divisible by
`patch_size × num_windows`. Detection Nano is `16 × 2 = 32`, so 432 is rejected; segmentation
Medium is `12 × 2 = 24`, so 432 is valid. This rule predates 1.13.0. `deploy/export_segmentation.py`
and `deploy/export_executorch.py` still default `--input_size 640`, which is not divisible by 24 for
any segmentation model; pass the native size (432 for Medium) explicitly. Recorded, not changed in
this alignment.

### Default path unchanged

`inference_app` on `data/dog.jpg` with the 1.13.0 segmentation export prints the same four
detections as the v0.7.1 gate did with the 1.12.0 export of the same weights: bicycle 0.946496,
dog 0.86607, car 0.805829, motorbike 0.571806, with the same boxes. An untagged image takes the
no-op orientation path, so the EXIF change does not move the default path.

## EXIF orientation — CPU

- [x] Parser: orientations 1-8 for JPEG APP1 and PNG `eXIf`, both TIFF byte orders.
      `ExifOrientationParse.*`.
- [x] Transposes 2-8: dimensions and corner pixels for a 3x2 source. `ExifOrientationApply.*`.
- [x] Invalid (0, 9, -1), missing, truncated and non-image inputs return 1.
- [x] End-to-end stb decode: a JPEG written by `save_image` with an APP1 orientation-6 segment loads
      with swapped dimensions and the exact pixels of the pre-rotated image.
- [x] Bit-identical detections on the real model: `tagged6.png` (eXIf orientation 6) and
      `rotated_cw.png` (the same pixels pre-rotated) both produce bicycle 0.848637 and dog 0.744621
      with identical boxes.
- [x] OpenCV build: the same tagged JPEG test passes, confirming the tag is not applied twice.

## Automated — with a device

Environment: NVIDIA RTX A4000 (compute 8.6, 16 GiB), driver 580.196.07, TensorRT 11.2.1.2,
CUDA 13.4 (nvcc 13.4.59), DALI 2.2.0 from `nvidia-dali-cuda130` staged with
`DALI_SOURCE=pip ./scripts/fetch_dali.sh`, inside `nvcr.io/nvidia/tensorrt:26.08-py3`; 8 vCPU,
45 GiB RAM. The box ran the tarball of this branch, not a git checkout, so `environment.txt` reports
no commit hash.

`./scripts/gate_in_container.sh` reported **18 passed, 0 failed, 4 UNRUN**:

- [x] Full pipeline builds: CUDA pre + post, DALI pre + CUDA post (`-DWERROR=ON`).
- [x] Independent halves: `USE_CUDA_PREPROCESS`, `USE_DALI`, `USE_CUDA_POSTPROCESS` alone.
- [x] Configure guards: each GPU option with ONNX Runtime, and both preprocessors together.
- [x] Four combinations CPU/CPU, GPU-pre/CPU-post, CPU-pre/GPU-post, GPU/GPU (smoke).
- [x] `integration_test_gpu_parity` on both `build-gpu` and `build-gpu-dali`.
- [x] `compute-sanitizer --tool memcheck` on the 1000-frame video, CUDA pipeline: **0 errors**,
      `Processed 1000 frames`, no IMEX diagnostic in this run. The DALI pipeline is unchanged and
      the box did not repeat the 1000-frame run on `build-gpu-dali`; its four-combination parity and
      unit tests ran.
- [x] GPU unit tests ran rather than skipped on the device box.

Benchmarks (`benchmarks.txt`, 432x432 segmentation):

| Benchmark | Time | Throughput |
|-----------|------|------------|
| `BM_CudaPreprocessFrame/432` | 199 µs | 5049 /s |
| `BM_CpuPreprocess/432` | 2.92 ms | 342 /s |
| `BM_CudaPreprocessEncoded/432` | 1.88 ms | 534 /s |
| `BM_CpuPreprocessEncoded/432` | 15.38 ms | 66 /s |
| `BM_GpuSegPostprocess` | 197 ms | 5.07 /s |
| `BM_CpuSegPostprocess` | 1485 ms | 0.67 /s |

CUDA frame preprocessing is 14.7x the CPU path on this host, decoded JPEG 8.2x, and GPU
segmentation postprocessing 7.5x.

### EXIF on the GPU builds

The still is `data/dog.jpg` at 768x576: `tagged6.png` carries an eXIf orientation 6, `rotated_cw.png`
is the same pixels already rotated 90° clockwise with no tag. Each build ran both files through the
CPU and `--gpu-preprocess` paths.

| Comparison | Result |
|---|---|
| tagged vs pre-rotated, CPU, `build-gpu` | **identical** (2 detections, every digit) |
| tagged vs pre-rotated, GPU-pre, `build-gpu` | **identical** |
| tagged vs pre-rotated, CPU, `build-gpu-dali` | **identical** |
| tagged vs pre-rotated, GPU-pre, `build-gpu-dali` | **identical** |
| GPU-pre vs CPU, CUDA, worst case | score Δ 0.0254, box Δ 3.09 px |
| GPU-pre vs CPU, DALI, worst case | score Δ 0.0217, box Δ 4.08 px |

The GPU-pre vs CPU differences are the documented preprocessing-kernel gap, not an orientation
artifact: the enforced GPU-preprocess bound is `{0.06, 1% of the longest side (7.68 px), 0.95}`,
and both rows sit inside it. Identical tagged/rotated results on the GPU-pre path prove the tag is
applied: a tag-ignoring run would decode the stored landscape pixels and report four landscape
detections instead of two portrait ones.

- [ ] Default ONNX Runtime build + CTest on the box — `UNRUN`, skipped (`SKIP_DEFAULT_PATH=1`)
      because the ONNX Runtime download host is gone; the same build and 11/11 CTest pass locally.
- [ ] Per-stage four-combination benchmark with a real engine — `UNRUN` by design; the gate's
      benchmark covers preprocess and postprocess only.
- [ ] Device-less `SKIPPED` behaviour — `UNRUN` on a device box by construction; covered by the
      no-device GPU test runs in CI/local builds.

## ExecuTorch

- [x] Build the v1.5.1 install prefix from source with `EXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON`,
      XNNPACK and the module/tensor/data-loader extensions; configure and build
      `-DUSE_EXECUTORCH=ON -DEXECUTORCH_DELEGATE=xnnpack -DWERROR=ON`.
- [x] `deploy/export_executorch.py` with `executorch==1.5.1` and `torch==2.14.1` produces a `.pte`
      for detection Nano at 384. `inference_app` loads it and matches the ONNX export of the same
      weights: same 3 detections, boxes equal to every printed digit, scores differing by at most
      1e-6 (`dog` 0.940137 vs 0.940138).
- [x] `dockerfile.executorch` (`MEDIA_BACKEND=ffmpeg`) builds with the new `ARG` default, and the
      resulting image runs the 1.13.0 `.pte` with the same 3 detections as the host build.
- [x] `dockerfile.executorch` (`MEDIA_BACKEND=opencv`) builds with the new `ARG` default.
- [ ] If any step cannot run on the available machine, record `UNRUN` with the exact failure.

## Manual

- [ ] A phone JPEG with an orientation tag renders upright in `--display` and boxes land on the
      object. The headless box cannot show a screen; the coordinate half is proven by the identical
      tagged/rotated detections above, which are in upright pixel coordinates.
- [x] `docs/export.md` reads correctly for 1.13.0: pins, ExecuTorch 1.5.1 coupling, EXIF behaviour,
      out-of-scope list.
- [x] `README.md` version tables match `versions.env`; no other prose states a literal pin.

## Definition of done

- [x] `CHANGELOG.md` `[Unreleased]` has the alignment and EXIF bullets.
- [x] Roadmap Deferred entries that the gate clears are ticked; the status baseline is current.
- [x] `specs/tech-stack.md` matches the files that own each pin (no literal changed).
- [ ] Branch merged to `develop` and deleted.
