# Plan — RF-DETR 1.13.0 alignment

Numbered subtasks are independent within a group; groups are ordered so the tree builds at every
step. GPU = needs the rented NVIDIA box.

## Group 1 — Pins and documentation (no GPU)

1. `versions.env`: `RFDETR_VERSION=1.13.0`; `EXECUTORCH_VERSION=v1.5.1`. Update the comment above
   the ExecuTorch pin so it names the exporter/runtime coupling.
2. `deploy/requirements.txt`: `rfdetr[onnx]==1.13.0`.
3. `dockerfile.executorch:33`: `ARG EXECUTORCH_VERSION=v1.5.1` (the restated default).
4. `README.md`: `Versions at a Glance` rows — ExecuTorch `v1.5.1`, `rfdetr[...] ==1.13.0` in all
   four rows, and the `[executorch]` note now says it resolves 1.5.x and matches the pinned runtime.
5. `docs/export.md`: add 1.12.1 and 1.13.0 bullets to "Upstream export changes"; replace the
   "exporter and runtime are different versions" note with the 1.5.1 alignment; record EXIF-upright
   decoding under "Preprocessing parity"; state TTA and `backend="tensorrt"` are out of scope.
6. `docs/building.md`: no literal pin is stated (it names `EXECUTORCH_VERSION`); confirm and leave.
7. `scripts/check_version_sync.sh`: run, fix every drift it reports.
8. `CHANGELOG.md`: one `Changed` bullet for the RF-DETR 1.13.0 alignment and one `Fixed` bullet for
   EXIF-upright decoding, under `[Unreleased]`.

## Group 2 — EXIF parser and transpose (no GPU)

9. `src/exif_orientation.hpp` (new): `int read_exif_orientation(std::span<const std::uint8_t>)`
   and `void apply_orientation(media::Image &, int)`. Declare them in `rfdetr::media`.
10. `src/exif_orientation.cpp` (new): JPEG SOI/segment walk → APP1 `Exif\0\0` → TIFF header
    (both endians) → IFD0 → tag `0x0112`; PNG signature/chunk walk → `eXIf` (before or after
    IDAT). Values outside 1–8 and malformed blocks return 1. Transpose table for 2–8 operating on
    the interleaved BGR buffer.
11. `src/media.cpp`: in the non-OpenCV branch, read the file once, `stbi_load_from_memory`, apply
    `read_exif_orientation` + `apply_orientation`, then the existing BGR swap. The OpenCV branch is
    unchanged.
12. `CMakeLists.txt:263` (`RFDETR_SOURCES`): add `"${SOURCE_DIR}/exif_orientation.cpp"`.
13. `tests/unit/test_exif_orientation.cpp` (new): parser cases for orientations 1–8, both TIFF
    endians, a JPEG with no APP1, a truncated APP1, a PNG `eXIf` before and after IDAT; transpose
    cases that assert dimensions and corner pixels for all eight values.
14. `CMakeLists.txt:457` (`UNIT_TEST_SOURCES`): add the test source. Add
    `EXIF_FIXTURE_DIR="${TEST_DIR}/data/exif"` to the `unit_tests` definitions at `:477`.
15. `tests/data/exif/` (new): `generate_exif_fixtures.py` and two small produced JPEGs —
    `upright.jpg` (orientation 1) and `rotated.jpg` (orientation 6). Commit the generator so the
    fixtures are reproducible; the test asserts `load_image` returns swapped dimensions for
    `rotated.jpg`.

## Group 3 — GPU encoded-path fallback (no GPU to write, GPU to run)

16. `src/rfdetr_inference.cpp` (`run_gpu_image`, CUDA branch, ~:720): parse orientation from
    `encoded_bytes_`; when ≠ 1, skip `jpeg_decoder_->probe()` so the existing host fallback decodes
    and uploads the upright image.
17. `src/rfdetr_inference.cpp` (DALI branch, ~:748): factor the lazy `preprocess_frame_*.dali`
    construction out of `run_gpu_frame` into a helper; when orientation ≠ 1, run the loaded,
    upright `Image` through the frame pipeline instead of `process_encoded`.
18. `tests/unit/test_gpu_parity.cpp`: add an encoded-path case using the new tagged fixture,
    asserting the CUDA/DALI preprocess output matches the CPU `preprocess_bgr_image` result with the
    documented tolerance. Skip without a device, as the file already does.

## Group 4 — Python export re-validation (no GPU)

19. Fresh venv: `pip install "rfdetr[onnx]==1.13.0"`; confirm no `transformers` is required to
    instantiate and export the official weights.
20. `deploy/export_detection.py`, `deploy/export_segmentation.py`, `deploy/export_keypoint.py` at
    432 and 576: confirm output names/order/shapes against the 1.12.0 exports; run the ONNX models
    through `inference_app`.
21. `deploy/export_executorch.py` with a local ExecuTorch v1.5.1 prefix: re-export the `.pte`, then
    run `inference_app` built with `-DUSE_EXECUTORCH=ON` and compare against the ONNX backend.
22. `deploy/export_litert.py`: confirm the checkpoint-adapter hooks still bind (the `_litert`
    exporter is unchanged); export one detection and one pose `.tflite` if the SDK prefix is
    available, else record UNRUN.

## Group 5 — GPU gate (GPU)

23. Rent a hyperstack box, install driver 580, run `./scripts/gate_in_container.sh` inside
    `nvcr.io/nvidia/tensorrt:26.08-py3` against this branch.
24. Run the four combinations with the tagged fixture through CPU, CUDA and DALI preprocessors;
    record preprocessed-tensor `max |Δ|` (CUDA ≤ 1e-5, DALI ≤ 2e-2) and detection parity
    (score ≤ 1e-3, centre ≤ 1 px, IoU ≥ 0.999 for same-input paths).
25. `compute-sanitizer --tool memcheck` on the 1000-frame video, both preprocessors; record the
    IMEX fabric diagnostic separately from memory findings.
26. Benchmarks, four stages, still image and video; record the numbers including flat ones.
27. Default ONNX Runtime path: bit-identical results before/after the EXIF change on untagged
    images. Unit tests on a no-device GPU build report SKIPPED, not FAILED.
28. Delete the instance when done; record the exact hardware and versions in `validation.md`.

## Group 6 — Close

29. Tick the roadmap Deferred entries the gate clears, update the status baseline.
30. Merge to `develop`; do not cut a release without a separate decision.
