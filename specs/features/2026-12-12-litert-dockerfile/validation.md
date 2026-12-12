# Validation — LiteRT Dockerfile

Every check is a command and its result. Anything not run is reported as `UNRUN` with the reason.

Environment: Docker 29.4.3 on Linux x86-64; no GPU. `rfdetr[litert] 1.13.1`, `litert-torch 0.10.0`,
`ai-edge-litert 2.3.0`, Python 3.11.15, CPU torch 2.14.1.

## Automated — no GPU

- [x] `./scripts/check_version_sync.sh` — `DOCKER_BASE_IMAGE` agrees in all four Dockerfiles.
- [x] `./scripts/check_dockerfile_parity.sh` — 5 shared blocks agree across all 4 files.
- [x] `docker build -f dockerfile.litert -t rfdetr-litert-ffmpeg .` — succeeded; image 460 MB.
- [x] `docker build -f dockerfile.litert -t rfdetr-litert-opencv --build-arg MEDIA_BACKEND=opencv .`
      — succeeded; image 1.22 GB.
- [x] Both images run `inference_app --help` and report the LiteRT CPU backend.
- [x] `ldd /usr/local/bin/inference_app` in both images resolves
      `libLiteRt.so => /usr/local/lib/libLiteRt.so`; the OpenCV image also resolves its
      `libopencv_*.so.406` dependencies.
- [x] clang-format 18.1.8 and cppcheck over `src/` — clean. clang-tidy 18.1.8: clean.

## Real-model run

- [x] `deploy/export_litert.py --model_type nano` under `rfdetr[litert] 1.13.1` produced
      `rfdetr-nano.tflite` (105 MB, fixed NCHW float32, auto-detected 384x384).
- [x] `docker run … rfdetr-litert-ffmpeg /exports/rfdetr-nano.tflite /data/dog.jpg …` reports
      3 detections and writes the annotated image.
- [x] ONNX Runtime comparison on the same weights: **identical** boxes and scores.
      `max |Δscore| = 0`, `max |Δbox| = 0 px`.

| Detection | LiteRT FFmpeg image | ONNX Runtime |
|---|---|---|
| bicycle | 0.950795, `[127.272, 126.449, 567.319, 420.594]` | same |
| dog | 0.940137, `[131.379, 222.512, 311.584, 541.425]` | same |
| car | 0.854236, `[468.141, 73.3005, 692.542, 170.28]` | same |

- [x] The OpenCV image reports the same 3 detections. Its media backend decodes/resizes
      differently, so the numbers differ slightly: `max |Δscore| = 2.4e-3`,
      `max |Δbox| = 1.44 px` against the FFmpeg image. Same class set and count.

## Notes

- The OpenCV build prints a pre-existing `unused variable 'kChannels'` warning from
  `src/video_writer.cpp` (OpenCV media path). It is not introduced by this image and the Docker
  build does not use `-DWERROR`.
- The runtime logs "GPU accelerator could not be loaded" at model load; the image is CPU-only by
  design and registers the CPU/XNNPACK accelerator.

## Not run

- [ ] GPU/NPU LiteRT and quantized input — out of scope for this image and unsupported by the
      backend.
- [ ] TensorRT/ExecuTorch images — not rebuilt: only their header comments changed, no layer or
      build behavior.

## Definition of done

- [x] `CHANGELOG.md` `[Unreleased]` has the `Added` entry.
- [x] `docs/docker.md` build commands match the actual `docker build` invocations.
- [x] Branch merged to `develop` and deleted; folded into v0.7.2.
