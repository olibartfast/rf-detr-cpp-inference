# Plan — LiteRT Dockerfile

No GPU required. The image builds and the real-model run are the verification.

## 1. Specification

1. Write `requirements.md`, this `plan.md` and `validation.md`.

## 2. Image

2. `dockerfile.litert` — two stages on `DOCKER_BASE_IMAGE`:
   - builder: shared toolchain and media-dev blocks, `COPY . .`, install `python3`/`python3-venv`,
     `./scripts/fetch_litert.sh /opt/litert`, configure with `USE_LITERT=ON`, build, stage
     `/opt/litert/lib/libLiteRt.so*`.
   - runtime: shared runtime-media block, copy the library to `/usr/local/lib`, shared runtime tail.
3. `scripts/check_dockerfile_parity.sh` — add the file to the checked set and report the dynamic
   count.
4. `scripts/check_version_sync.sh` — add `dockerfile.litert` to the `DOCKER_BASE_IMAGE` check.

## 3. Documentation

5. `docs/docker.md` — four files, the two LiteRT rows, build/run commands, network requirements,
   slim multi-stage note.
6. `docs/building.md` — Docker alternative in the LiteRT section.
7. `README.md`, `AGENTS.md`, `specs/tech-stack.md` — remove the "no LiteRT Dockerfile" statements
   and describe the fourth image.
8. `specs/roadmap.md` — unreleased status bullet; `CHANGELOG.md` — `Added` entry.

## 4. Verification

9. `./scripts/check_version_sync.sh` and `./scripts/check_dockerfile_parity.sh`.
10. Build `dockerfile.litert` twice: `MEDIA_BACKEND=ffmpeg` and `opencv`.
11. Run `inference_app --help` in both images; inspect `ldd` for `libLiteRt.so`.
12. Export a real RF-DETR `.tflite` with `rfdetr[litert] 1.13.1` and run it in both images on
    `data/dog.jpg`; compare detections with the ONNX export of the same weights.
13. Record exact outcomes in `validation.md`; report anything not run as `UNRUN`.
