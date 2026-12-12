# LiteRT Dockerfile

## Scope

Close the only gap in the backend × media Docker matrix: add a CPU LiteRT image. The
[LiteRT phase](../2026-11-06-litert-backend/requirements.md) explicitly put "a new Docker image"
out of scope; this change implements it on request. It adds no backend behavior.

| In | Paths |
|---|---|
| LiteRT backend image | `dockerfile.litert` |
| Shared-block and base-image guards | `scripts/check_dockerfile_parity.sh`, `scripts/check_version_sync.sh` |
| Docker documentation | `docs/docker.md`, `docs/building.md`, `README.md` |
| Constitution and status | `AGENTS.md`, `specs/tech-stack.md`, `specs/roadmap.md` |
| Release note | `CHANGELOG.md` |

**Out:** GPU/NPU LiteRT delegates, quantized I/O, batch > 1, changes under `src/`, any new pin, and
a Docker build job in CI (the image gate stays manual, as for the other backends).

## Decisions

| Decision | Reason |
|---|---|
| Stage the SDK inside the builder with `scripts/fetch_litert.sh` | The script already downloads the pinned official headers and the matching wheel's `libLiteRt.so`; a Dockerfile cannot read `versions.env`, and reusing the script avoids restating `LITERT_VERSION`. |
| Same two-stage Ubuntu 24.04 shape and shared blocks as the CPU images | Keeps the media-backend matrix uniform and lets `check_dockerfile_parity.sh` guard the fourth file without special cases. |
| `python3` + `python3-venv` in the builder only | The fetch script creates a venv to read the wheel; inference is native and the runtime stage needs no Python. |
| Copy `libLiteRt.so*` to `/usr/local/lib` and `ldconfig` | The binary carries a RUNPATH to the build-time prefix (`/opt/litert/lib`), which does not exist in the runtime stage. The loader then resolves the library from the cache. |
| No `ARG LITERT_VERSION` | Unlike the ExecuTorch tag, the pin is read by the fetch script from `versions.env`; only `DOCKER_BASE_IMAGE` is restated and needs the sync guard. |
| No CI Docker job | Building images is minutes-long and network-heavy; `lint.yml` keeps the parity and version guards, and the image build remains the mandatory local pre-commit gate. |

## Context

- `scripts/fetch_litert.sh <prefix>` stages `include/litert/...` and `lib/libLiteRt.so`; it needs
  `python3 -m venv`, network access to PyPI and the LiteRT GitHub release, and `ca-certificates`.
- `cmake/deps/packages/LiteRT.cmake` resolves `LITERT_ROOTDIR` with header guard
  `include/litert/c/litert_compiled_model.h` and library `lib/libLiteRt.so`.
- The configure line mirrors the host build: `-DUSE_ONNX_RUNTIME=OFF -DUSE_LITERT=ON
  -DLITERT_ROOTDIR=/opt/litert`, plus `-DUSE_OPENCV` selected by `MEDIA_BACKEND`.
- The CPU images' runtime media packages are Ubuntu 24.04 names; the shared block already pins
  them, so the LiteRT runtime stage inherits the same constraint.
