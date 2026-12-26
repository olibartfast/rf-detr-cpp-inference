#!/usr/bin/env bash
# Build a TensorRT engine from an ONNX export, inside the pinned NGC container.
#
# Usage: scripts/export_trt.sh <model.onnx> [output.engine]
# (or set MODEL_ONNX and run without arguments)
#
# TENSORRT_IMAGE defaults to nvcr.io/nvidia/tensorrt:${NGC_CONTAINER_TAG}-py3,
# derived from versions.env. Setting it in the environment still wins.
#
# TensorRT 11 has no --fp16: the engine takes the ONNX model's own precision, so mount
# an FP16-converted model for an FP16 engine (docs/export.md, "TensorRT 11 and FP16").
set -euo pipefail

# shellcheck source=scripts/versions.sh
source "$(dirname "${BASH_SOURCE[0]}")/versions.sh"

model="${1:-${MODEL_ONNX:-}}"
if [[ -z "${model}" ]]; then
    echo "usage: $0 <model.onnx> [output.engine]" >&2
    exit 2
fi
if [[ ! -f "${model}" ]]; then
    echo "error: model file not found: ${model}" >&2
    exit 2
fi

engine="${2:-$(basename "${model%.onnx}.engine")}"
model_dir="$(cd "$(dirname "${model}")" && pwd)"
model_name="$(basename "${model}")"
mkdir -p exports

docker run --rm -it --gpus=all \
    -v "$(pwd)/exports:/exports" \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "${model_dir}/${model_name}:/workspace/${model_name}:ro" \
    -w /workspace \
    "${TENSORRT_IMAGE}" \
    /bin/bash -cx "trtexec --onnx=/workspace/${model_name} \
                            --saveEngine=/exports/${engine} \
                            --memPoolSize=workspace:4096 \
                            --useCudaGraph \
                            --useSpinWait \
                            --warmUp=500 \
                            --avgRuns=1000 \
                            --duration=10"
