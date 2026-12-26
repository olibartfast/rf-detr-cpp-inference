#!/usr/bin/env bash
# run_gate.sh — unattended driver for the gpu-verify checklist on a rented GPU box.
#
# Runs every part of the gpu-verify checklist (AGENTS.md) that is executable today,
# records the parts that are not, arms a deadline watchdog so a hang cannot bill
# forever, and stops the instance when it is done.
#
#   ./scripts/run_gate.sh                                   # defaults below
#   MODEL=~/rfdetr.onnx VIDEO=~/long.mp4 ./scripts/run_gate.sh
#   DEADLINE_HOURS=1 CUDA_ARCH=89 SKIP_DEFAULT_PATH=1 ./scripts/run_gate.sh
#
# Run it under tmux so a dropped SSH session does not kill it — a rented box
# keeps billing whether or not your laptop is open:
#   tmux new -s gate './scripts/run_gate.sh; bash'
#
# Pull results to your own machine at any time (run this locally, not here):
#   rsync -av <instance>:~/gate-results/ ./gate-results/
#
# What it cannot do: the parity tolerances in the checklist (preprocessed tensor
# 2e-2, scores 1e-3, box centres 1 px, mask IoU 0.999) are exercised by
# integration_test_gpu_parity.cpp (the four pre/post combinations), which this
# script runs in step 2/3. The default-path bit-identical check still has no
# baseline artefact, so it is reported UNRUN. Per the checklist: an unrun check is
# reported as unrun, never implied to have passed.
#
# Deliberately NOT `set -e`: a failing check is data, not a reason to abandon the
# remaining checks. Failures are recorded and the script continues.
set -uo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Dependency pins, for the provenance record in environment.txt. Same loader the
# staging scripts use, so what the gate reports is what fetch_dali.sh would pull.
# shellcheck source=scripts/versions.sh
source "$(dirname "${BASH_SOURCE[0]}")/versions.sh"

DALI_ROOT="${DALI_ROOT:-$HOME/dependencies/dali}"
RESULTS="${RESULTS:-$HOME/gate-results}"
LOG="${RESULTS}/gate.log"
SUMMARY="${RESULTS}/gate.summary"

# L4/L40S/RTX-Ada are 89, A4000/A10G/A10/A5000 are 86, A100 is 80, T4 is 75,
# RTX PRO 6000 Blackwell is 120. Unset, it is read from the first GPU's compute
# capability, falling back to 89 when nvidia-smi cannot answer.
if [[ -z "${CUDA_ARCH:-}" ]]; then
    CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
    [[ "$CUDA_ARCH" =~ ^[0-9]+$ ]] || CUDA_ARCH=89
fi

# Hard stop regardless of whether the gate finished. Re-armed on every run.
DEADLINE_HOURS="${DEADLINE_HOURS:-6}"
SELF_STOP="${SELF_STOP:-1}"
# 0 disables the deadline watchdog entirely. The watchdog exists to stop a
# metered instance; on a local machine its fallback (`sudo shutdown -h`) would
# halt your own box, so set this to 0 when running the gate at home.
WATCHDOG="${WATCHDOG:-1}"

# 1 skips step 1's independent-halves builds and configure guards. None of them
# depends on the card — gpu-compile.yml builds the halves on every PR — so when
# the point of a run is another GPU (a Colab runtime has 2 vCPUs), they are three
# builds of paid time that cannot differ from the last box. Reported UNRUN.
SKIP_BUILD_MATRIX="${SKIP_BUILD_MATRIX:-0}"

# Extra -D flags appended to every TensorRT configure. A box that already has
# TensorRT (rather than letting cmake/deps download the pinned tarball) needs
# -DTENSORRT_ROOTDIR=<prefix>, which is read as a CMake variable, not an env var.
read -r -a EXTRA_CMAKE <<< "${EXTRA_CMAKE_ARGS:-}"
# TENSORRT_ROOTDIR in the environment (setup_colab.sh sets it) becomes the CMake
# variable too, so a prefix fetched ahead of time is used instead of the
# configure-time download, which has timed out on Colab.
if [[ -n "${TENSORRT_ROOTDIR:-}" && "${EXTRA_CMAKE_ARGS:-}" != *-DTENSORRT_ROOTDIR=* ]]; then
    EXTRA_CMAKE+=("-DTENSORRT_ROOTDIR=${TENSORRT_ROOTDIR}")
fi

# Step 6's default ONNX Runtime build needs no GPU. On a rented box that is paid
# time for nothing — run it at home first and set this to 1 to keep the metered
# clock on GPU-only work. It skips only that CPU build: step 6's UnitTests on the
# GPU build still run, since test_gpu_postprocess needs the device.
SKIP_DEFAULT_PATH="${SKIP_DEFAULT_PATH:-0}"

MODEL="${MODEL:-}"                                   # .onnx or .engine — required for steps 2-5
VIDEO="${VIDEO:-}"                                   # >= 1000 frames — required for step 4
IMAGE="${IMAGE:-$REPO/data/dog.jpg}"
LABELS="${LABELS:-$REPO/data/coco-labels-91.txt}"

# Integration tests run from $REPO so their relative data/ paths resolve; keep a
# relative MODEL argument valid across that directory change.
if [[ -n "${MODEL}" && "${MODEL}" != /* && -f "${MODEL}" ]]; then
    MODEL="$(cd "$(dirname "${MODEL}")" && pwd)/$(basename "${MODEL}")"
fi

# libnvinfer dlopens libnvinfer_builder_resource.so at engine-build time. A
# dlopen from inside a dependency does not use the executable's RUNPATH, so
# without this every run dies with "Unable to load library" before it builds
# an engine. Covers both TensorRT sources: an existing prefix and the tarball
# cmake/deps downloads into build-gpu/_deps.
# A prefix may arrive either as TENSORRT_ROOTDIR or inside EXTRA_CMAKE_ARGS.
#
# Called again after step 1: on a fresh box the tarball does not exist until
# that configure downloads it, so a glob at startup finds nothing and every
# engine build fails with "Unable to load library: libnvinfer_builder_resource_*"
# (first seen on a fresh Colab T4; a re-used box hid it).
TRT_PREFIX="${TENSORRT_ROOTDIR:-$(sed -n 's/.*-DTENSORRT_ROOTDIR=\([^ ]*\).*/\1/p' <<< "${EXTRA_CMAKE_ARGS:-}")}"
add_trt_libs() {
    local trtlib
    for trtlib in "${TRT_PREFIX:-/nonexistent}/lib" "$REPO"/build-gpu/_deps/TensorRT-*/lib; do
        [[ -d "$trtlib" && ":${LD_LIBRARY_PATH:-}:" != *":${trtlib}:"* ]] \
            && LD_LIBRARY_PATH="${trtlib}:${LD_LIBRARY_PATH:-}"
    done
    export LD_LIBRARY_PATH
}
add_trt_libs

mkdir -p "$RESULTS"
: > "$SUMMARY"

note()   { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
record() { printf '%-8s  %s\n' "$1" "$2" >> "$SUMMARY"; note "$1: $2"; }
pass()   { record PASS  "$1"; }
fail()   { record FAIL  "$1"; }
unrun()  { record UNRUN "$1"; }

# --- Watchdog -----------------------------------------------------------------
# Fires whether the gate finished, crashed, or hung. This is the layer that
# survives you forgetting about the box; the self-stop at the end only covers
# the clean path.
arm_watchdog() {
    if [[ "$WATCHDOG" != "1" ]]; then
        note "watchdog disabled (WATCHDOG=0) — nothing will stop this machine"
        return
    fi
    if command -v brev >/dev/null 2>&1; then
        sudo systemd-run --on-active="${DEADLINE_HOURS}h" --unit=gate-watchdog \
            "$(command -v brev)" stop "$(hostname)" 2>/dev/null \
            && note "watchdog armed: brev stop in ${DEADLINE_HOURS}h" && return
    fi
    # Fallback: halt the guest. Verify once on the Brev console that a halted VM
    # registers as *stopped* (storage-only billing) and not billed-but-off.
    if sudo shutdown -h "+$((DEADLINE_HOURS * 60))" 2>/dev/null; then
        note "watchdog armed: shutdown in ${DEADLINE_HOURS}h (verify it bills as stopped)"
    else
        note "WARNING: could not arm a watchdog — stop this instance yourself"
    fi
}

# --- Environment --------------------------------------------------------------
# Step 7 of the checklist wants driver, CUDA, TensorRT and DALI versions in the
# CHANGELOG, so these probes have to actually find something.

# TensorRT is normally NOT a system package here: cmake/deps/packages/TensorRT.cmake
# downloads the tarball and extracts it under ${CMAKE_BINARY_DIR}/_deps, so a probe
# that only looks in /usr/include finds nothing on a correct build. Search the build
# trees first, then TENSORRT_ROOTDIR, then the system paths, and read the version
# from the macros rather than guessing it from the directory name — a pin can be
# edited without the extracted path following.
probe_tensorrt() {
    local header=""
    local candidate
    for candidate in \
        "$REPO"/build-gpu/_deps/TensorRT-*/include/NvInferVersion.h \
        "$REPO"/build-*/_deps/TensorRT-*/include/NvInferVersion.h \
        "${TRT_PREFIX:-/nonexistent}"/include/NvInferVersion.h \
        /usr/include/x86_64-linux-gnu/NvInferVersion.h \
        /usr/include/NvInferVersion.h
    do
        [[ -f "$candidate" ]] && { header="$candidate"; break; }
    done

    if [[ -z "$header" ]]; then
        echo "NvInferVersion.h not found — run this after step 1, which downloads TensorRT"
        return
    fi

    # TensorRT may not put the numbers on NV_TENSORRT_*: those can expand to
    # TRT_<part>_ENTERPRISE, which is where the literal lives. Reading $3 blindly
    # yields "TRT_MAJOR_ENTERPRISE" and writes that into environment.txt, which
    # step 7 copies into the CHANGELOG. Resolve one level of indirection.
    trt_define() { # macro name
        local v
        v=$(awk -v m="$1" '$1=="#define" && $2==m {print $3; exit}' "$header")
        [[ "$v" =~ ^[0-9]+$ ]] || v=$(awk -v m="$v" '$1=="#define" && $2==m {print $3; exit}' "$header")
        echo "$v"
    }

    local major minor patch build
    major=$(trt_define NV_TENSORRT_MAJOR)
    minor=$(trt_define NV_TENSORRT_MINOR)
    patch=$(trt_define NV_TENSORRT_PATCH)
    build=$(trt_define NV_TENSORRT_BUILD)
    echo "TensorRT ${major}.${minor}.${patch}.${build}"
    echo "header: ${header}"
}

# DALI ships no version header in the extracted wheel, so the honest identifier is
# the Triton image it was extracted from — that is what fetch_dali.sh pins.
probe_dali() {
    if [[ ! -f "${DALI_ROOT}/include/dali/c_api.h" ]]; then
        echo "DALI not staged at ${DALI_ROOT} — run scripts/fetch_dali.sh"
        return
    fi
    echo "staged at ${DALI_ROOT}"
    # TRITON_IMAGE comes from scripts/versions.sh, sourced above — the same value
    # fetch_dali.sh resolves, so the recorded provenance follows the pin in
    # versions.env instead of duplicating it here.
    # fetch_dali.sh writes SOURCE; a prefix staged before it did is the Triton one.
    echo "extracted from: $(cat "${DALI_ROOT}/SOURCE" 2>/dev/null || echo "${TRITON_IMAGE}")"
    find "$DALI_ROOT" -maxdepth 1 -name 'libdali*.so' -printf '%f %s bytes\n' 2>/dev/null
}

capture_env() {
    note "=== environment ==="
    {
        echo "--- driver / GPU ---"; nvidia-smi 2>&1 | head -12
        nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total \
            --format=csv 2>&1
        echo "--- CUDA forward compat ---"
        grep -o '[^:]*compat[^:]*' <<< "${LD_LIBRARY_PATH:-}" || echo "not in use"
        echo "--- nvcc ---";         nvcc --version 2>&1 | tail -2
        echo "--- TensorRT ---";     probe_tensorrt
        echo "--- DALI ---";         probe_dali
        echo "--- repo ---";         git -C "$REPO" log --oneline -1 2>&1
        echo "--- arch ---";         echo "CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
    } > "${RESULTS}/environment.txt" 2>&1
    note "environment written to environment.txt (needed for the CHANGELOG entry, step 7)"
}

# --- Step 1: build the matrix -------------------------------------------------
step_build() {
    note "=== step 1: build matrix ==="

    # The default GPU pipeline: CUDA preprocessing (kernel + nvJPEG) and CUDA
    # postprocessing.
    if cmake -S "$REPO" -B "$REPO/build-gpu" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_GPU_PIPELINE=ON \
             -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
             -DCMAKE_BUILD_TYPE=Release -DWERROR=ON "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-gpu" --parallel >> "$LOG" 2>&1; then
        pass "full TensorRT + CUDA preprocess + CUDA postprocess build"
    else
        # Everything downstream needs this binary, so this is the one fatal step.
        fail "full TensorRT + CUDA preprocess + CUDA postprocess build"
        return 1
    fi

    # The alternative pipeline: DALI preprocessing + CUDA postprocessing.
    if [[ ! -f "${DALI_ROOT}/include/dali/c_api.h" ]]; then
        unrun "TensorRT + DALI preprocess + CUDA postprocess build — DALI not staged
          at ${DALI_ROOT} (scripts/fetch_dali.sh)"
    elif cmake -S "$REPO" -B "$REPO/build-gpu-dali" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_GPU_PIPELINE=ON -DUSE_DALI=ON \
             -DDALI_ROOT="$DALI_ROOT" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
             -DCMAKE_BUILD_TYPE=Release -DWERROR=ON "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-gpu-dali" --parallel >> "$LOG" 2>&1; then
        pass "full TensorRT + DALI preprocess + CUDA postprocess build"
    else
        fail "full TensorRT + DALI preprocess + CUDA postprocess build"
    fi

    if [[ "$SKIP_BUILD_MATRIX" == "1" ]]; then
        unrun "independent-halves builds and configure guards skipped
          (SKIP_BUILD_MATRIX=1) — card-independent; run them on any CUDA box"
        return 0
    fi

    # The halves must build independently — DALI needs no nvcc, CUDA postprocess
    # needs no preprocessor. A change that silently couples them is a regression.
    if cmake -S "$REPO" -B "$REPO/build-cudapre-only" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_CUDA_PREPROCESS=ON \
             -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
             -DCMAKE_BUILD_TYPE=Release "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-cudapre-only" --parallel >> "$LOG" 2>&1; then
        pass "USE_CUDA_PREPROCESS=ON alone"
    else
        fail "USE_CUDA_PREPROCESS=ON alone"
    fi

    if cmake -S "$REPO" -B "$REPO/build-dali-only" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_DALI=ON \
             -DDALI_ROOT="$DALI_ROOT" -DCMAKE_BUILD_TYPE=Release "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-dali-only" --parallel >> "$LOG" 2>&1; then
        pass "USE_DALI=ON alone"
    else
        fail "USE_DALI=ON alone"
    fi

    if cmake -S "$REPO" -B "$REPO/build-cudapost-only" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_CUDA_POSTPROCESS=ON \
             -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
             -DCMAKE_BUILD_TYPE=Release "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-cudapost-only" --parallel >> "$LOG" 2>&1; then
        pass "USE_CUDA_POSTPROCESS=ON alone"
    else
        fail "USE_CUDA_POSTPROCESS=ON alone"
    fi

    # Guard check: these MUST fail at configure time. An architectural
    # commitment, so a successful configure here is the failure.
    for opt in USE_DALI USE_CUDA_PREPROCESS USE_CUDA_POSTPROCESS; do
        if cmake -S "$REPO" -B "$REPO/build-guard-$opt" -G Ninja \
                 -DUSE_ONNX_RUNTIME=ON "-D${opt}=ON" >> "$LOG" 2>&1; then
            fail "guard: ${opt} + ONNX Runtime should FATAL_ERROR but configured cleanly"
        else
            pass "guard: ${opt} + ONNX Runtime rejected at configure time"
        fi
        rm -rf "$REPO/build-guard-$opt"
    done

    # The two GPU preprocessors are alternatives: enabling both must fail.
    if cmake -S "$REPO" -B "$REPO/build-guard-both-pre" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_CUDA_PREPROCESS=ON -DUSE_DALI=ON \
             -DDALI_ROOT="$DALI_ROOT" "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1; then
        fail "guard: USE_CUDA_PREPROCESS + USE_DALI should FATAL_ERROR but configured cleanly"
    else
        pass "guard: USE_CUDA_PREPROCESS + USE_DALI rejected at configure time"
    fi
    rm -rf "$REPO/build-guard-both-pre"

    # Explicit: main() reads this to decide whether steps 2-5 have a binary to
    # run. Without it the status is whatever the guard loop's rm left behind.
    return 0
}

# --- Step 2/3: the four combinations ------------------------------------------
step_combinations() {
    note "=== step 2/3: four combinations ==="
    local app="$REPO/build-gpu/inference_app"

    if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
        unrun "four combinations — no MODEL set (export .onnx and re-run)"
        return
    fi

    # Smoke only. Real parity needs golden fixtures and an output-path flag,
    # neither of which exists yet (roadmap Phases 1 and 2).
    run_combo() { # name, extra flags...
        local name="$1"; shift
        if "$app" "$MODEL" "$IMAGE" "$LABELS" "$@" > "${RESULTS}/combo-${name}.txt" 2>&1; then
            pass "combination ${name} ran (smoke only, NOT a parity check)"
        else
            fail "combination ${name} crashed — see combo-${name}.txt"
        fi
    }
    run_combo cpu-cpu
    run_combo gpupre-cpupost --gpu-preprocess
    run_combo cpupre-gpupost --gpu-postprocess --segmentation
    run_combo gpu-gpu        --gpu-preprocess --gpu-postprocess --segmentation

    # The four-combination parity tolerances live in integration_test_gpu_parity.cpp,
    # compiled into both GPU pipeline builds. The DALI build's run skips when no
    # .dali pipeline matches the model's resolution.
    local build
    for build in build-gpu build-gpu-dali; do
        if [[ ! -x "$REPO/${build}/integration_tests" ]]; then
            unrun "four-combination parity (${build}) — integration_tests not built"
            continue
        fi
        local log="${RESULTS}/parity-integration-${build}.txt"
        local rc=0
        (cd "$REPO" && RFDETR_TEST_MODEL="$MODEL" "$REPO/${build}/integration_tests" \
            --gtest_filter='GpuParityIntegration.*') > "$log" 2>&1 || rc=$?
        if [[ "$rc" -ne 0 ]]; then
            fail "four-combination parity, ${build} — see parity-integration-${build}.txt"
        elif grep -qE '\[  SKIPPED \]|\[  FAILED  \]' "$log"; then
            unrun "four-combination parity, ${build} — skipped (see parity-integration-${build}.txt)"
        elif grep -q '\[  PASSED  \]' "$log"; then
            pass "four-combination parity, ${build} (integration_test_gpu_parity)"
        else
            unrun "four-combination parity, ${build} — no test result (see parity-integration-${build}.txt)"
        fi
    done
}

# --- Step 4: memory and long-run safety ---------------------------------------
step_sanitizer() {
    note "=== step 4: compute-sanitizer 1000-frame run ==="
    if [[ -z "$MODEL" || ! -f "$MODEL" || -z "$VIDEO" || ! -f "$VIDEO" ]]; then
        unrun "compute-sanitizer long run — needs an existing MODEL and a >=1000 frame VIDEO"
        return
    fi
    if ! command -v compute-sanitizer >/dev/null 2>&1; then
        unrun "compute-sanitizer long run — binary not on PATH (install CUDA toolkit)"
        return
    fi
    # Runs the default (CUDA preprocessing) build. Intermittent stream-ordering
    # bugs produce garbage, not a crash, so a short clean run proves nothing.
    compute-sanitizer --tool memcheck "$REPO/build-gpu/inference_app" \
        "$MODEL" "$VIDEO" "$LABELS" --segmentation --gpu-preprocess --gpu-postprocess \
        > "${RESULTS}/compute-sanitizer.txt" 2>&1
    local rc=$?

    # Two things have to hold, and the exit status is the half that is easy to
    # drop: an app that dies in the first second still makes the sanitizer print
    # "ERROR SUMMARY: 0 errors", so the summary line alone would record a clean
    # 1000-frame run that never happened.
    #
    # The count is anchored for the same reason: 'ERROR SUMMARY: 10 errors'
    # contains the substring '0 errors'.
    local clean=1
    grep -qE 'ERROR SUMMARY: 0 errors' "${RESULTS}/compute-sanitizer.txt" || clean=0

    # "no ERROR SUMMARY line" is ambiguous: it means either a clean run that was
    # cut short or a sanitizer that never attached. Reporting the second as FAIL
    # puts a tooling problem in the same column as a real memory error. Checked
    # first, because a sanitizer that never attached also exits non-zero.
    if grep -qE 'Unable to find injection library|terminated before first instrumented API call' \
             "${RESULTS}/compute-sanitizer.txt"; then
        unrun "compute-sanitizer could not instrument the app (toolkit/driver mismatch)
          — see compute-sanitizer.txt; NOT a clean run"
    elif [[ "$rc" -ne 0 ]]; then
        fail "compute-sanitizer: the run exited $rc — the 1000-frame run did not
          complete, so zero findings prove nothing. See compute-sanitizer.txt"
    elif [[ "$clean" -eq 1 ]]; then
        pass "compute-sanitizer: no findings on the long run"
    else
        fail "compute-sanitizer: findings present — see compute-sanitizer.txt"
    fi
}

# --- Step 5: benchmarks -------------------------------------------------------
step_benchmarks() {
    note "=== step 5: benchmarks ==="
    if cmake -S "$REPO" -B "$REPO/build-gpu-bench" -G Ninja \
             -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DUSE_GPU_PIPELINE=ON \
             -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
             -DCMAKE_BUILD_TYPE=Release -DBENCHMARKS=ON "${EXTRA_CMAKE[@]}" >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-gpu-bench" --parallel >> "$LOG" 2>&1 \
       && "$REPO/build-gpu-bench/benchmarks" > "${RESULTS}/benchmarks.txt" 2>&1; then
        pass "benchmarks ran — see benchmarks.txt"
    else
        fail "benchmarks build or run failed"
    fi

    unrun "per-stage four-combination benchmark with a real engine — the
          H2D+infer+D2H stage needs an engine; bench_gpu_pipeline.cpp covers
          preprocess and postprocess. Phase 4"
}

# --- Step 6: the default path is unchanged ------------------------------------
step_default_path() {
    note "=== step 6: default ONNX Runtime path ==="

    # SKIP_DEFAULT_PATH moves the *CPU* build off the metered clock. It must not
    # touch the GPU-build UnitTests below: test_gpu_postprocess needs the rented
    # device to run rather than GTEST_SKIP(), which is the whole reason this
    # script is on a GPU box at all.
    if [[ "$SKIP_DEFAULT_PATH" == "1" ]]; then
        unrun "default ONNX Runtime build + UnitTests skipped on this box
          (SKIP_DEFAULT_PATH=1) — run it locally, it needs no GPU"
    elif cmake -S "$REPO" -B "$REPO/build-default" -G Ninja \
             -DCMAKE_BUILD_TYPE=Release >> "$LOG" 2>&1 \
       && cmake --build "$REPO/build-default" --parallel >> "$LOG" 2>&1 \
       && ctest --test-dir "$REPO/build-default" --output-on-failure -R UnitTests \
            > "${RESULTS}/unit-tests-default.txt" 2>&1; then
        pass "default ONNX Runtime build + UnitTests"
    else
        fail "default ONNX Runtime build or UnitTests — see unit-tests-default.txt"
    fi

    # A green build and green UnitTests are not the checklist's first step-6 box:
    # that one asks for output bit-identical to the pre-change baseline, which
    # needs an inference run and something to diff it against. Neither exists
    # here, so it is reported unrun rather than absorbed into the PASS above.
    unrun "default path bit-identical to the pre-change baseline — no baseline
          artefact to diff against"

    if ctest --test-dir "$REPO/build-gpu" --output-on-failure -R UnitTests \
           > "${RESULTS}/unit-tests-gpu.txt" 2>&1; then
        pass "UnitTests on the GPU build (test_gpu_postprocess runs, not skipped)"
    else
        fail "UnitTests on the GPU build — see unit-tests-gpu.txt"
    fi

    # Cannot be checked here by construction: this box has a device, so the
    # GTEST_SKIP() path never executes. Run it on a CPU-only machine.
    unrun "GPU tests report SKIPPED on a device-less machine — untestable on this
          box by construction; verify on a CPU-only host"
}

# --- Main ---------------------------------------------------------------------
main() {
    note "gate starting; results in ${RESULTS}"
    arm_watchdog

    # Cheap preflight so a missing toolchain shows up in seconds rather than
    # after a long failing configure.
    command -v nvidia-smi >/dev/null || note "WARNING: no nvidia-smi — is this a GPU box?"
    command -v nvcc       >/dev/null || note "WARNING: no nvcc — CUDA postprocess will not build"

    local build_ok=0
    step_build || build_ok=1
    add_trt_libs

    # After step 1, not before: TensorRT is downloaded by that configure into
    # build-gpu/_deps, so probing earlier would report it missing on every box.
    capture_env

    if [[ "$build_ok" -eq 0 ]]; then
        step_combinations
        step_sanitizer
        step_benchmarks
    fi
    step_default_path

    note "=== summary ==="
    sort -k1,1 "$SUMMARY" | tee -a "$LOG"
    note "$(grep -c '^PASS'  "$SUMMARY") passed, \
$(grep -c '^FAIL'  "$SUMMARY") failed, \
$(grep -c '^UNRUN' "$SUMMARY") unrun"
    note "step 7 is yours: put these numbers, plus environment.txt, in CHANGELOG.md
          and state the UNRUN items plainly as unrun"

    sync
    if [[ "$SELF_STOP" == "1" ]] && command -v brev >/dev/null 2>&1; then
        note "stopping instance — storage-only billing from here"
        brev stop "$(hostname)"
    else
        note "SELF_STOP off or brev CLI missing — STOP THE INSTANCE YOURSELF"
    fi
}

main "$@"
