cmake_minimum_required(VERSION 3.12)

# Project version single source of truth (checked against CHANGELOG.md and the
# other restatements by scripts/check_version_sync.sh).
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
    message(FATAL_ERROR "Missing VERSION file at ${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
endif()
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" RFDETR_PROJECT_VERSION LIMIT_COUNT 1)
string(STRIP "${RFDETR_PROJECT_VERSION}" RFDETR_PROJECT_VERSION)
if(NOT RFDETR_PROJECT_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "VERSION must contain MAJOR.MINOR.PATCH, got '${RFDETR_PROJECT_VERSION}'")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
project(rfdetr_inference VERSION ${RFDETR_PROJECT_VERSION} LANGUAGES CXX C)

# Set C++ standard to C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Compiler Warnings (applied to project targets only, not third-party) ---
set(PROJECT_WARNING_FLAGS
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Wold-style-cast
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
    -Wconversion
    -Wsign-conversion
    -Wnull-dereference
    -Wdouble-promotion
    -Wformat=2
    -Wimplicit-fallthrough
)

# Treat warnings as errors in CI (opt-in via -DWERROR=ON)
option(WERROR "Treat compiler warnings as errors" OFF)
if(WERROR)
    list(APPEND PROJECT_WARNING_FLAGS -Werror)
endif()

# --- Options ----------------------------------------------------------------
option(USE_ONNX_RUNTIME "Build with ONNX Runtime backend support" ON)
option(USE_TENSORRT "Build with TensorRT backend support" OFF)
option(USE_LITERT "Build with LiteRT CPU backend support (.tflite models)" OFF)
option(USE_EXECUTORCH "Build with ExecuTorch backend support (.pte models)" OFF)
option(USE_OPENCV "Use OpenCV for image/video/display I/O instead of FFmpeg+SDL2+stb" OFF)
option(BENCHMARKS "Build benchmark targets" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_RFDETR_TESTS_DEFAULT ON)
else()
    set(_RFDETR_TESTS_DEFAULT OFF)
endif()
option(RFDETR_BUILD_TESTS "Build tests and developer tools" ${_RFDETR_TESTS_DEFAULT})
unset(_RFDETR_TESTS_DEFAULT)

# --- Sanitizers (debug builds, opt-in) ---
# ASan+UBSan, strict UBSan, and TSan are separate modes. ASan and TSan are
# mutually exclusive: clang/gcc forbid combining them (e.g.
# -fsanitize=address,thread is a hard error). Keep strict UBSan separate so the
# noisier checks stay opt-in.
option(SANITIZERS "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(STRICT_UBSAN "Enable stricter UndefinedBehaviorSanitizer checks" OFF)
option(THREAD_SANITIZER "Enable ThreadSanitizer (data-race detection)" OFF)

if((SANITIZERS AND STRICT_UBSAN) OR (SANITIZERS AND THREAD_SANITIZER) OR (STRICT_UBSAN AND THREAD_SANITIZER))
    message(FATAL_ERROR "SANITIZERS, STRICT_UBSAN, and THREAD_SANITIZER are mutually exclusive. Enable only one.")
endif()

set(RFDETR_PROJECT_COMPILE_OPTIONS "")
set(RFDETR_PROJECT_CXX_COMPILE_OPTIONS "")
set(RFDETR_PROJECT_LINK_OPTIONS "")

if(SANITIZERS)
    list(APPEND RFDETR_PROJECT_COMPILE_OPTIONS -fsanitize=address,undefined -fno-omit-frame-pointer)
    list(APPEND RFDETR_PROJECT_LINK_OPTIONS -fsanitize=address,undefined)
    message(STATUS "Sanitizers: AddressSanitizer + UndefinedBehaviorSanitizer enabled")
elseif(STRICT_UBSAN)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(STRICT_UBSAN_CXX_FLAGS -fsanitize=undefined,local-bounds,vptr,implicit-conversion)
        set(STRICT_UBSAN_C_FLAGS -fsanitize=undefined,local-bounds,implicit-conversion)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(STRICT_UBSAN_CXX_FLAGS -fsanitize=undefined,bounds-strict,vptr)
        set(STRICT_UBSAN_C_FLAGS -fsanitize=undefined,bounds-strict)
    else()
        message(FATAL_ERROR "STRICT_UBSAN is supported only with Clang or GCC")
    endif()
    foreach(flag IN LISTS STRICT_UBSAN_CXX_FLAGS)
        list(APPEND RFDETR_PROJECT_CXX_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:${flag}>")
    endforeach()
    foreach(flag IN LISTS STRICT_UBSAN_C_FLAGS)
        list(APPEND RFDETR_PROJECT_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:C>:${flag}>")
    endforeach()
    list(APPEND RFDETR_PROJECT_COMPILE_OPTIONS -fno-omit-frame-pointer)
    list(APPEND RFDETR_PROJECT_LINK_OPTIONS ${STRICT_UBSAN_CXX_FLAGS})
    message(STATUS "Sanitizer: strict UndefinedBehaviorSanitizer checks enabled (CXX: ${STRICT_UBSAN_CXX_FLAGS}; C: ${STRICT_UBSAN_C_FLAGS})")
elseif(THREAD_SANITIZER)
    list(APPEND RFDETR_PROJECT_COMPILE_OPTIONS -fsanitize=thread -fno-omit-frame-pointer)
    list(APPEND RFDETR_PROJECT_LINK_OPTIONS -fsanitize=thread)
    message(STATUS "Sanitizer: ThreadSanitizer enabled")
endif()

# --- Profiling (opt-in, orthogonal to CMAKE_BUILD_TYPE and the sanitizer options above) ---
# Preserves frame pointers and debug info on every project target, so
# perf/Valgrind call graphs reach inside rfdetr_inference_lib.
option(PROFILING "Preserve frame pointers and debug info on every target for perf/Valgrind call graphs" OFF)
if(PROFILING)
    if(MSVC)
        list(APPEND RFDETR_PROJECT_COMPILE_OPTIONS /Oy- /Zi)
    else()
        list(APPEND RFDETR_PROJECT_COMPILE_OPTIONS -fno-omit-frame-pointer -g)
    endif()
    message(STATUS "Profiling: frame pointers preserved and debug info enabled on every target for perf/Valgrind call graphs")
endif()

# Applies sanitizer/profiling flags to project targets only; third-party
# FetchContent targets (GoogleTest, Google Benchmark) stay untouched.
function(rfdetr_apply_build_flags target)
    if(RFDETR_PROJECT_COMPILE_OPTIONS)
        # Sanitizer/profiling flags are host compiler options; nvcc rejects
        # them unless scoped to C/C++ or wrapped with -Xcompiler.
        foreach(_option IN LISTS RFDETR_PROJECT_COMPILE_OPTIONS)
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:C>:${_option}>"
                "$<$<COMPILE_LANGUAGE:CXX>:${_option}>")
        endforeach()
    endif()
    if(RFDETR_PROJECT_CXX_COMPILE_OPTIONS)
        target_compile_options(${target} PRIVATE ${RFDETR_PROJECT_CXX_COMPILE_OPTIONS})
    endif()
    if(RFDETR_PROJECT_LINK_OPTIONS)
        target_link_options(${target} PRIVATE ${RFDETR_PROJECT_LINK_OPTIONS})
    endif()
endfunction()

# ExecuTorch delegates are chosen at .pte export time and consumed by the runtime; the C++ side's
# job is to link the matching backend library so the delegate self-registers. 'xnnpack' is the
# default and matches rfdetr's export(format="executorch", backend="xnnpack"). 'portable' links no
# delegate at all, leaving every operator to the CPU kernel library selected below. SDK-backed
# delegates (coreml, qnn) each pull an external SDK and are intentionally not wired here.
set(EXECUTORCH_DELEGATE "xnnpack" CACHE STRING "ExecuTorch delegate to link: xnnpack or portable")
set_property(CACHE EXECUTORCH_DELEGATE PROPERTY STRINGS xnnpack portable)

# Backend selection is compile-time and exclusive: exactly one backend is compiled in, so the
# count must be exactly 1. Without this check a second enabled backend would be silently dropped
# by the #ifdef/#elif chain in src/backends/inference_backend.cpp, and the binary would use a
# backend the user did not ask for.
set(_ENABLED_BACKENDS "")
foreach(_be USE_ONNX_RUNTIME USE_TENSORRT USE_EXECUTORCH USE_LITERT)
    if(${_be})
        list(APPEND _ENABLED_BACKENDS ${_be})
    endif()
endforeach()
list(LENGTH _ENABLED_BACKENDS _NUM_BACKENDS)
if(_NUM_BACKENDS EQUAL 0)
    message(FATAL_ERROR
        "At least one backend must be enabled. Set USE_ONNX_RUNTIME=ON, USE_TENSORRT=ON, USE_EXECUTORCH=ON, or USE_LITERT=ON")
elseif(_NUM_BACKENDS GREATER 1)
    string(REPLACE ";" ", " _BACKEND_LIST "${_ENABLED_BACKENDS}")
    message(FATAL_ERROR
        "Only one inference backend can be enabled at a time, but ${_NUM_BACKENDS} are on: ${_BACKEND_LIST}. "
        "Turn the others OFF, e.g. -DUSE_ONNX_RUNTIME=OFF -DUSE_EXECUTORCH=ON")
endif()

if(USE_EXECUTORCH AND NOT EXECUTORCH_DELEGATE MATCHES "^(xnnpack|portable)$")
    message(FATAL_ERROR "Unsupported EXECUTORCH_DELEGATE '${EXECUTORCH_DELEGATE}'. Valid values: xnnpack, portable")
endif()

# --- GPU Pipeline Options ----------------------------------------------------
# Two independent halves: GPU preprocessing and CUDA segmentation postprocessing.
# Preprocessing has two alternative implementations, chosen at configure time:
# our own CUDA kernel + nvJPEG (USE_CUDA_PREPROCESS, the default) or a serialized
# DALI pipeline (USE_DALI). Exactly one may be on. USE_GPU_PIPELINE turns on
# both halves, with CUDA preprocessing unless USE_DALI is also given. All are
# OFF by default so the standard ONNX Runtime build needs neither nvcc nor DALI.
option(USE_DALI "Build with DALI GPU preprocessing (alternative to USE_CUDA_PREPROCESS)" OFF)
option(USE_CUDA_PREPROCESS "Build with CUDA + nvJPEG GPU preprocessing" OFF)
option(USE_CUDA_POSTPROCESS "Build with CUDA segmentation postprocessing" OFF)
option(USE_GPU_PIPELINE "Enable GPU preprocessing (CUDA, or DALI with -DUSE_DALI=ON) and USE_CUDA_POSTPROCESS" OFF)

if(USE_GPU_PIPELINE)
    if(NOT USE_DALI)
        set(USE_CUDA_PREPROCESS ON)
    endif()
    set(USE_CUDA_POSTPROCESS ON)
endif()

if(USE_DALI AND USE_CUDA_PREPROCESS)
    message(FATAL_ERROR
        "USE_DALI and USE_CUDA_PREPROCESS are alternative GPU preprocessors; enable exactly one.\n"
        "  CUDA kernel + nvJPEG (default): -DUSE_CUDA_PREPROCESS=ON\n"
        "  DALI pipeline:                  -DUSE_DALI=ON -DDALI_ROOT=<dir>\n"
        "With USE_GPU_PIPELINE=ON, passing -DUSE_DALI=ON selects DALI instead of the CUDA kernel.")
endif()

if((USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS) AND NOT USE_TENSORRT)
    message(FATAL_ERROR
        "The GPU pipeline requires the TensorRT backend (-DUSE_TENSORRT=ON -DUSE_ONNX_RUNTIME=OFF).\n"
        "Reason: DALI must write into, and the CUDA kernels must read from, the inference engine's\n"
        "device buffers. Only the TensorRT backend exposes device pointers and a CUDA stream; the\n"
        "ONNX Runtime backend is host-memory only.")
endif()

message(STATUS "Backend configuration:")
message(STATUS "  ONNX Runtime: ${USE_ONNX_RUNTIME}")
message(STATUS "  TensorRT:     ${USE_TENSORRT}")
message(STATUS "  DALI preprocessing:      ${USE_DALI}")
message(STATUS "  CUDA preprocessing:      ${USE_CUDA_PREPROCESS}")
message(STATUS "  CUDA postprocessing:     ${USE_CUDA_POSTPROCESS}")
message(STATUS "  LiteRT:       ${USE_LITERT}")
message(STATUS "  ExecuTorch:   ${USE_EXECUTORCH}")
message(STATUS "  Tests/tools:  ${RFDETR_BUILD_TESTS}")
if(USE_EXECUTORCH)
    message(STATUS "  ET delegate:  ${EXECUTORCH_DELEGATE}")
endif()

# --- Dependency versions -----------------------------------------------------
# Reads versions.env, the single source of truth for every third-party pin, into
# cache variables. Must precede Deps.cmake: cmake/deps/packages/*.cmake
# interpolate these.
include("${PROJECT_SOURCE_DIR}/cmake/versions.cmake")

# --- Dependency resolution (unified package-manager facade) ------------------
# Encapsulates three resolution policies (apt+provided, conan+provided,
# vcpkg+provided) behind find_dependency_unified(). Each dependency is declared
# once in cmake/deps/packages/<Name>.cmake; the resolver picks the acquisition
# strategy per -DDEPS_MODE=apt|conan|vcpkg|auto. See docs/package-manager-architecture.md.
include("${PROJECT_SOURCE_DIR}/cmake/deps/Deps.cmake")

include(FetchContent)

if(USE_ONNX_RUNTIME)
    find_dependency_unified(OnnxRuntime REQUIRED)
endif()

if(USE_TENSORRT)
    find_dependency_unified(TensorRT REQUIRED)
endif()

if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    find_dependency_unified(CUDAToolkit REQUIRED)
endif()

if(USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    # nvcc is only required for the CUDA kernels; the DALI half is plain C++
    # against the DALI C API.
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Default from versions.env (CUDA_ARCHITECTURES); 86 = RTX 30-series.
        # Override per machine with -DCMAKE_CUDA_ARCHITECTURES="86;89".
        set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures to build kernels for" FORCE)
    endif()
    message(STATUS "  CUDA architectures:      ${CMAKE_CUDA_ARCHITECTURES}")
endif()

if(USE_DALI)
    if(NOT DEFINED DALI_ROOT AND NOT DEFINED DALI_ROOTDIR)
        message(FATAL_ERROR
            "USE_DALI=ON requires -DDALI_ROOT=<dir>.\n"
            "NVIDIA ships no standalone C++ DALI distribution; stage it from a pinned Triton\n"
            "container with:\n"
            "    ./scripts/fetch_dali.sh\n"
            "then reconfigure with -DDALI_ROOT=$ENV{HOME}/dependencies/dali")
    endif()
    find_dependency_unified(DALI REQUIRED)
endif()
if(USE_EXECUTORCH)
    # Let the catalog's find_package(executorch CONFIG) probe see a prebuilt install prefix
    # before the chain falls through to building ExecuTorch from source.
    if(EXECUTORCH_ROOTDIR)
        list(APPEND CMAKE_PREFIX_PATH "${EXECUTORCH_ROOTDIR}")
    endif()
    find_dependency_unified(ExecuTorch REQUIRED)
endif()

if(USE_LITERT)
    find_dependency_unified(LiteRT REQUIRED)
endif()

if(USE_OPENCV)
    find_dependency_unified(OpenCV REQUIRED)
else()
    find_dependency_unified(FFmpeg REQUIRED)
    find_dependency_unified(SDL2 REQUIRED)
endif()
find_dependency_unified(Threads REQUIRED)
find_dependency_unified(stb REQUIRED)
find_dependency_unified(font8x8 REQUIRED)

# RPATH so executables find TensorRT/CUDA libs without LD_LIBRARY_PATH.
if(USE_TENSORRT)
    deps_get_rec(TensorRT RPATH_DIRS _TRT_RPATH_DIRS)
    set(_GPU_RPATH_DIRS "${_TRT_RPATH_DIRS}")
    if(USE_DALI)
        deps_get_rec(DALI RPATH_DIRS _DALI_RPATH_DIRS)
        list(APPEND _GPU_RPATH_DIRS ${_DALI_RPATH_DIRS})
    endif()
    list(REMOVE_DUPLICATES _GPU_RPATH_DIRS)
endif()

# --- Targets ----------------------------------------------------------------
# Backend/pipeline feature macros are usage requirements of every project
# target that branches on them (library, CLI parser, app and tests), not only
# of the library. Keep them in one internal interface target.
add_library(rfdetr_features INTERFACE)
foreach(_feature USE_ONNX_RUNTIME USE_TENSORRT USE_EXECUTORCH USE_LITERT
                  USE_CUDA_PREPROCESS USE_CUDA_POSTPROCESS USE_DALI)
    if(${_feature})
        target_compile_definitions(rfdetr_features INTERFACE ${_feature})
    endif()
endforeach()

add_subdirectory(src)
add_subdirectory(apps)

if(RFDETR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
    add_subdirectory(tools)
endif()

# --- Write dependency lockfile (records which handler + version resolved each dep) ---
deps_lock_write()
