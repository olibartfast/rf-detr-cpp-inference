cmake_minimum_required(VERSION 3.12)
project(rfdetr_inference VERSION 0.7.2 LANGUAGES CXX C)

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

if(SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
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
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${flag}>)
    endforeach()
    foreach(flag IN LISTS STRICT_UBSAN_C_FLAGS)
        add_compile_options($<$<COMPILE_LANGUAGE:C>:${flag}>)
    endforeach()
    add_compile_options(-fno-omit-frame-pointer)
    add_link_options(${STRICT_UBSAN_CXX_FLAGS})
    message(STATUS "Sanitizer: strict UndefinedBehaviorSanitizer checks enabled (CXX: ${STRICT_UBSAN_CXX_FLAGS}; C: ${STRICT_UBSAN_C_FLAGS})")
elseif(THREAD_SANITIZER)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
    message(STATUS "Sanitizer: ThreadSanitizer enabled")
endif()

# --- Profiling (opt-in, orthogonal to CMAKE_BUILD_TYPE and the sanitizer options above) ---
# Preserves frame pointers and debug info on every compiled target, applied with
# add_compile_options rather than target_compile_options so it also reaches the
# rfdetr_inference_lib static library -- without that, perf/Valgrind call graphs terminate at the
# library boundary instead of showing the frames inside it.
option(PROFILING "Preserve frame pointers and debug info on every target for perf/Valgrind call graphs" OFF)
if(PROFILING)
    if(MSVC)
        add_compile_options(/Oy- /Zi)
    else()
        add_compile_options(-fno-omit-frame-pointer -g)
    endif()
    message(STATUS "Profiling: frame pointers preserved and debug info enabled on every target for perf/Valgrind call graphs")
endif()

# --- Backend Selection Options ---
option(USE_ONNX_RUNTIME "Build with ONNX Runtime backend support" ON)
option(USE_TENSORRT "Build with TensorRT backend support" OFF)
option(USE_LITERT "Build with LiteRT CPU backend support (.tflite models)" OFF)
option(USE_EXECUTORCH "Build with ExecuTorch backend support (.pte models)" OFF)
option(USE_OPENCV "Use OpenCV for image/video/display I/O instead of FFmpeg+SDL2+stb" OFF)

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
if(USE_EXECUTORCH)
    message(STATUS "  ET delegate:  ${EXECUTORCH_DELEGATE}")
endif()

# --- Dependency versions -----------------------------------------------------
# Reads versions.env, the single source of truth for every third-party pin, into
# cache variables. Must precede Deps.cmake: cmake/deps/packages/*.cmake
# interpolate these.
include("${CMAKE_SOURCE_DIR}/cmake/versions.cmake")

# --- Dependency resolution (unified package-manager facade) ------------------
# Encapsulates three resolution policies (apt+provided, conan+provided,
# vcpkg+provided) behind find_dependency_unified(). Each dependency is declared
# once in cmake/deps/packages/<Name>.cmake; the resolver picks the acquisition
# strategy per -DDEPS_MODE=apt|conan|vcpkg|auto. See docs/package-manager-architecture.md.
include("${CMAKE_SOURCE_DIR}/cmake/deps/Deps.cmake")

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
find_dependency_unified(GTest REQUIRED)
find_dependency_unified(stb REQUIRED)
find_dependency_unified(font8x8 REQUIRED)

# --- Source and Include Directories ---
set(SOURCE_DIR "${CMAKE_SOURCE_DIR}/src")
set(TEST_DIR "${CMAKE_SOURCE_DIR}/tests")
set(DATA_DIR "${CMAKE_SOURCE_DIR}/data")
set(THIRD_PARTY_DIR "${CMAKE_SOURCE_DIR}/third_party")

# Create the data directory if it doesn't exist
file(MAKE_DIRECTORY "${DATA_DIR}")

# --- Main Library ---
set(RFDETR_SOURCES
    "${SOURCE_DIR}/rfdetr_inference.cpp"
    "${SOURCE_DIR}/processing_utils.cpp"
    "${SOURCE_DIR}/media.cpp"
    "${SOURCE_DIR}/exif_orientation.cpp"
    "${SOURCE_DIR}/video_reader.cpp"
    "${SOURCE_DIR}/video_writer.cpp"
    "${SOURCE_DIR}/display.cpp"
    "${SOURCE_DIR}/video_pipeline.cpp"
    "${SOURCE_DIR}/cli_options.cpp"
    "${SOURCE_DIR}/backends/inference_backend.cpp"
    "${SOURCE_DIR}/backends/litert_contract.cpp"
    "${THIRD_PARTY_DIR}/font8x8/font8x8_basic.c"
)

# Add backend-specific sources
if(USE_ONNX_RUNTIME)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/backends/onnx_runtime_backend.cpp")
endif()

if(USE_TENSORRT)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/backends/tensorrt_backend.cpp")
endif()

if(USE_LITERT)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/backends/litert_backend.cpp")
endif()

# GPU pipeline sources
if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/gpu/gpu_context.cpp")
endif()
if(USE_DALI)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/gpu/dali_preprocessor.cpp")
endif()
if(USE_CUDA_PREPROCESS)
    list(APPEND RFDETR_SOURCES
        "${SOURCE_DIR}/gpu/rfdetr_preprocess.cu"
        "${SOURCE_DIR}/gpu/jpeg_decoder.cpp")
endif()
if(USE_CUDA_POSTPROCESS)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/gpu/rfdetr_postprocess.cu")
endif()
if(USE_EXECUTORCH)
    list(APPEND RFDETR_SOURCES "${SOURCE_DIR}/backends/executorch_backend.cpp")
endif()

add_library(rfdetr_inference_lib STATIC ${RFDETR_SOURCES})

# The project warning set is C++-only: -Wold-style-cast, -Wconversion and
# -Wdouble-promotion do not survive contact with the CUDA and CUB headers. Scope
# them to CXX rather than weakening them for everything.
target_compile_options(rfdetr_inference_lib PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${PROJECT_WARNING_FLAGS}>")
if(USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    target_compile_options(rfdetr_inference_lib PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
    set_target_properties(rfdetr_inference_lib PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

target_include_directories(rfdetr_inference_lib
    PUBLIC
        "${SOURCE_DIR}"
)

# Link libraries (includes, compile definitions, and link lines for every
# resolved dependency are carried by the Deps::<Name> targets produced by the
# unified facade).
target_link_libraries(rfdetr_inference_lib
    PUBLIC
        Deps::Threads
        Deps::stb
        Deps::font8x8
)

if(USE_OPENCV)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::OpenCV)
else()
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::FFmpeg Deps::SDL2)
endif()

if(USE_ONNX_RUNTIME)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::OnnxRuntime)
endif()

if(USE_LITERT)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::LiteRT)
endif()

if(USE_EXECUTORCH)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::ExecuTorch)

    # Exactly one op library may be linked: each registers its kernels from a static initializer,
    # and a second registration of the same op aborts the runtime at startup.
    #
    # optimized_native_cpu_ops_lib registers the optimized kernels plus portable fallbacks for
    # everything they do not cover, so it is a superset of portable_ops_lib. It is required for
    # .pte files exported by rfdetr >= 1.9.1: that release recombines the addmm ops XNNPACK leaves
    # un-delegated back into aten.linear, and aten::linear.out exists only in the optimized set
    # (portable registers addmm.out/mm.out but no linear.out). Without it such a program fails at
    # load with a missing-operator error.
    if(TARGET optimized_native_cpu_ops_lib)
        target_link_libraries(rfdetr_inference_lib PUBLIC optimized_native_cpu_ops_lib)
    else()
        target_link_libraries(rfdetr_inference_lib PUBLIC portable_ops_lib)
        message(WARNING
            "ExecuTorch prefix has no optimized_native_cpu_ops_lib; falling back to portable_ops_lib. "
            "A .pte exported by rfdetr >= 1.9.1 will fail to load (aten::linear.out is unregistered). "
            "Rebuild the ExecuTorch prefix with -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON.")
    endif()

    # The delegate library must be linked for its backend to self-register with the ExecuTorch
    # runtime; without it a .pte exported for that delegate fails at run time, not link time.
    if(EXECUTORCH_DELEGATE STREQUAL "xnnpack")
        target_link_libraries(rfdetr_inference_lib PUBLIC xnnpack_backend)
    endif()
endif()

if(USE_TENSORRT)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::TensorRT)

    # RPATH so the executable finds TensorRT/CUDA libs without LD_LIBRARY_PATH.
    deps_get_rec(TensorRT RPATH_DIRS _TRT_RPATH_DIRS)
    set(_GPU_RPATH_DIRS "${_TRT_RPATH_DIRS}")
    if(USE_DALI)
        deps_get_rec(DALI RPATH_DIRS _DALI_RPATH_DIRS)
        list(APPEND _GPU_RPATH_DIRS ${_DALI_RPATH_DIRS})
    endif()
    list(REMOVE_DUPLICATES _GPU_RPATH_DIRS)
    set_target_properties(rfdetr_inference_lib PROPERTIES
        BUILD_RPATH "${_GPU_RPATH_DIRS}"
        INSTALL_RPATH "${_GPU_RPATH_DIRS}"
        BUILD_RPATH_USE_ORIGIN TRUE
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::CUDAToolkit)
endif()
if(USE_CUDA_PREPROCESS)
    # nvJPEG ships in the CUDA Toolkit, so it carries no pin of its own;
    # FindCUDAToolkit defines the target when libnvjpeg is installed.
    if(NOT TARGET CUDA::nvjpeg)
        message(FATAL_ERROR
            "USE_CUDA_PREPROCESS=ON needs nvJPEG (CUDA::nvjpeg), which was not found.\n"
            "Install the toolkit's nvJPEG development package, e.g. libnvjpeg-dev-<cuda>.")
    endif()
    target_link_libraries(rfdetr_inference_lib PUBLIC CUDA::nvjpeg)
endif()
if(USE_DALI)
    target_link_libraries(rfdetr_inference_lib PUBLIC Deps::DALI)
endif()

# PUBLIC: main.cpp and the tests branch on these too. Set explicitly rather than
# relying on Deps::DALI to carry USE_DALI, and because the CUDA halves have no
# dependency of their own to hang off — without this the .cu file compiles to an
# empty translation unit and every GPU entry point throws "built without CUDA".
if(USE_CUDA_PREPROCESS)
    target_compile_definitions(rfdetr_inference_lib PUBLIC USE_CUDA_PREPROCESS)
endif()
if(USE_CUDA_POSTPROCESS)
    target_compile_definitions(rfdetr_inference_lib PUBLIC USE_CUDA_POSTPROCESS)
endif()
if(USE_DALI)
    target_compile_definitions(rfdetr_inference_lib PUBLIC USE_DALI)
endif()

# --- Main Application ---
add_executable(inference_app "${SOURCE_DIR}/main.cpp")
target_compile_options(inference_app PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(inference_app PRIVATE rfdetr_inference_lib)

# Set RPATH for the executable
if(USE_TENSORRT)
    set_target_properties(inference_app PROPERTIES
        BUILD_RPATH "${_GPU_RPATH_DIRS}"
        INSTALL_RPATH "${_GPU_RPATH_DIRS}"
        BUILD_RPATH_USE_ORIGIN TRUE
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

# Copy backend shared libraries next to the executable
if(USE_ONNX_RUNTIME)
    deps_get_rec(OnnxRuntime RUNTIME_LIBS _ORT_RUNTIME_LIBS)
    add_custom_command(TARGET inference_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_ORT_RUNTIME_LIBS}
                $<TARGET_FILE_DIR:inference_app>
        COMMENT "Copying ONNX Runtime library to output directory"
    )
endif()

# --- Unit Tests ---
set(UNIT_TEST_SOURCES "${TEST_DIR}/unit/test_rfdetr_inference.cpp" "${TEST_DIR}/unit/test_cli_options.cpp"
    "${TEST_DIR}/unit/test_litert_contract.cpp" "${TEST_DIR}/unit/test_exif_orientation.cpp")
if(USE_CUDA_POSTPROCESS)
    # The GPU parity gate needs no model and no DALI: it feeds synthetic tensors
    # to a mock backend that serves them from both host and device memory. Every
    # case skips at runtime when no device is present.
    list(APPEND UNIT_TEST_SOURCES "${TEST_DIR}/unit/test_gpu_postprocess.cpp")
endif()
if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    # Fixture-backed parity: preprocess parity needs DALI or CUDA preprocess,
    # end-to-end regression needs CUDA postprocess, and the CPU-determinism case
    # needs neither. The
    # file guards each group with #ifdef, so either half may be absent.
    list(APPEND UNIT_TEST_SOURCES "${TEST_DIR}/unit/test_gpu_parity.cpp")
endif()

add_executable(unit_tests ${UNIT_TEST_SOURCES})
target_compile_options(unit_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(unit_tests PRIVATE rfdetr_inference_lib Deps::GTest)
target_include_directories(unit_tests PRIVATE "${TEST_DIR}/unit")
target_compile_definitions(unit_tests PRIVATE
    GPU_PARITY_FIXTURE_DIR="${TEST_DIR}/data/gpu_parity"
    GPU_PARITY_DALI_DIR="${CMAKE_SOURCE_DIR}/data/dali"
)

# --- Integration Tests ---
set(INTEGRATION_TEST_SOURCES "${TEST_DIR}/integration/integration_test_rfdetr_inference.cpp")
if((USE_DALI OR USE_CUDA_PREPROCESS) AND USE_CUDA_POSTPROCESS)
    # End-to-end GPU parity: the four pre/post combinations against a real engine.
    # Skips at runtime without a model (or, for DALI, a matching .dali pipeline).
    list(APPEND INTEGRATION_TEST_SOURCES "${TEST_DIR}/integration/integration_test_gpu_parity.cpp")
endif()
if(USE_LITERT)
    list(APPEND INTEGRATION_TEST_SOURCES "${TEST_DIR}/integration/integration_test_litert.cpp")
endif()
add_executable(integration_tests ${INTEGRATION_TEST_SOURCES})
target_compile_options(integration_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(integration_tests PRIVATE rfdetr_inference_lib Deps::GTest)

# --- GPU parity fixture generator (dev tool, CPU-only) ---
add_executable(gpu_parity_gen "${TEST_DIR}/unit/gpu_parity_fixture_gen.cpp")
target_compile_options(gpu_parity_gen PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(gpu_parity_gen PRIVATE rfdetr_inference_lib)
target_include_directories(gpu_parity_gen PRIVATE "${TEST_DIR}/unit")

# Ensure the data directory exists before running integration tests
add_custom_command(TARGET integration_tests PRE_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DATA_DIR}"
    COMMENT "Creating data directory for integration tests"
)

# Tests load libdali.so and the TensorRT/CUDA libraries at runtime.
if(USE_TENSORRT)
    set_target_properties(unit_tests integration_tests PROPERTIES
        BUILD_RPATH "${_GPU_RPATH_DIRS}"
        BUILD_RPATH_USE_ORIGIN TRUE
    )
endif()

# --- Google Benchmark (opt-in via -DBENCHMARKS=ON) ---
option(BENCHMARKS "Build benchmark targets" OFF)
if(BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    find_dependency_unified(GoogleBenchmark REQUIRED)

    add_executable(benchmarks "${TEST_DIR}/benchmark/bench_preprocessing.cpp"
                              "${TEST_DIR}/benchmark/bench_gpu_pipeline.cpp"
                              "${TEST_DIR}/benchmark/bench_cpu_pipeline.cpp")
    target_compile_options(benchmarks PRIVATE ${PROJECT_WARNING_FLAGS})
    target_link_libraries(benchmarks PRIVATE rfdetr_inference_lib Deps::GoogleBenchmark)
    target_include_directories(benchmarks PRIVATE "${TEST_DIR}/unit")
    target_compile_definitions(benchmarks PRIVATE GPU_PARITY_FIXTURE_DIR="${TEST_DIR}/data/gpu_parity"
                                                 GPU_PARITY_DALI_DIR="${CMAKE_SOURCE_DIR}/data/dali")
    if(USE_CUDA_POSTPROCESS)
        # bench_gpu_pipeline.cpp reuses MockDeviceBackend from gpu_test_utils.hpp,
        # which includes <gtest/gtest.h>.
        target_link_libraries(benchmarks PRIVATE Deps::GTest)
    endif()
endif()

# Enable testing
enable_testing()
foreach(_catalog_case linux-x64 linux-x64-stale-download linux-arm64 windows-x64 windows-arm64
                      darwin-disabled darwin-root unknown-arch unknown-arch-root)
    add_test(NAME OnnxRuntimeCatalog-${_catalog_case}
        COMMAND ${CMAKE_COMMAND} -DREPO=${CMAKE_SOURCE_DIR}
            -DCASE=${_catalog_case} -DSCRATCH=${CMAKE_BINARY_DIR}/catalog-tests/${_catalog_case}
            -P ${CMAKE_SOURCE_DIR}/tests/cmake/test_onnxruntime_catalog.cmake)
endforeach()
add_test(NAME UnitTests COMMAND unit_tests)
add_test(NAME IntegrationTests COMMAND integration_tests
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"  # Ensure tests run from the project root
)

# --- Custom Target to Run All Tests ---
add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS unit_tests integration_tests
    COMMENT "Running all tests..."
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

# --- Write dependency lockfile (records which handler + version resolved each dep) ---
deps_lock_write()

# --- Valgrind: memcheck (correctness) + profilers (callgrind/massif) ---
# memcheck runs valgrind directly on the unit_tests binary (more predictable
# than `ctest -T MemCheck`, which requires full CTest/Dart dashboard config).
# The profilers run on the `benchmarks` target (preferred) or `inference_app`,
# producing callgrind.out / massif.out.<pid>. Read with `callgrind_annotate` /
# `ms_print`; `perf record/report` is a lower-overhead alternative.
find_program(VALGRIND_EXECUTABLE NAMES valgrind)
mark_as_advanced(VALGRIND_EXECUTABLE)
if(VALGRIND_EXECUTABLE)
    set(VALGRIND_MEMCHECK_OPTS
        "--error-exitcode=1 --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect"
        CACHE STRING "Flags passed to valgrind by the 'memcheck' target")
    if(EXISTS "${CMAKE_SOURCE_DIR}/valgrind.supp")
        string(APPEND VALGRIND_MEMCHECK_OPTS " --suppressions=${CMAKE_SOURCE_DIR}/valgrind.supp")
    endif()
    # Split into a CMake list so COMMAND passes each flag as a separate argument.
    separate_arguments(_VALGRIND_MEMCHECK_ARGS UNIX_COMMAND "${VALGRIND_MEMCHECK_OPTS}")

    add_custom_target(memcheck
        COMMAND ${VALGRIND_EXECUTABLE} ${_VALGRIND_MEMCHECK_ARGS} "$<TARGET_FILE:unit_tests>"
        DEPENDS unit_tests
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Running unit_tests under Valgrind memcheck"
        VERBATIM
    )

    if(TARGET benchmarks)
        set(_VALGRIND_PROFILE_TARGET benchmarks)
    else()
        set(_VALGRIND_PROFILE_TARGET inference_app)
    endif()
    set(VALGRIND_PROFILE_ARGS "" CACHE STRING "Extra args passed to the profiled binary by the callgrind/massif targets")
    separate_arguments(_VALGRIND_PROFILE_ARGS UNIX_COMMAND "${VALGRIND_PROFILE_ARGS}")

    add_custom_target(callgrind
        COMMAND ${VALGRIND_EXECUTABLE} --tool=callgrind --collect-jumps=yes --cache-sim=yes
                "$<TARGET_FILE:${_VALGRIND_PROFILE_TARGET}>" ${_VALGRIND_PROFILE_ARGS}
        DEPENDS ${_VALGRIND_PROFILE_TARGET}
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        COMMENT "CPU/cache profile of ${_VALGRIND_PROFILE_TARGET} with callgrind -> callgrind.out.<pid>"
        VERBATIM
    )

    add_custom_target(massif
        COMMAND ${VALGRIND_EXECUTABLE} --tool=massif --stacks=yes
                "$<TARGET_FILE:${_VALGRIND_PROFILE_TARGET}>" ${_VALGRIND_PROFILE_ARGS}
        DEPENDS ${_VALGRIND_PROFILE_TARGET}
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        COMMENT "Heap profile of ${_VALGRIND_PROFILE_TARGET} with massif -> massif.out.<pid>"
        VERBATIM
    )

    message(STATUS "Valgrind found: targets 'memcheck', 'callgrind', 'massif' available")
else()
    message(STATUS "Valgrind not found; memcheck/profiler targets disabled (install valgrind to enable)")
endif()
