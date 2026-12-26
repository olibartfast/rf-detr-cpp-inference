find_dependency_unified(GTest REQUIRED)

set(TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(TEST_SUPPORT_DIR "${TEST_DIR}/support")

# --- Unit Tests ---
set(UNIT_TEST_SOURCES
    unit/test_rfdetr_inference.cpp
    unit/test_cli_options.cpp
    unit/test_litert_contract.cpp
    unit/test_exif_orientation.cpp
)
if(USE_CUDA_POSTPROCESS)
    # The GPU parity gate needs no model and no DALI: it feeds synthetic tensors
    # to a mock backend that serves them from both host and device memory. Every
    # case skips at runtime when no device is present.
    list(APPEND UNIT_TEST_SOURCES unit/test_gpu_postprocess.cpp)
endif()
if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    # Fixture-backed parity: preprocess parity needs DALI or CUDA preprocess,
    # end-to-end regression needs CUDA postprocess, and the CPU-determinism case
    # needs neither. The file guards each group with #ifdef, so either half may
    # be absent.
    list(APPEND UNIT_TEST_SOURCES unit/test_gpu_parity.cpp)
endif()

add_executable(unit_tests ${UNIT_TEST_SOURCES})
set_target_properties(unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
target_compile_options(unit_tests PRIVATE ${PROJECT_WARNING_FLAGS})
rfdetr_apply_build_flags(unit_tests)
target_link_libraries(unit_tests PRIVATE rfdetr_inference_lib rfdetr_cli Deps::GTest)
target_include_directories(unit_tests PRIVATE
    "${TEST_SUPPORT_DIR}"
    "${TEST_DIR}/unit"
    "${PROJECT_SOURCE_DIR}/src"
)
target_compile_definitions(unit_tests PRIVATE
    GPU_PARITY_FIXTURE_DIR="${TEST_DIR}/data/gpu_parity"
    GPU_PARITY_DALI_DIR="${PROJECT_SOURCE_DIR}/data/dali"
)

# --- Integration Tests ---
set(INTEGRATION_TEST_SOURCES integration/integration_test_rfdetr_inference.cpp)
if((USE_DALI OR USE_CUDA_PREPROCESS) AND USE_CUDA_POSTPROCESS)
    # End-to-end GPU parity: the four pre/post combinations against a real engine.
    # Skips at runtime without a model (or, for DALI, a matching .dali pipeline).
    list(APPEND INTEGRATION_TEST_SOURCES integration/integration_test_gpu_parity.cpp)
endif()
if(USE_LITERT)
    list(APPEND INTEGRATION_TEST_SOURCES integration/integration_test_litert.cpp)
endif()
add_executable(integration_tests ${INTEGRATION_TEST_SOURCES})
set_target_properties(integration_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
target_compile_options(integration_tests PRIVATE ${PROJECT_WARNING_FLAGS})
rfdetr_apply_build_flags(integration_tests)
target_link_libraries(integration_tests PRIVATE rfdetr_inference_lib Deps::GTest)
target_include_directories(integration_tests PRIVATE
    "${TEST_SUPPORT_DIR}"
    "${PROJECT_SOURCE_DIR}/src"
)

# Tests load libdali.so and the TensorRT/CUDA libraries at runtime.
if(USE_TENSORRT)
    set_target_properties(unit_tests integration_tests PROPERTIES
        BUILD_RPATH "${_GPU_RPATH_DIRS}"
        BUILD_RPATH_USE_ORIGIN TRUE
    )
endif()

# --- Google Benchmark (opt-in via -DBENCHMARKS=ON) ---
if(BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    find_dependency_unified(GoogleBenchmark REQUIRED)

    add_executable(benchmarks
        benchmark/bench_preprocessing.cpp
        benchmark/bench_gpu_pipeline.cpp
        benchmark/bench_cpu_pipeline.cpp
    )
    set_target_properties(benchmarks PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    )
    target_compile_options(benchmarks PRIVATE ${PROJECT_WARNING_FLAGS})
    rfdetr_apply_build_flags(benchmarks)
    target_link_libraries(benchmarks PRIVATE rfdetr_inference_lib Deps::GoogleBenchmark)
    target_include_directories(benchmarks PRIVATE
        "${TEST_SUPPORT_DIR}"
        "${PROJECT_SOURCE_DIR}/src"
    )
    target_compile_definitions(benchmarks PRIVATE
        GPU_PARITY_FIXTURE_DIR="${TEST_DIR}/data/gpu_parity"
        GPU_PARITY_DALI_DIR="${PROJECT_SOURCE_DIR}/data/dali"
    )
endif()

# --- CTest ------------------------------------------------------------------
foreach(_catalog_case linux-x64 linux-x64-stale-download linux-arm64 windows-x64 windows-arm64
                      darwin-disabled darwin-root unknown-arch unknown-arch-root)
    add_test(NAME OnnxRuntimeCatalog-${_catalog_case}
        COMMAND ${CMAKE_COMMAND} -DREPO=${PROJECT_SOURCE_DIR}
            -DCASE=${_catalog_case} -DSCRATCH=${PROJECT_BINARY_DIR}/catalog-tests/${_catalog_case}
            -P ${TEST_DIR}/cmake/test_onnxruntime_catalog.cmake)
endforeach()
add_test(NAME UnitTests COMMAND unit_tests
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
)
add_test(NAME IntegrationTests COMMAND integration_tests
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
)

# --- Custom Target to Run All Tests ---
add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS unit_tests integration_tests
    COMMENT "Running all tests..."
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
)

# --- Valgrind: memcheck (correctness) + profilers (callgraph/massif) ---
# memcheck runs valgrind directly on the unit_tests binary (more predictable
# than `ctest -T MemCheck`, which requires full CTest/Dart dashboard config).
# The profilers run on the `benchmarks` target (preferred) or `inference_app`,
# producing callgrind.out / massif.out.<pid>.
find_program(VALGRIND_EXECUTABLE NAMES valgrind)
mark_as_advanced(VALGRIND_EXECUTABLE)
if(VALGRIND_EXECUTABLE)
    set(VALGRIND_MEMCHECK_OPTS
        "--error-exitcode=1 --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect"
        CACHE STRING "Flags passed to valgrind by the 'memcheck' target")
    if(EXISTS "${PROJECT_SOURCE_DIR}/valgrind.supp")
        string(APPEND VALGRIND_MEMCHECK_OPTS " --suppressions=${PROJECT_SOURCE_DIR}/valgrind.supp")
    endif()
    separate_arguments(_VALGRIND_MEMCHECK_ARGS UNIX_COMMAND "${VALGRIND_MEMCHECK_OPTS}")

    add_custom_target(memcheck
        COMMAND ${VALGRIND_EXECUTABLE} ${_VALGRIND_MEMCHECK_ARGS} "$<TARGET_FILE:unit_tests>"
        DEPENDS unit_tests
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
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
                "$<TARGET_FILE:${_VALGRIND_PROFILE_TARGET}>" ${VALGRIND_PROFILE_ARGS}
        DEPENDS ${_VALGRIND_PROFILE_TARGET}
        WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
        COMMENT "CPU/cache profile of ${_VALGRIND_PROFILE_TARGET} with callgrind -> callgrind.out.<pid>"
        VERBATIM
    )

    add_custom_target(massif
        COMMAND ${VALGRIND_EXECUTABLE} --tool=massif --stacks=yes
                "$<TARGET_FILE:${_VALGRIND_PROFILE_TARGET}>" ${VALGRIND_PROFILE_ARGS}
        DEPENDS ${_VALGRIND_PROFILE_TARGET}
        WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
        COMMENT "Heap profile of ${_VALGRIND_PROFILE_TARGET} with massif -> massif.out.<pid>"
        VERBATIM
    )

    message(STATUS "Valgrind found: targets 'memcheck', 'callgrind', 'massif' available")
else()
    message(STATUS "Valgrind not found; memcheck/profiler targets disabled (install valgrind to enable)")
endif()
