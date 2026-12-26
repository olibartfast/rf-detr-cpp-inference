# --- GPU parity fixture generator (dev tool, CPU-only) ---
add_executable(gpu_parity_gen gpu_parity_fixture_gen.cpp)
set_target_properties(gpu_parity_gen PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
target_compile_options(gpu_parity_gen PRIVATE ${PROJECT_WARNING_FLAGS})
rfdetr_apply_build_flags(gpu_parity_gen)
target_link_libraries(gpu_parity_gen PRIVATE rfdetr_inference_lib)
target_include_directories(gpu_parity_gen PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/support"
    "${PROJECT_SOURCE_DIR}/src"
)
