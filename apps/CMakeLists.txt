# CLI parsing lives in its own internal target: the application owns the
# flags, while unit tests link `rfdetr_cli` without expanding the public
# inference library API.
add_library(rfdetr_cli STATIC cli_options.cpp)
add_library(rfdetr::cli ALIAS rfdetr_cli)
set_target_properties(rfdetr_cli PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
target_compile_options(rfdetr_cli PRIVATE ${PROJECT_WARNING_FLAGS})
rfdetr_apply_build_flags(rfdetr_cli)
target_include_directories(rfdetr_cli PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
# The CLI validates backend and GPU flags against the compiled-in features.
target_link_libraries(rfdetr_cli PRIVATE rfdetr_features)

# --- Main Application ---
add_executable(inference_app inference_app.cpp)
set_target_properties(inference_app PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
target_compile_options(inference_app PRIVATE ${PROJECT_WARNING_FLAGS})
rfdetr_apply_build_flags(inference_app)
target_link_libraries(inference_app PRIVATE rfdetr_inference_lib rfdetr_cli)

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
