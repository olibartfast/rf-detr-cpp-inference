# --- Main Library -----------------------------------------------------------
set(RFDETR_SOURCES
    core/rfdetr_inference.cpp
    core/processing_utils.cpp
    media/media.cpp
    media/exif_orientation.cpp
    media/display.cpp
    video/video_reader.cpp
    video/video_writer.cpp
    video/video_pipeline.cpp
    backends/inference_backend.cpp
    backends/litert_contract.cpp
    "${PROJECT_SOURCE_DIR}/third_party/font8x8/font8x8_basic.c"
)

if(USE_ONNX_RUNTIME)
    list(APPEND RFDETR_SOURCES backends/onnx_runtime_backend.cpp)
endif()
if(USE_TENSORRT)
    list(APPEND RFDETR_SOURCES backends/tensorrt_backend.cpp)
endif()
if(USE_LITERT)
    list(APPEND RFDETR_SOURCES backends/litert_backend.cpp)
endif()
if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    list(APPEND RFDETR_SOURCES gpu/gpu_context.cpp)
endif()
if(USE_DALI)
    list(APPEND RFDETR_SOURCES gpu/dali_preprocessor.cpp)
endif()
if(USE_CUDA_PREPROCESS)
    list(APPEND RFDETR_SOURCES gpu/rfdetr_preprocess.cu gpu/jpeg_decoder.cpp)
endif()
if(USE_CUDA_POSTPROCESS)
    list(APPEND RFDETR_SOURCES gpu/rfdetr_postprocess.cu)
endif()
if(USE_EXECUTORCH)
    list(APPEND RFDETR_SOURCES backends/executorch_backend.cpp)
endif()

add_library(rfdetr_inference_lib STATIC ${RFDETR_SOURCES})
add_library(rfdetr::inference_lib ALIAS rfdetr_inference_lib)

# Keep the build-tree artifact paths flat (build/librfdetr_inference_lib.a)
# for scripts, CI and packaging that predate the per-area CMake files.
set_target_properties(rfdetr_inference_lib PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)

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
rfdetr_apply_build_flags(rfdetr_inference_lib)

target_include_directories(rfdetr_inference_lib
    PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    PRIVATE
        "${PROJECT_SOURCE_DIR}/src"
)

# Link libraries (includes, compile definitions, and link lines for every
# resolved dependency are carried by the Deps::<Name> targets produced by the
# unified facade). Implementation dependencies are PRIVATE so consumers do not
# inherit SDK include paths; backend compile definitions stay PUBLIC because
# the application and tests branch on them.
target_link_libraries(rfdetr_inference_lib
    PRIVATE
        Deps::Threads
        Deps::stb
        Deps::font8x8
)

if(USE_OPENCV)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::OpenCV)
else()
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::FFmpeg Deps::SDL2)
endif()

if(USE_ONNX_RUNTIME)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::OnnxRuntime)
endif()
if(USE_LITERT)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::LiteRT)
endif()
if(USE_EXECUTORCH)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::ExecuTorch)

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
        target_link_libraries(rfdetr_inference_lib PRIVATE optimized_native_cpu_ops_lib)
    else()
        target_link_libraries(rfdetr_inference_lib PRIVATE portable_ops_lib)
        message(WARNING
            "ExecuTorch prefix has no optimized_native_cpu_ops_lib; falling back to portable_ops_lib. "
            "A .pte exported by rfdetr >= 1.9.1 will fail to load (aten::linear.out is unregistered). "
            "Rebuild the ExecuTorch prefix with -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON.")
    endif()

    # The delegate library must be linked for its backend to self-register with the ExecuTorch
    # runtime; without it a .pte exported for that delegate fails at run time, not link time.
    if(EXECUTORCH_DELEGATE STREQUAL "xnnpack")
        target_link_libraries(rfdetr_inference_lib PRIVATE xnnpack_backend)
    endif()
endif()

if(USE_TENSORRT)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::TensorRT)
    set_target_properties(rfdetr_inference_lib PROPERTIES
        BUILD_RPATH "${_GPU_RPATH_DIRS}"
        INSTALL_RPATH "${_GPU_RPATH_DIRS}"
        BUILD_RPATH_USE_ORIGIN TRUE
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

if(USE_DALI OR USE_CUDA_PREPROCESS OR USE_CUDA_POSTPROCESS)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::CUDAToolkit)
endif()
if(USE_CUDA_PREPROCESS)
    # nvJPEG ships in the CUDA Toolkit, so it carries no pin of its own;
    # FindCUDAToolkit defines the target when libnvjpeg is installed.
    if(NOT TARGET CUDA::nvjpeg)
        message(FATAL_ERROR
            "USE_CUDA_PREPROCESS=ON needs nvJPEG (CUDA::nvjpeg), which was not found.\n"
            "Install the toolkit's nvJPEG development package, e.g. libnvjpeg-dev-<cuda>.")
    endif()
    target_link_libraries(rfdetr_inference_lib PRIVATE CUDA::nvjpeg)
endif()
if(USE_DALI)
    target_link_libraries(rfdetr_inference_lib PRIVATE Deps::DALI)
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
