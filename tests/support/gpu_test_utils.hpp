#pragma once

// Shared scaffolding for the CUDA/DALI parity tests.
//
// CI compiles the GPU targets on runners that have no GPU, so every device
// test must SKIP rather than FAIL when no CUDA device is present. The macro
// and the device-serving mock backend are shared by
// test_gpu_postprocess.cpp and test_gpu_parity.cpp.

#if defined(USE_CUDA_POSTPROCESS) || defined(USE_CUDA_PREPROCESS) || defined(USE_DALI)

#include "gpu/gpu_context.hpp"
#include "mock_device_backend.hpp"

#include <gtest/gtest.h>

#define SKIP_WITHOUT_GPU()                                                                                             \
    do {                                                                                                               \
        if (!rfdetr::gpu::device_available()) {                                                                        \
            GTEST_SKIP() << "no CUDA device available";                                                                \
        }                                                                                                              \
    } while (false)

#endif // USE_CUDA_POSTPROCESS || USE_CUDA_PREPROCESS || USE_DALI
