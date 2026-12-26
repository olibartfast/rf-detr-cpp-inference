#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace rfdetr::backend {

/**
 * @brief Abstract base class for inference backends (Strategy Pattern)
 *
 * This interface allows different inference engines (ONNX Runtime, TensorRT, etc.)
 * to be used interchangeably. Each backend implements how to:
 * - Load and initialize models
 * - Run inference
 * - Extract output tensor data
 */
class InferenceBackend {
  public:
    InferenceBackend() = default;
    virtual ~InferenceBackend() = default;
    InferenceBackend(const InferenceBackend &) = delete;
    InferenceBackend &operator=(const InferenceBackend &) = delete;
    InferenceBackend(InferenceBackend &&) = delete;
    InferenceBackend &operator=(InferenceBackend &&) = delete;

    /**
     * @brief Initialize the backend with a model file
     * @param model_path Path to the model file
     * @param input_shape Expected input shape [batch, channels, height, width]
     * @return Actual input shape detected from the model (for auto-detection)
     */
    virtual std::vector<int64_t> initialize(const std::filesystem::path &model_path,
                                            const std::vector<int64_t> &input_shape) = 0;

    /**
     * @brief Run inference on input data
     * @param input_data Preprocessed input data (flattened)
     * @param input_shape Shape of the input tensor
     * @return Vector of output tensors (backend-specific type)
     */
    virtual std::vector<void *> run_inference(std::span<const float> input_data,
                                              const std::vector<int64_t> &input_shape) = 0;

    /**
     * @brief Get the number of output tensors
     * @return Number of outputs from the model
     */
    [[nodiscard]] virtual size_t get_output_count() const = 0;

    /**
     * @brief Get output tensor data as float array
     * @param output_index Index of the output tensor
     * @param data Output buffer to fill with tensor data
     * @param size Expected size of the output tensor
     */
    virtual void get_output_data(size_t output_index, float *data, size_t size) = 0;

    /**
     * @brief Get output tensor shape
     * @param output_index Index of the output tensor
     * @return Shape of the output tensor
     */
    [[nodiscard]] virtual std::vector<int64_t> get_output_shape(size_t output_index) const = 0;

    /**
     * @brief Get the backend name (for logging/debugging)
     * @return String identifying the backend type
     */
    [[nodiscard]] virtual std::string get_backend_name() const = 0;

    // --- Device-side I/O (optional) -----------------------------------------
    //
    // Lets a GPU preprocessor write straight into the backend's input binding
    // and a GPU postprocessor read straight from its output bindings, with no
    // host round trip. Streams are passed as `void *` so this header stays
    // free of CUDA types and keeps compiling in the ONNX Runtime build.
    //
    // Backends without device memory inherit the defaults: `supports_device_io()`
    // returns false and every other entry point throws. Callers must check
    // `supports_device_io()` first.

    /**
     * @brief Whether this backend exposes device pointers and a CUDA stream
     */
    [[nodiscard]] virtual bool supports_device_io() const noexcept { return false; }

    /**
     * @brief Run inference reading the input from device memory
     * @param input_device Device pointer to a contiguous NCHW float tensor
     * @param input_shape Shape of the input tensor
     *
     * Enqueues on the backend stream and returns without synchronising: outputs
     * are not valid until synchronize_device(), or until a consumer enqueued on
     * the same stream runs. Host output buffers are NOT refreshed.
     */
    virtual void run_inference_device(const void *input_device, const std::vector<int64_t> &input_shape);

    /**
     * @brief Device pointer to the input binding, for a producer to write into
     */
    [[nodiscard]] virtual void *get_input_device_ptr() const;

    /**
     * @brief Device pointer to output tensor `output_index`
     */
    [[nodiscard]] virtual const void *get_output_device_ptr(size_t output_index) const;

    /**
     * @brief The backend's CUDA stream as an opaque handle (nullptr if none)
     */
    [[nodiscard]] virtual void *device_stream() const noexcept { return nullptr; }

    /**
     * @brief Block until all work enqueued on the backend stream has completed
     */
    virtual void synchronize_device() {}
};

/**
 * @brief Factory function to create backend instance (compile-time selection)
 * @return Unique pointer to the created backend
 * @throws std::runtime_error if no backend is available
 *
 * The backend is determined at compile time based on USE_ONNX_RUNTIME or USE_TENSORRT
 * preprocessor definitions. Only one backend is compiled into the binary.
 */
struct BackendOptions {
    int onnx_threads{0}; ///< 0 lets ONNX Runtime select its intra-op thread count.
};

std::unique_ptr<InferenceBackend> create_backend(BackendOptions options = {});

} // namespace rfdetr::backend
