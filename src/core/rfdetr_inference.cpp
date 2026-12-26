#include "core/processing_utils.hpp"
#include "media/exif_orientation.hpp"

#include <rfdetr/rfdetr_inference.hpp>

#if defined(USE_CUDA_POSTPROCESS) || defined(USE_CUDA_PREPROCESS) || defined(USE_DALI)
#include "gpu/gpu_context.hpp"
#endif
#ifdef USE_CUDA_POSTPROCESS
#include "gpu/rfdetr_postprocess.hpp"
#endif
#ifdef USE_CUDA_PREPROCESS
#include "gpu/jpeg_decoder.hpp"
#include "gpu/rfdetr_preprocess.hpp"
#endif
#ifdef USE_DALI
#include "gpu/dali_preprocessor.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(USE_CUDA_POSTPROCESS) || defined(USE_CUDA_PREPROCESS) || defined(USE_DALI)
struct RFDETRInference::GpuState {
    bool ready{false};
#ifdef USE_CUDA_PREPROCESS
    std::unique_ptr<rfdetr::gpu::JpegDecoder> jpeg_decoder;
#endif
#ifdef USE_DALI
    std::unique_ptr<rfdetr::gpu::DaliPreprocessor> dali_encoded;
    std::unique_ptr<rfdetr::gpu::DaliPreprocessor> dali_frame;
#endif
#if defined(USE_CUDA_PREPROCESS) || defined(USE_DALI)
    std::vector<uint8_t> encoded_bytes;
    rfdetr::gpu::DeviceBuffer frame_device;
#endif
#ifdef USE_CUDA_POSTPROCESS
    std::unique_ptr<rfdetr::gpu::SegPostprocessor> seg_postprocessor;
    rfdetr::gpu::SegPostprocessResult seg_result;
#endif
};
#endif

RFDETRInference::~RFDETRInference() = default;

namespace {

/// rfdetr 1.9.3 made `PostProcess(num_select=<negative>)` a construction-time
/// error rather than a silently accepted no-op; the cap is validated here for
/// the same reason.
void validate_config(const Config &config) {
    if (config.max_detections < 0) {
        throw std::invalid_argument("max_detections must be non-negative, got " +
                                    std::to_string(config.max_detections));
    }
    bool has_active_keypoint_class = false;
    for (const int count : config.keypoint_counts) {
        if (count < 0) {
            throw std::invalid_argument("keypoint_counts entries must be non-negative, got " + std::to_string(count));
        }
        if (count > 0) {
            has_active_keypoint_class = true;
        }
    }
    if (!config.keypoint_counts.empty() && !has_active_keypoint_class) {
        throw std::invalid_argument("keypoint_counts must include at least one class with keypoints");
    }
}

/// Channels per exported keypoint: x, y, sigmoid findability and visibility, three
/// precision-matrix Cholesky terms (two log-scale, one linear) in normalised coordinates,
/// inverted to the 2x2 pixel covariance, and a class_boost channel that is decoded but unused.
constexpr size_t kKeypointChannels = 8;

/// Fixed layout of the exported keypoint tensor, resolved once per postprocess call:
/// the per-query stride, the keypoint-class -> (count, offset) map, and the default
/// keypoint class to fall back on when a detection's class has no keypoints of its own.
struct KeypointLayout {
    size_t query_stride;
    std::vector<std::pair<size_t, size_t>> class_map;
    size_t default_class;
};

/// Channel-dim detection plus the num_keypoints/query_stride computation and the
/// two shape-validation throws, split out of `resolve_keypoint_layout` to keep its
/// cognitive complexity under clang-tidy's threshold.
struct KeypointTensorDims {
    size_t num_keypoints;
    size_t query_stride;
};

KeypointTensorDims detect_keypoint_tensor_dims(const std::vector<int64_t> &kp_shape) {
    const bool has_kp_channel_dim = kp_shape.size() >= 4;
    const auto num_keypoints =
        has_kp_channel_dim ? static_cast<size_t>(kp_shape[2]) : static_cast<size_t>(kp_shape[2]) / kKeypointChannels;
    const size_t query_stride = has_kp_channel_dim ? static_cast<size_t>(kp_shape[2]) * static_cast<size_t>(kp_shape[3])
                                                   : static_cast<size_t>(kp_shape[2]);

    if (has_kp_channel_dim && static_cast<size_t>(kp_shape[3]) != kKeypointChannels) {
        throw std::runtime_error("Keypoint tensor last dimension (" + std::to_string(kp_shape[3]) + ") must be " +
                                 std::to_string(kKeypointChannels));
    }
    if (!has_kp_channel_dim && static_cast<size_t>(kp_shape[2]) % kKeypointChannels != 0) {
        throw std::runtime_error("Flattened keypoint tensor channels (" + std::to_string(kp_shape[2]) +
                                 ") must be divisible by " + std::to_string(kKeypointChannels));
    }

    return KeypointTensorDims{num_keypoints, query_stride};
}

/// The kp_stride/class_map construction plus the divisibility throw and the
/// per-class-count throw, split out of `resolve_keypoint_layout` for the same
/// cognitive-complexity reason as `detect_keypoint_tensor_dims`.
std::vector<std::pair<size_t, size_t>> build_keypoint_class_map(size_t num_keypoints,
                                                                const std::vector<int> &keypoint_counts) {
    // Build keypoint class mapping: which classes have keypoints and at what offset.
    // The ONNX keypoint tensor is padded: each keypoint class gets K_max slots,
    // even if the class has 0 active keypoints.  The stride per class is computed
    // from the tensor shape, not from the per-class counts.
    const auto &kp_counts = keypoint_counts;
    const size_t num_kp_classes = kp_counts.empty() ? 0 : kp_counts.size();
    const size_t kp_stride =
        (num_kp_classes > 0) ? (num_keypoints / num_kp_classes) * kKeypointChannels : num_keypoints * kKeypointChannels;
    // Map: keypoint_class_index -> (num_kps, element_offset_in_tensor)
    std::vector<std::pair<size_t, size_t>> kp_map;
    if (!kp_counts.empty()) {
        kp_map.reserve(kp_counts.size());
        for (size_t c = 0; c < kp_counts.size(); ++c) {
            const auto count = static_cast<size_t>(kp_counts[c] >= 0 ? kp_counts[c] : 0);
            kp_map.emplace_back(count, c * kp_stride);
        }
    }
    // Validate keypoint tensor shape: total channels must be divisible by num_kp_classes
    if (num_kp_classes > 0 && num_keypoints % num_kp_classes != 0) {
        throw std::runtime_error("Keypoint tensor channels (" + std::to_string(num_keypoints) +
                                 ") not divisible by number of keypoint classes (" + std::to_string(num_kp_classes) +
                                 ")");
    }
    // Reject a configured per-class count larger than the tensor's per-class stride.
    // Each keypoint class is padded to the same number of slots, so a count that
    // overruns the stride would read into the next class's keypoints.
    if (num_kp_classes > 0) {
        const size_t per_class_slots = num_keypoints / num_kp_classes;
        for (size_t c = 0; c < kp_counts.size(); ++c) {
            const auto count = static_cast<size_t>(kp_counts[c] >= 0 ? kp_counts[c] : 0);
            if (count > per_class_slots) {
                throw std::runtime_error("Configured keypoint count " + std::to_string(kp_counts[c]) +
                                         " for keypoint class " + std::to_string(c) + " exceeds the per-class stride " +
                                         std::to_string(per_class_slots));
            }
        }
    }

    return kp_map;
}

/// The default-class selection: the keypoint class with the most active
/// keypoints. For single-class models (e.g. COCO person), all detections use
/// this class. Split out of `resolve_keypoint_layout` for the same reason as
/// `detect_keypoint_tensor_dims`.
size_t select_default_keypoint_class(const std::vector<std::pair<size_t, size_t>> &class_map) {
    size_t default_kp_class = 0;
    size_t max_kps = 0;
    for (size_t c = 0; c < class_map.size(); ++c) {
        if (class_map[c].first > max_kps) {
            max_kps = class_map[c].first;
            default_kp_class = c;
        }
    }
    return default_kp_class;
}

KeypointLayout resolve_keypoint_layout(const std::vector<int64_t> &kp_shape, const std::vector<int> &keypoint_counts) {
    const KeypointTensorDims dims = detect_keypoint_tensor_dims(kp_shape);
    std::vector<std::pair<size_t, size_t>> class_map = build_keypoint_class_map(dims.num_keypoints, keypoint_counts);
    const size_t default_kp_class = select_default_keypoint_class(class_map);

    return KeypointLayout{dims.query_stride, std::move(class_map), default_kp_class};
}

/// Decodes the keypoints for a single query, selecting the keypoint class to read
/// from (the detection's own class if it has keypoints, else `layout.default_class`),
/// then for each active keypoint slot: image-relative coordinates, sigmoid
/// findability/visibility, and the 2x2 precision-Cholesky -> pixel-covariance
/// inversion. Mirrors the decode that used to sit inline in the ranked-detections loop.
std::vector<KeypointResult> decode_query_keypoints(const std::vector<float> &kp_data, size_t q,
                                                   const KeypointLayout &layout, int best_class_idx, int orig_w,
                                                   int orig_h) {
    size_t selected_kp_class = layout.default_class;
    if (best_class_idx >= 0 && static_cast<size_t>(best_class_idx) < layout.class_map.size() &&
        layout.class_map[static_cast<size_t>(best_class_idx)].first > 0) {
        selected_kp_class = static_cast<size_t>(best_class_idx);
    }

    size_t num_kps = 0;
    size_t kp_offset = 0;
    if (selected_kp_class < layout.class_map.size()) {
        num_kps = layout.class_map[selected_kp_class].first;
        kp_offset = layout.class_map[selected_kp_class].second;
    }

    std::vector<KeypointResult> kp_results;
    kp_results.reserve(num_kps != 0 ? num_kps : 0);
    const size_t base = q * layout.query_stride;

    for (size_t k = 0; k < num_kps; ++k) {
        const size_t ch_off = kp_offset + k * kKeypointChannels;

        // Clip to available data
        if (base + ch_off + 7 >= kp_data.size()) {
            break;
        }

        KeypointResult kpr{};

        // RF-DETR keypoints are normalized image-relative coordinates.
        kpr.x = kp_data[base + ch_off + 0] * static_cast<float>(orig_w);
        kpr.y = kp_data[base + ch_off + 1] * static_cast<float>(orig_h);

        // Step e-f: Sigmoid findability and visibility
        kpr.findability = rfdetr::processing::sigmoid(kp_data[base + ch_off + 2]);
        kpr.visibility = rfdetr::processing::sigmoid(kp_data[base + ch_off + 3]);

        // Step g: Precision Cholesky -> pixel covariance
        const float log_l11 = kp_data[base + ch_off + 4];
        const float l21 = kp_data[base + ch_off + 5];
        const float log_l22 = kp_data[base + ch_off + 6];
        // Channel 7 = class_boost, skip (already aggregated into labels)

        constexpr float eps = 1e-6f;
        const float l11 = std::exp(log_l11) + eps;
        const float l22 = std::exp(log_l22) + eps;

        // L = [[l11, 0], [l21, l22]]
        // precision = L @ L^T
        const float p00 = l11 * l11;
        const float p01 = l11 * l21;
        const float p10 = l21 * l11;
        const float p11 = l21 * l21 + l22 * l22;

        // Invert 2x2 precision to get covariance
        const float det = p00 * p11 - p01 * p10;
        if (std::abs(det) > eps) {
            float inv_p00 = p11 / det;
            float inv_p01 = -p01 / det;
            float inv_p11 = p00 / det;

            // Pixel-space covariance: diag(width, height) * cov * diag(width, height).
            const float width = static_cast<float>(orig_w);
            const float height = static_cast<float>(orig_h);
            kpr.cov[0] = inv_p00 * width * width;
            kpr.cov[1] = inv_p01 * width * height;
            kpr.cov[2] = inv_p01 * width * height; // symmetric
            kpr.cov[3] = inv_p11 * height * height;
        } else {
            kpr.cov[0] = kpr.cov[1] = kpr.cov[2] = kpr.cov[3] = 0.0f;
        }

        kp_results.push_back(kpr);
    }

    return kp_results;
}

std::vector<float> preprocess_image_data(const rfdetr::media::Image &bgr_image, int &orig_h, int &orig_w,
                                         const Config &config) {
    if (bgr_image.empty()) {
        throw std::runtime_error("Input image is empty");
    }
    orig_h = bgr_image.height;
    orig_w = bgr_image.width;

    const auto res = static_cast<size_t>(config.resolution);
    std::vector<float> input_tensor_values(3 * res * res);
    rfdetr::media::preprocess_bgr_image(bgr_image, input_tensor_values, config.resolution, config.means, config.stds);
    return input_tensor_values;
}

} // namespace

RFDETRInference::RFDETRInference(const std::filesystem::path &model_path, const std::filesystem::path &label_file_path,
                                 Config config)
    : backend_(create_backend({config.onnx_threads})), config_(std::move(config)),
      input_shape_({1, 3, config_.resolution, config_.resolution}) {

    validate_config(config_);

    std::cout << "Using backend: " << backend_->get_backend_name() << "\n";

    // Initialize backend
    input_shape_ = backend_->initialize(model_path, input_shape_);

    // Update resolution if auto-detected
    if (config_.resolution == 0 && input_shape_.size() == 4) {
        config_.resolution = static_cast<int>(input_shape_[2]);
        std::cout << "Auto-detected model input resolution: " << config_.resolution << "x" << config_.resolution
                  << "\n";
    }

    // Validate number of outputs
    const size_t num_outputs = backend_->get_output_count();
    const size_t num_expected = [&]() -> size_t {
        if (config_.model_type == ModelType::SEGMENTATION) {
            return 3;
        }
        if (config_.model_type == ModelType::KEYPOINT) {
            return 3;
        }
        return 2;
    }();

    if (num_outputs < num_expected) {
        std::string type_str = [&] {
            if (config_.model_type == ModelType::SEGMENTATION) {
                return "Segmentation";
            }
            if (config_.model_type == ModelType::KEYPOINT) {
                return "Keypoint";
            }
            return "Detection";
        }();
        throw std::runtime_error(type_str + " model requires " + std::to_string(num_expected) +
                                 " outputs, but model has only " + std::to_string(num_outputs));
    }

    // Load COCO labels
    load_coco_labels(label_file_path);
}

RFDETRInference::RFDETRInference(std::unique_ptr<InferenceBackend> backend,
                                 const std::filesystem::path &label_file_path, Config config)
    : backend_(std::move(backend)), config_(std::move(config)),
      input_shape_({1, 3, config_.resolution, config_.resolution}) {
    validate_config(config_);
    load_coco_labels(label_file_path);
}

void RFDETRInference::load_coco_labels(const std::filesystem::path &label_file_path) {
    if (!std::filesystem::exists(label_file_path)) {
        throw std::runtime_error("Label file does not exist: " + label_file_path.string());
    }

    std::ifstream file(label_file_path);
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty()) {
            coco_labels_.push_back(line);
        }
    }
    if (coco_labels_.empty()) {
        throw std::runtime_error("No labels found in file: " + label_file_path.string());
    }
}

std::vector<float> RFDETRInference::preprocess_image(const std::filesystem::path &image_path, int &orig_h,
                                                     int &orig_w) {
    if (!std::filesystem::exists(image_path)) {
        throw std::runtime_error("Image file does not exist: " + image_path.string());
    }

    auto image = rfdetr::media::load_image(image_path);
    return preprocess_image_data(image, orig_h, orig_w, config_);
}

std::vector<float> RFDETRInference::preprocess_image(const rfdetr::media::Image &bgr_image, int &orig_h, int &orig_w) {
    return preprocess_image_data(bgr_image, orig_h, orig_w, config_);
}

void RFDETRInference::run_inference(std::span<const float> input_data) {
    // Run inference through backend
    backend_->run_inference(input_data, input_shape_);

    // Cache output data and shapes for postprocessing
    const size_t num_outputs = backend_->get_output_count();
    output_data_cache_.clear();
    output_shapes_cache_.clear();

    for (size_t i = 0; i < num_outputs; ++i) {
        auto shape = backend_->get_output_shape(i);
        const size_t size = std::accumulate(shape.begin(), shape.end(), size_t{1},
                                            [](size_t acc, int64_t dim) { return acc * static_cast<size_t>(dim); });

        std::vector<float> data(size);
        backend_->get_output_data(i, data.data(), size);

        output_data_cache_.push_back(std::move(data));
        output_shapes_cache_.push_back(std::move(shape));
    }
}

void RFDETRInference::postprocess_outputs(float scale_w, float scale_h, std::vector<float> &scores,
                                          std::vector<int> &class_ids, std::vector<BoundingBox> &boxes) {
    if (output_data_cache_.size() < 2) {
        throw std::runtime_error("Expected at least 2 output tensors, got " +
                                 std::to_string(output_data_cache_.size()));
    }

    const auto &dets_data = output_data_cache_[0];
    const auto &dets_shape = output_shapes_cache_[0];

    const auto &labels_data = output_data_cache_[1];
    const auto &labels_shape = output_shapes_cache_[1];

    const auto num_queries = static_cast<int>(dets_shape[1]);
    const auto num_classes = static_cast<int>(labels_shape[2]);
    const auto res = static_cast<float>(config_.resolution);
    const auto max_w = scale_w * res;
    const auto max_h = scale_h * res;

    // Rank the flattened query/class grid rather than taking a per-query argmax:
    // RF-DETR's class scores are independent sigmoids, so one query can clear the
    // threshold on several classes and an argmax would drop all but the strongest
    // (rfdetr 1.9.3, PR #1320). Results come out in descending-score order.
    const int background_slot = rfdetr::processing::resolve_background_slot(config_.background_class_id, num_classes);
    const auto num_foreground =
        static_cast<size_t>(rfdetr::processing::foreground_class_count(num_classes, background_slot));

    rfdetr::processing::build_foreground_scores(labels_data, num_queries, num_classes, background_slot, score_grid_);
    const auto ranked =
        rfdetr::processing::select_topk_multiclass(score_grid_, static_cast<size_t>(config_.max_detections));

    for (const size_t flat : ranked) {
        const float score = score_grid_[flat];
        // Negated so a NaN score is dropped rather than kept, matching upstream's
        // `scores > threshold` filter. The cap applies to the candidates ranked,
        // the threshold to the ones kept.
        if (!(score > config_.threshold)) {
            continue;
        }

        const size_t query = flat / num_foreground;
        const auto class_id = static_cast<int>(flat % num_foreground);
        if (static_cast<size_t>(class_id) >= coco_labels_.size()) {
            continue;
        }

        const size_t det_offset = query * static_cast<size_t>(dets_shape[2]);
        const float cx = dets_data[det_offset + 0] * res;
        const float cy = dets_data[det_offset + 1] * res;
        const float w = dets_data[det_offset + 2] * res;
        const float h = dets_data[det_offset + 3] * res;

        auto xyxy = rfdetr::processing::cxcywh_to_xyxy(cx, cy, w, h);
        auto scaled = rfdetr::processing::scale_box(xyxy, scale_w, scale_h);
        auto clamped = rfdetr::processing::clamp_box(scaled, max_w, max_h);

        BoundingBox box{clamped.x_min, clamped.y_min, clamped.x_max, clamped.y_max};

        scores.push_back(score);
        class_ids.push_back(class_id);
        boxes.push_back(box);
    }
}

void RFDETRInference::postprocess_segmentation_outputs(float scale_w, float scale_h, int orig_h, int orig_w,
                                                       std::vector<float> &scores, std::vector<int> &class_ids,
                                                       std::vector<BoundingBox> &boxes,
                                                       std::vector<rfdetr::media::Mask> &masks) {
    if (output_data_cache_.size() != 3) {
        throw std::runtime_error("Expected 3 output tensors for segmentation, got " +
                                 std::to_string(output_data_cache_.size()));
    }

    // Get bounding boxes data
    const auto &dets_data = output_data_cache_[0];
    const auto &dets_shape = output_shapes_cache_[0];

    // Get labels data
    const auto &labels_data = output_data_cache_[1];
    const auto &labels_shape = output_shapes_cache_[1];

    // Get masks data
    const auto &masks_data = output_data_cache_[2];
    const auto &masks_shape = output_shapes_cache_[2];

    const auto num_queries = static_cast<int>(dets_shape[1]);
    const auto num_classes = static_cast<int>(labels_shape[2]);
    const auto mask_h = static_cast<size_t>(masks_shape[2]);
    const auto mask_w = static_cast<size_t>(masks_shape[3]);

    // Same flattened query/class ranking the detection path uses — see
    // postprocess_outputs() — so a query whose mask covers two classes yields
    // both, and ties resolve deterministically.
    const int background_slot = rfdetr::processing::resolve_background_slot(config_.background_class_id, num_classes);
    const auto num_foreground =
        static_cast<size_t>(rfdetr::processing::foreground_class_count(num_classes, background_slot));

    rfdetr::processing::build_foreground_scores(labels_data, num_queries, num_classes, background_slot, score_grid_);
    const auto ranked =
        rfdetr::processing::select_topk_multiclass(score_grid_, static_cast<size_t>(config_.max_detections));

    for (const size_t flat : ranked) {
        const float score = score_grid_[flat];
        if (!(score > config_.threshold)) {
            continue;
        }

        const size_t detection_idx = flat / num_foreground;
        const auto class_id = static_cast<int>(flat % num_foreground);

        if (static_cast<size_t>(class_id) >= coco_labels_.size()) {
            continue;
        }

        // Get bounding box (in cxcywh format, normalized)
        const auto res = static_cast<float>(config_.resolution);
        const size_t det_offset = detection_idx * static_cast<size_t>(dets_shape[2]);
        const float cx = dets_data[det_offset + 0] * res;
        const float cy = dets_data[det_offset + 1] * res;
        const float w = dets_data[det_offset + 2] * res;
        const float h = dets_data[det_offset + 3] * res;

        auto xyxy = rfdetr::processing::cxcywh_to_xyxy(cx, cy, w, h);
        auto scaled = rfdetr::processing::scale_box(xyxy, scale_w, scale_h);
        auto clamped = rfdetr::processing::clamp_box(scaled, static_cast<float>(orig_w), static_cast<float>(orig_h));

        BoundingBox box{clamped.x_min, clamped.y_min, clamped.x_max, clamped.y_max};

        const size_t mask_offset = detection_idx * mask_h * mask_w;
        auto binary_mask = rfdetr::media::resize_threshold_mask(
            std::span<const float>(masks_data.data() + mask_offset, mask_h * mask_w), static_cast<int>(mask_w),
            static_cast<int>(mask_h), orig_w, orig_h, config_.mask_threshold);

        scores.push_back(score);
        class_ids.push_back(class_id);
        boxes.push_back(box);
        masks.push_back(binary_mask);
    }
}

void RFDETRInference::draw_detections(rfdetr::media::Image &image, std::span<const BoundingBox> boxes,
                                      std::span<const int> class_ids, std::span<const float> scores) {
    (void)scores;
    if (boxes.size() != class_ids.size() || boxes.size() != scores.size()) {
        throw std::runtime_error("Mismatch in sizes of boxes, class_ids, and scores");
    }
    rfdetr::media::draw_detections(image, boxes, class_ids);
}

void RFDETRInference::draw_segmentation_masks(rfdetr::media::Image &image, std::span<const BoundingBox> boxes,
                                              std::span<const int> class_ids, std::span<const float> scores,
                                              std::span<const rfdetr::media::Mask> masks) {
    (void)scores;
    if (boxes.size() != class_ids.size() || boxes.size() != scores.size() || boxes.size() != masks.size()) {
        throw std::runtime_error("Mismatch in sizes of boxes, class_ids, scores, and masks");
    }
    rfdetr::media::draw_segmentation_masks(image, boxes, class_ids, masks);
}

std::string RFDETRInference::get_label_name(int class_id) const {
    const auto idx = static_cast<size_t>(class_id);
    if (idx < coco_labels_.size()) {
        return coco_labels_[idx];
    }
    return "unknown";
}

void RFDETRInference::postprocess_keypoint_outputs(float scale_w, float scale_h, int orig_h, int orig_w,
                                                   std::vector<float> &scores, std::vector<int> &class_ids,
                                                   std::vector<BoundingBox> &boxes,
                                                   std::vector<std::vector<KeypointResult>> &keypoints) {
    if (output_data_cache_.size() < 3) {
        throw std::runtime_error("Expected at least 3 output tensors for keypoint, got " +
                                 std::to_string(output_data_cache_.size()));
    }

    const auto &dets_data = output_data_cache_[0];
    const auto &dets_shape = output_shapes_cache_[0];

    const auto &labels_data = output_data_cache_[1];
    const auto &labels_shape = output_shapes_cache_[1];

    const auto &kp_data = output_data_cache_[2];
    const auto &kp_shape = output_shapes_cache_[2];

    const auto num_queries = static_cast<size_t>(dets_shape[1]);
    const auto num_classes = static_cast<size_t>(labels_shape[2]);

    const KeypointLayout layout = resolve_keypoint_layout(kp_shape, config_.keypoint_counts);
    if (layout.query_stride != 0 && num_queries > kp_data.size() / layout.query_stride) {
        throw std::runtime_error("Keypoint tensor data is shorter than its declared shape");
    }

    const float res = static_cast<float>(config_.resolution);

    // Keypoint labels share the detection path's class layout and its flattened
    // query/class ranking (see postprocess_outputs()). The shipped keypoint
    // checkpoints are background-first — logit 0 is background, logit 1 the first
    // real class (COCO person for the preview model) — which is what
    // `Config::background_class_id`'s default 0 and `keypoint_counts`' leading 0
    // both encode; upstream calls the same layout `background_class_id=0`.
    const int background_slot =
        rfdetr::processing::resolve_background_slot(config_.background_class_id, static_cast<int>(num_classes));
    const auto num_foreground =
        static_cast<size_t>(rfdetr::processing::foreground_class_count(static_cast<int>(num_classes), background_slot));

    rfdetr::processing::build_foreground_scores(labels_data, static_cast<int>(num_queries),
                                                static_cast<int>(num_classes), background_slot, score_grid_);
    const auto ranked =
        rfdetr::processing::select_topk_multiclass(score_grid_, static_cast<size_t>(config_.max_detections));

    for (const size_t flat : ranked) {
        const float best_score = score_grid_[flat];
        const size_t q = flat / num_foreground;
        const auto class_id = static_cast<int>(flat % num_foreground);
        if (static_cast<size_t>(class_id) >= coco_labels_.size()) {
            continue;
        }
        // kp_counts / kp_map are indexed by exported logit slot, not by label index.
        const int best_class_idx = rfdetr::processing::slot_for_foreground_column(class_id, background_slot);

        // Score from normalized raw precision parameters, never pixel covariance.
        // Classes outside the keypoint schema retain their object score upstream.
        float final_score = best_score;
        if (best_class_idx >= 0 && static_cast<size_t>(best_class_idx) < layout.class_map.size()) {
            const auto [count, offset] = layout.class_map[static_cast<size_t>(best_class_idx)];
            const auto raw_keypoints =
                std::span<const float>(kp_data).subspan(q * layout.query_stride + offset, count * kKeypointChannels);
            final_score =
                rfdetr::processing::fuse_keypoint_score(best_score, raw_keypoints, config_.keypoint_uncertainty_alpha);
        }
        if (!(final_score > config_.threshold)) {
            continue;
        }

        const size_t det_offset = q * static_cast<size_t>(dets_shape[2]);

        // Decode bbox
        const float cx = dets_data[det_offset + 0] * res;
        const float cy = dets_data[det_offset + 1] * res;
        const float w = dets_data[det_offset + 2] * res;
        const float h = dets_data[det_offset + 3] * res;

        auto xyxy = rfdetr::processing::cxcywh_to_xyxy(cx, cy, w, h);
        auto scaled = rfdetr::processing::scale_box(xyxy, scale_w, scale_h);
        auto clamped = rfdetr::processing::clamp_box(scaled, static_cast<float>(orig_w), static_cast<float>(orig_h));

        BoundingBox box{clamped.x_min, clamped.y_min, clamped.x_max, clamped.y_max};

        std::vector<KeypointResult> kp_results =
            decode_query_keypoints(kp_data, q, layout, best_class_idx, orig_w, orig_h);

        scores.push_back(final_score);
        class_ids.push_back(class_id);
        boxes.push_back(box);
        keypoints.push_back(std::move(kp_results));
    }
}

void RFDETRInference::draw_keypoints(rfdetr::media::Image &image, std::span<const BoundingBox> boxes,
                                     std::span<const int> class_ids, std::span<const float> scores,
                                     std::span<const std::vector<KeypointResult>> keypoints) {
    (void)scores;
    if (boxes.size() != class_ids.size() || boxes.size() != scores.size() || boxes.size() != keypoints.size()) {
        throw std::runtime_error("Mismatch in sizes of boxes, class_ids, scores, and keypoints");
    }
    rfdetr::media::draw_keypoints(image, boxes, class_ids, keypoints, config_.skeleton, config_.keypoint_color);
}

std::optional<std::filesystem::path> RFDETRInference::save_output_image(const rfdetr::media::Image &image,
                                                                        const std::filesystem::path &output_path) {
    if (rfdetr::media::save_image(image, output_path)) {
        return output_path;
    }
    return std::nullopt;
}

// --- GPU pipeline -----------------------------------------------------------

bool RFDETRInference::gpu_preprocess_active() const noexcept {
#if defined(USE_CUDA_PREPROCESS) || defined(USE_DALI)
    return config_.gpu_preprocess && backend_->supports_device_io() && rfdetr::gpu::device_available();
#else
    return false;
#endif
}

bool RFDETRInference::gpu_postprocess_active() const noexcept {
#ifdef USE_CUDA_POSTPROCESS
    return config_.gpu_postprocess && backend_->supports_device_io() && rfdetr::gpu::device_available();
#else
    return false;
#endif
}

#if defined(USE_CUDA_POSTPROCESS) || defined(USE_CUDA_PREPROCESS) || defined(USE_DALI)

void RFDETRInference::ensure_gpu_ready() {
    if (!gpu_) {
        gpu_ = std::make_unique<GpuState>();
    }
    if (gpu_->ready) {
        return;
    }
    if (!backend_->supports_device_io()) {
        throw std::runtime_error("The GPU pipeline requires a backend with device I/O (build with -DUSE_TENSORRT=ON)");
    }
    if (!rfdetr::gpu::device_available()) {
        throw std::runtime_error("The GPU pipeline was requested but no CUDA device is available");
    }

#ifdef USE_CUDA_PREPROCESS
    if (config_.gpu_preprocess) {
        std::cout << "GPU preprocessing: CUDA (nvJPEG for JPEG, stb + upload otherwise)\n";
    }
#elif defined(USE_DALI)
    if (config_.gpu_preprocess) {
        const auto pipeline =
            config_.dali_pipeline_dir / ("preprocess_encoded_" + std::to_string(config_.resolution) + ".dali");
        if (!std::filesystem::exists(pipeline)) {
            throw std::runtime_error("Serialized DALI pipeline not found: " + pipeline.string() +
                                     "\nGenerate it with: ./scripts/generate_dali_pipelines.sh " +
                                     std::to_string(config_.resolution));
        }
        gpu_->dali_encoded = std::make_unique<rfdetr::gpu::DaliPreprocessor>(
            pipeline, rfdetr::gpu::DaliPreprocessor::Source::EncodedImage, config_.gpu_device_id);
        std::cout << "GPU preprocessing: DALI (" << pipeline.filename().string() << ")" << std::endl;
    }
#endif

    gpu_->ready = true;
}

#ifdef USE_CUDA_PREPROCESS
void RFDETRInference::preprocess_device_frame(int height, int width) {
    // Writes straight into the TensorRT input binding on the backend's stream, so
    // the enqueue that follows sees the tensor without a synchronisation.
    rfdetr::gpu::preprocess_bgr_device(static_cast<const std::uint8_t *>(gpu_->frame_device.get()), height, width,
                                       backend_->get_input_device_ptr(), config_.resolution, config_.means,
                                       config_.stds, backend_->device_stream());
    backend_->run_inference_device(backend_->get_input_device_ptr(), input_shape_);
}
#endif

void RFDETRInference::run_gpu_image(const std::filesystem::path &image_path, int &orig_h, int &orig_w) {
#ifdef USE_CUDA_PREPROCESS
    ensure_gpu_ready();
    if (!config_.gpu_preprocess) {
        throw std::runtime_error("run_gpu_image called without GPU preprocessing enabled");
    }
    // Only still images decode JPEG, so a video run never creates the nvJPEG state.
    if (!gpu_->jpeg_decoder) {
        gpu_->jpeg_decoder = std::make_unique<rfdetr::gpu::JpegDecoder>();
    }

    std::ifstream file(image_path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open image: " + image_path.string());
    }
    const auto size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    gpu_->encoded_bytes.resize(size);
    if (!file.read(reinterpret_cast<char *>(gpu_->encoded_bytes.data()), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Failed to read image bytes: " + image_path.string());
    }

    auto *const stream = backend_->device_stream();

    // The header decides, not the extension: a JPEG nvJPEG can turn into BGR is
    // decoded on the device, so only the compressed bytes cross the bus. The
    // image size comes from the same header read.
    //
    // nvJPEG cannot apply an EXIF orientation tag, so an oriented still takes the
    // host fallback below; it decodes and turns upright before the single upload.
    // This mirrors rfdetr's predict(), which never leaves a tagged photo encoded
    // for the GPU.
    if (rfdetr::media::read_exif_orientation(gpu_->encoded_bytes) == 1 &&
        gpu_->jpeg_decoder->probe(gpu_->encoded_bytes)) {
        const auto decoded = gpu_->jpeg_decoder->decode(gpu_->encoded_bytes, gpu_->frame_device, stream);
        orig_h = decoded.height;
        orig_w = decoded.width;
    } else {
        // Everything else (PNG, BMP, CMYK JPEG, ...) decodes on the host exactly as
        // the CPU path does and is uploaded once; the kernel then runs as for video.
        const auto image = rfdetr::media::load_image(image_path);
        if (image.empty()) {
            throw std::runtime_error("Failed to read image: " + image_path.string());
        }
        orig_h = image.height;
        orig_w = image.width;
        gpu_->frame_device.reserve(image.bytes());
        rfdetr::gpu::copy_h2d(gpu_->frame_device.get(), image.data(), image.bytes(), stream);
        // `image` is pageable host memory and goes out of scope here; a pageable
        // cudaMemcpyAsync has staged it before returning, so that is safe.
    }

    preprocess_device_frame(orig_h, orig_w);
#elif defined(USE_DALI)
    ensure_gpu_ready();
    if (!gpu_->dali_encoded) {
        throw std::runtime_error("run_gpu_image called without GPU preprocessing enabled");
    }

    // The original size still comes from the host: DALI could report it as a
    // second output, but the caller needs it before the box decode anyway and
    // reading the header is cheaper than a device round trip.
    const auto probe = rfdetr::media::load_image(image_path);
    if (probe.empty()) {
        throw std::runtime_error("Failed to read image: " + image_path.string());
    }
    orig_h = probe.height;
    orig_w = probe.width;

    std::ifstream file(image_path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open image: " + image_path.string());
    }
    const auto size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    gpu_->encoded_bytes.resize(size);
    if (!file.read(reinterpret_cast<char *>(gpu_->encoded_bytes.data()), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Failed to read image bytes: " + image_path.string());
    }

    // DALI's encoded pipeline cannot apply an EXIF orientation tag. The still is already
    // decoded upright by load_image() above, so hand it to the frame pipeline instead of
    // the compressed bytes. rfdetr's predict() takes the same host decode for tagged photos.
    if (rfdetr::media::read_exif_orientation(gpu_->encoded_bytes) != 1) {
        run_gpu_frame(probe);
        return;
    }

    const auto res = static_cast<size_t>(config_.resolution);
    const size_t tensor_bytes = 3 * res * res * sizeof(float);
    void *const input_binding = backend_->get_input_device_ptr();
    auto *const stream = backend_->device_stream();

    // DALI writes straight into the TensorRT input binding, so nothing but the
    // compressed bytes crosses the bus.
    gpu_->dali_encoded->process_encoded(gpu_->encoded_bytes, input_binding, tensor_bytes, stream);
    backend_->run_inference_device(input_binding, input_shape_);
#else
    (void)image_path;
    orig_h = 0;
    orig_w = 0;
    throw std::runtime_error("Built without GPU preprocessing (-DUSE_CUDA_PREPROCESS=ON or -DUSE_DALI=ON)");
#endif
}

void RFDETRInference::run_gpu_frame(const rfdetr::media::Image &bgr_frame) {
#ifdef USE_CUDA_PREPROCESS
    ensure_gpu_ready();
    if (!config_.gpu_preprocess) {
        throw std::runtime_error("run_gpu_frame called without GPU preprocessing enabled");
    }
    if (bgr_frame.empty()) {
        throw std::runtime_error("run_gpu_frame received an empty frame");
    }

    // One H2D of the interleaved BGR bytes; everything after that stays on the
    // device. The buffer is grow-only, so steady-state frames never allocate.
    gpu_->frame_device.reserve(bgr_frame.bytes());
    rfdetr::gpu::copy_h2d(gpu_->frame_device.get(), bgr_frame.data(), bgr_frame.bytes(), backend_->device_stream());
    preprocess_device_frame(bgr_frame.height, bgr_frame.width);
#elif defined(USE_DALI)
    ensure_gpu_ready();
    if (bgr_frame.empty()) {
        throw std::runtime_error("run_gpu_frame received an empty frame");
    }

    // The `frame` pipeline variant is only needed by the video path, so it is
    // created on first use rather than in ensure_gpu_ready().
    if (!gpu_->dali_frame) {
        const auto pipeline =
            config_.dali_pipeline_dir / ("preprocess_frame_" + std::to_string(config_.resolution) + ".dali");
        if (!std::filesystem::exists(pipeline)) {
            throw std::runtime_error("Serialized DALI pipeline not found: " + pipeline.string() +
                                     "\nGenerate it with: ./scripts/generate_dali_pipelines.sh " +
                                     std::to_string(config_.resolution));
        }
        gpu_->dali_frame = std::make_unique<rfdetr::gpu::DaliPreprocessor>(
            pipeline, rfdetr::gpu::DaliPreprocessor::Source::BgrFrame, config_.gpu_device_id);
    }

    auto *const stream = backend_->device_stream();

    // One H2D of the interleaved BGR bytes; everything after that stays on the
    // device. The buffer is grow-only, so steady-state frames never allocate.
    gpu_->frame_device.reserve(bgr_frame.bytes());
    rfdetr::gpu::copy_h2d(gpu_->frame_device.get(), bgr_frame.data(), bgr_frame.bytes(), stream);

    const auto res = static_cast<size_t>(config_.resolution);
    const size_t tensor_bytes = 3 * res * res * sizeof(float);
    void *const input_binding = backend_->get_input_device_ptr();

    gpu_->dali_frame->process_frame(gpu_->frame_device.get(), bgr_frame.height, bgr_frame.width, input_binding,
                                    tensor_bytes, stream);
    backend_->run_inference_device(input_binding, input_shape_);
#else
    (void)bgr_frame;
    throw std::runtime_error("Built without GPU preprocessing (-DUSE_CUDA_PREPROCESS=ON or -DUSE_DALI=ON)");
#endif
}

void RFDETRInference::fetch_device_outputs() {
    // Device inference leaves the outputs on the GPU; the CPU postprocessors read
    // output_data_cache_, so copy them across and mirror run_inference()'s cache
    // layout exactly.
    //
    // The copies must come from the device pointers, NOT from get_output_data():
    // that reads the backend's host output buffers, which only the host-side
    // run_inference() ever fills. Reading them after a device-side inference
    // yields zeros — which look like a model that detected nothing rather than
    // like a bug.
    const size_t num_outputs = backend_->get_output_count();
    auto *const stream = backend_->device_stream();

    output_data_cache_.clear();
    output_shapes_cache_.clear();

    for (size_t i = 0; i < num_outputs; ++i) {
        auto shape = backend_->get_output_shape(i);
        const size_t size = std::accumulate(shape.begin(), shape.end(), size_t{1},
                                            [](size_t acc, int64_t dim) { return acc * static_cast<size_t>(dim); });

        std::vector<float> data(size);
        rfdetr::gpu::copy_d2h(data.data(), backend_->get_output_device_ptr(i), size * sizeof(float), stream);
        output_data_cache_.push_back(std::move(data));
        output_shapes_cache_.push_back(std::move(shape));
    }

    // One synchronisation for all of the copies above.
    backend_->synchronize_device();
}

void RFDETRInference::postprocess_segmentation_outputs_gpu(float scale_w, float scale_h, int orig_h, int orig_w,
                                                           std::vector<float> &scores, std::vector<int> &class_ids,
                                                           std::vector<BoundingBox> &boxes,
                                                           std::vector<rfdetr::media::Mask> &masks) {
#ifdef USE_CUDA_POSTPROCESS
    ensure_gpu_ready();

    if (backend_->get_output_count() < 3) {
        throw std::runtime_error("Expected 3 output tensors for segmentation, got " +
                                 std::to_string(backend_->get_output_count()));
    }

    const auto dets_shape = backend_->get_output_shape(0);
    const auto labels_shape = backend_->get_output_shape(1);
    const auto masks_shape = backend_->get_output_shape(2);
    if (dets_shape.size() < 3 || labels_shape.size() < 3 || masks_shape.size() < 4) {
        throw std::runtime_error("Segmentation output tensors have unexpected ranks");
    }

    if (!gpu_->seg_postprocessor) {
        rfdetr::gpu::SegPostprocessParams params;
        // Shapes come from the engine, never from constants, so one build serves
        // every resolution / query count / mask size.
        params.num_queries = static_cast<int>(dets_shape[1]);
        params.num_classes = static_cast<int>(labels_shape[2]);
        params.dets_stride = static_cast<int>(dets_shape[2]);
        params.mask_h = static_cast<int>(masks_shape[2]);
        params.mask_w = static_cast<int>(masks_shape[3]);
        params.resolution = config_.resolution;
        params.threshold = config_.threshold;
        params.mask_threshold = config_.mask_threshold;
        params.max_detections = config_.max_detections;
        params.num_labels = static_cast<int>(coco_labels_.size());
        params.background_slot =
            rfdetr::processing::resolve_background_slot(config_.background_class_id, params.num_classes);
        params.orig_w = orig_w;
        params.orig_h = orig_h;
        params.scale_w = scale_w;
        params.scale_h = scale_h;
        gpu_->seg_postprocessor = std::make_unique<rfdetr::gpu::SegPostprocessor>(params, backend_->device_stream());
    }
    gpu_->seg_postprocessor->set_frame_geometry(orig_w, orig_h, scale_w, scale_h);

    gpu_->seg_postprocessor->run(backend_->get_output_device_ptr(0), backend_->get_output_device_ptr(1),
                                 backend_->get_output_device_ptr(2), gpu_->seg_result);

    const auto count = static_cast<size_t>(gpu_->seg_result.count);
    scores.reserve(scores.size() + count);
    class_ids.reserve(class_ids.size() + count);
    boxes.reserve(boxes.size() + count);
    masks.reserve(masks.size() + count);

    for (size_t i = 0; i < count; ++i) {
        scores.push_back(gpu_->seg_result.scores[i]);
        class_ids.push_back(static_cast<int>(gpu_->seg_result.class_ids[i]));
        boxes.push_back(gpu_->seg_result.boxes[i]);

        // Unpack one full-frame mask out of the packed byte range.
        const int64_t begin = gpu_->seg_result.mask_offsets[i];
        const int64_t end = gpu_->seg_result.mask_offsets[i + 1];
        rfdetr::media::Mask mask;
        mask.width = orig_w;
        mask.height = orig_h;
        mask.data.assign(gpu_->seg_result.mask_data.begin() + static_cast<ptrdiff_t>(begin),
                         gpu_->seg_result.mask_data.begin() + static_cast<ptrdiff_t>(end));
        masks.push_back(std::move(mask));
    }
#else
    (void)scale_w;
    (void)scale_h;
    (void)orig_h;
    (void)orig_w;
    scores.clear();
    class_ids.clear();
    boxes.clear();
    masks.clear();
    throw std::runtime_error("Built without CUDA postprocessing (-DUSE_CUDA_POSTPROCESS=ON)");
#endif
}

#endif // USE_CUDA_POSTPROCESS || USE_CUDA_PREPROCESS || USE_DALI
