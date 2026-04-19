/**
 * @file instance_segmentation_task.cpp
 * @brief YOLOv8 instance segmentation task implementation.
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/segmentation/segmentation.h"
#include "common/image_utils.h"
#include "common/io_utils.h"
#include "common/tensor_utils.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace edgex {

namespace {

struct InstanceCandidate {
    cv::Rect2f box;
    float score = 0.0f;
    int class_id = 0;
    std::vector<float> coeffs;
};

float Sigmoid(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    float z = std::exp(x);
    return z / (1.0f + z);
}

float Read4D(const cv::Mat& tensor, int c, int y, int x) {
    return tensor.ptr<float>(0, c, y)[x];
}

bool ToInt(const std::string& value, int& out) {
    try {
        size_t pos = 0;
        int parsed = std::stoi(value, &pos);
        if (pos != value.size()) return false;
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ToFloat(const std::string& value, float& out) {
    try {
        size_t pos = 0;
        float parsed = std::stof(value, &pos);
        if (pos != value.size()) return false;
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

cv::Rect2f ClipBox(float x1, float y1, float x2, float y2,
                   int image_w, int image_h) {
    x1 = std::max(0.0f, std::min(x1, static_cast<float>(image_w)));
    y1 = std::max(0.0f, std::min(y1, static_cast<float>(image_h)));
    x2 = std::max(0.0f, std::min(x2, static_cast<float>(image_w)));
    y2 = std::max(0.0f, std::min(y2, static_cast<float>(image_h)));
    return {x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1)};
}

}  // namespace

class InstanceSegmentationTask : public TaskBase {
public:
    bool Init(const TaskConfig& config) override {
        config_ = config;
        engine_ = CreateEngine(config.engine.backend);
        if (!engine_ || !engine_->Init(config.engine)) return false;

        if (!config.labels_path.empty()) {
            labels_ = LoadLabels(config.labels_path);
        }
        if (config.input_width > 0) input_w_ = config.input_width;
        if (config.input_height > 0) input_h_ = config.input_height;
        if (config.nms_threshold >= 0.0f) nms_threshold_ = config.nms_threshold;
        if (config.max_results > 0) max_results_ = config.max_results;
        if (config.score_threshold >= 0.0f) score_threshold_ = config.score_threshold;

        for (const auto& opt : config.options) {
            if (opt.first == "mask_threshold") {
                ToFloat(opt.second, mask_threshold_);
            } else if (opt.first == "reg_bins") {
                ToInt(opt.second, reg_bins_);
            } else if (opt.first == "num_classes") {
                ToInt(opt.second, num_classes_);
            }
        }
        return true;
    }

    TaskType Type() const override { return TaskType::kInstanceSegmentation; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        if (input.empty()) return false;
        auto t0 = std::chrono::high_resolution_clock::now();

        cv::Mat rgb;
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);

        cv::Mat letterboxed;
        auto lb = Letterbox(rgb, letterboxed, input_w_, input_h_);

        cv::Mat blob = cv::dnn::blobFromImage(letterboxed, 1.0 / 255.0,
                                               cv::Size(input_w_, input_h_),
                                               cv::Scalar(), false, false);

        TensorBuffer input_tensor = MatToTensorBuffer(blob, "input");
        if (!engine_->SetInput(0, input_tensor)) return false;
        if (!engine_->Run()) return false;

        std::vector<cv::Mat> outputs;
        for (int i = 0;; ++i) {
            TensorBuffer output_tensor;
            if (!engine_->GetOutput(i, output_tensor)) break;
            cv::Mat output;
            if (!TensorBufferToMat(output_tensor, output)) return false;
            outputs.push_back(output);
        }
        if (outputs.empty()) return false;

        auto inst_result = std::make_shared<InstanceSegResult>();
        bool ok = PostProcess(outputs, input.cols, input.rows, lb, *inst_result);
        if (!ok) return false;

        auto t1 = std::chrono::high_resolution_clock::now();
        inst_result->latency_ms =
            std::chrono::duration<float, std::milli>(t1 - t0).count();
        result = inst_result;
        return true;
    }

private:
    bool PostProcess(const std::vector<cv::Mat>& outputs, int orig_w, int orig_h,
                     const LetterboxInfo& lb, InstanceSegResult& result) const {
        int proto_index = FindProtoOutput(outputs);
        if (proto_index < 0) return false;

        std::vector<InstanceCandidate> candidates;
        if (!DecodeStandardYOLOv8Seg(outputs, proto_index, orig_w, orig_h, lb,
                                     candidates)) {
            if (!DecodeRawYOLOv8Seg(outputs, proto_index, orig_w, orig_h, lb,
                                    candidates)) {
                return false;
            }
        }

        EmitInstances(candidates, outputs[proto_index], orig_w, orig_h, lb, result);
        return true;
    }

    int FindProtoOutput(const std::vector<cv::Mat>& outputs) const {
        int best_index = -1;
        int best_area = 0;
        for (int i = 0; i < static_cast<int>(outputs.size()); ++i) {
            const auto& out = outputs[i];
            if (out.dims != 4 || out.size[0] != 1) continue;
            int channels = out.size[1];
            int h = out.size[2];
            int w = out.size[3];
            if (channels <= 0 || channels > 64 || h <= 0 || w <= 0) continue;

            int area = h * w;
            if (area > best_area) {
                best_area = area;
                best_index = i;
            }
        }
        return best_index;
    }

    bool DecodeStandardYOLOv8Seg(const std::vector<cv::Mat>& outputs,
                                 int proto_index,
                                 int orig_w, int orig_h,
                                 const LetterboxInfo& lb,
                                 std::vector<InstanceCandidate>& candidates) const {
        const cv::Mat& proto = outputs[proto_index];
        int mask_channels = proto.size[1];

        int pred_index = -1;
        for (int i = 0; i < static_cast<int>(outputs.size()); ++i) {
            if (i == proto_index) continue;
            const auto& out = outputs[i];
            if (out.dims != 3 || out.size[0] != 1) continue;
            int cols = std::min(out.size[1], out.size[2]);
            if (cols >= 4 + mask_channels + 1) {
                pred_index = i;
                break;
            }
        }
        if (pred_index < 0) return false;

        const auto& output = outputs[pred_index];
        bool channels_first = output.size[1] < output.size[2];
        int rows = channels_first ? output.size[2] : output.size[1];
        int cols = channels_first ? output.size[1] : output.size[2];
        int num_classes = num_classes_ > 0 ? num_classes_ : cols - 4 - mask_channels;
        if (num_classes <= 0 || cols < 4 + num_classes + mask_channels) return false;

        cv::Mat out_2d = output.reshape(1, {output.size[1], output.size[2]});
        cv::Mat out_rows;
        if (channels_first) {
            cv::transpose(out_2d, out_rows);
        } else {
            out_rows = out_2d;
        }

        for (int i = 0; i < rows; ++i) {
            const float* row = out_rows.ptr<float>(i);
            int best_cls = 0;
            float best_score = row[4];
            for (int c = 1; c < num_classes; ++c) {
                float score = row[4 + c];
                if (score > best_score) {
                    best_score = score;
                    best_cls = c;
                }
            }
            if (best_score < score_threshold_) continue;

            float cx = row[0], cy = row[1], w = row[2], h = row[3];
            auto box = ClipBox((cx - w / 2.0f - lb.pad_w) / lb.scale,
                               (cy - h / 2.0f - lb.pad_h) / lb.scale,
                               (cx + w / 2.0f - lb.pad_w) / lb.scale,
                               (cy + h / 2.0f - lb.pad_h) / lb.scale,
                               orig_w, orig_h);
            if (box.width <= 1.0f || box.height <= 1.0f) continue;

            InstanceCandidate cand;
            cand.box = box;
            cand.score = best_score;
            cand.class_id = best_cls;
            cand.coeffs.assign(row + 4 + num_classes,
                               row + 4 + num_classes + mask_channels);
            candidates.push_back(std::move(cand));
        }
        return true;
    }

    bool DecodeRawYOLOv8Seg(const std::vector<cv::Mat>& outputs,
                            int proto_index,
                            int orig_w, int orig_h,
                            const LetterboxInfo& lb,
                            std::vector<InstanceCandidate>& candidates) const {
        const cv::Mat& proto = outputs[proto_index];
        int mask_channels = proto.size[1];
        bool decoded_any_head = false;

        for (const auto& det_head : outputs) {
            if (det_head.dims != 4 || det_head.size[0] != 1) continue;
            int det_channels = det_head.size[1];
            int feature_h = det_head.size[2];
            int feature_w = det_head.size[3];
            int inferred_classes = det_channels - reg_bins_ * 4;
            int num_classes = num_classes_ > 0 ? num_classes_ : inferred_classes;
            if (num_classes <= 0 || det_channels < reg_bins_ * 4 + num_classes) {
                continue;
            }

            const cv::Mat* mask_head = FindMaskHead(outputs, proto_index,
                                                    mask_channels, feature_h,
                                                    feature_w);
            if (!mask_head) continue;
            decoded_any_head = true;

            float stride_x = static_cast<float>(input_w_) / feature_w;
            float stride_y = static_cast<float>(input_h_) / feature_h;

            for (int y = 0; y < feature_h; ++y) {
                for (int x = 0; x < feature_w; ++x) {
                    int best_cls = 0;
                    float best_score = Sigmoid(Read4D(det_head, reg_bins_ * 4, y, x));
                    for (int c = 1; c < num_classes; ++c) {
                        float score = Sigmoid(Read4D(det_head, reg_bins_ * 4 + c, y, x));
                        if (score > best_score) {
                            best_score = score;
                            best_cls = c;
                        }
                    }
                    if (best_score < score_threshold_) continue;

                    float left = DflDistance(det_head, 0, y, x);
                    float top = DflDistance(det_head, 1, y, x);
                    float right = DflDistance(det_head, 2, y, x);
                    float bottom = DflDistance(det_head, 3, y, x);

                    float anchor_x = static_cast<float>(x) + 0.5f;
                    float anchor_y = static_cast<float>(y) + 0.5f;
                    auto box = ClipBox(((anchor_x - left) * stride_x - lb.pad_w) / lb.scale,
                                       ((anchor_y - top) * stride_y - lb.pad_h) / lb.scale,
                                       ((anchor_x + right) * stride_x - lb.pad_w) / lb.scale,
                                       ((anchor_y + bottom) * stride_y - lb.pad_h) / lb.scale,
                                       orig_w, orig_h);
                    if (box.width <= 1.0f || box.height <= 1.0f) continue;

                    InstanceCandidate cand;
                    cand.box = box;
                    cand.score = best_score;
                    cand.class_id = best_cls;
                    cand.coeffs.resize(mask_channels);
                    for (int c = 0; c < mask_channels; ++c) {
                        cand.coeffs[c] = Read4D(*mask_head, c, y, x);
                    }
                    candidates.push_back(std::move(cand));
                }
            }
        }
        return decoded_any_head;
    }

    const cv::Mat* FindMaskHead(const std::vector<cv::Mat>& outputs,
                                int proto_index, int mask_channels,
                                int feature_h, int feature_w) const {
        for (int i = 0; i < static_cast<int>(outputs.size()); ++i) {
            if (i == proto_index) continue;
            const auto& out = outputs[i];
            if (out.dims == 4 && out.size[0] == 1 &&
                out.size[1] == mask_channels &&
                out.size[2] == feature_h &&
                out.size[3] == feature_w) {
                return &out;
            }
        }
        return nullptr;
    }

    float DflDistance(const cv::Mat& det_head, int side, int y, int x) const {
        int start_c = side * reg_bins_;
        float max_val = -std::numeric_limits<float>::infinity();
        for (int b = 0; b < reg_bins_; ++b) {
            max_val = std::max(max_val, Read4D(det_head, start_c + b, y, x));
        }

        float denom = 0.0f;
        float numer = 0.0f;
        for (int b = 0; b < reg_bins_; ++b) {
            float e = std::exp(Read4D(det_head, start_c + b, y, x) - max_val);
            denom += e;
            numer += static_cast<float>(b) * e;
        }
        return denom > 0.0f ? numer / denom : 0.0f;
    }

    void EmitInstances(const std::vector<InstanceCandidate>& candidates,
                       const cv::Mat& proto, int orig_w, int orig_h,
                       const LetterboxInfo& lb,
                       InstanceSegResult& result) const {
        std::vector<cv::Rect2f> boxes;
        std::vector<float> scores;
        boxes.reserve(candidates.size());
        scores.reserve(candidates.size());
        for (const auto& cand : candidates) {
            boxes.push_back(cand.box);
            scores.push_back(cand.score);
        }

        auto keep = NMS(boxes, scores, nms_threshold_);
        if (max_results_ > 0 && static_cast<int>(keep.size()) > max_results_) {
            keep.resize(max_results_);
        }

        result.instances.reserve(keep.size());
        int instance_id = 0;
        for (int idx : keep) {
            const auto& cand = candidates[idx];
            InstanceInfo info;
            info.instance_id = instance_id++;
            info.class_id = cand.class_id;
            info.score = cand.score;
            info.label = cand.class_id < static_cast<int>(labels_.size())
                             ? labels_[cand.class_id]
                             : std::to_string(cand.class_id);
            info.mask = BuildMask(proto, cand.coeffs, lb, orig_w, orig_h, cand.box);
            result.instances.push_back(std::move(info));
        }
    }

    cv::Mat BuildMask(const cv::Mat& proto, const std::vector<float>& coeffs,
                      const LetterboxInfo& lb, int orig_w, int orig_h,
                      const cv::Rect2f& box) const {
        int channels = proto.size[1];
        int proto_h = proto.size[2];
        int proto_w = proto.size[3];
        int used_channels = std::min(channels, static_cast<int>(coeffs.size()));

        cv::Mat mask_proto(proto_h, proto_w, CV_32F, cv::Scalar(0));
        for (int y = 0; y < proto_h; ++y) {
            float* dst = mask_proto.ptr<float>(y);
            for (int x = 0; x < proto_w; ++x) {
                float sum = 0.0f;
                for (int c = 0; c < used_channels; ++c) {
                    sum += coeffs[c] * Read4D(proto, c, y, x);
                }
                dst[x] = Sigmoid(sum);
            }
        }

        cv::Mat mask_input;
        cv::resize(mask_proto, mask_input, cv::Size(input_w_, input_h_),
                   0, 0, cv::INTER_LINEAR);

        int valid_w = static_cast<int>(orig_w * lb.scale);
        int valid_h = static_cast<int>(orig_h * lb.scale);
        valid_w = std::max(1, std::min(valid_w, input_w_ - lb.pad_w));
        valid_h = std::max(1, std::min(valid_h, input_h_ - lb.pad_h));
        cv::Rect valid_roi(lb.pad_w, lb.pad_h, valid_w, valid_h);
        valid_roi &= cv::Rect(0, 0, input_w_, input_h_);
        if (valid_roi.empty()) return cv::Mat::zeros(orig_h, orig_w, CV_8UC1);

        cv::Mat mask_valid = mask_input(valid_roi).clone();
        cv::Mat mask_orig;
        cv::resize(mask_valid, mask_orig, cv::Size(orig_w, orig_h),
                   0, 0, cv::INTER_LINEAR);

        cv::Mat binary_float;
        cv::threshold(mask_orig, binary_float, mask_threshold_, 255.0,
                      cv::THRESH_BINARY);

        cv::Mat binary;
        binary_float.convertTo(binary, CV_8UC1);

        int x1 = std::max(0, static_cast<int>(std::floor(box.x)));
        int y1 = std::max(0, static_cast<int>(std::floor(box.y)));
        int x2 = std::min(orig_w, static_cast<int>(std::ceil(box.x + box.width)));
        int y2 = std::min(orig_h, static_cast<int>(std::ceil(box.y + box.height)));

        cv::Mat cropped = cv::Mat::zeros(orig_h, orig_w, CV_8UC1);
        if (x2 > x1 && y2 > y1) {
            cv::Rect roi(x1, y1, x2 - x1, y2 - y1);
            binary(roi).copyTo(cropped(roi));
        }
        return cropped;
    }

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    int input_w_ = 640;
    int input_h_ = 640;
    float score_threshold_ = 0.25f;
    float nms_threshold_ = 0.45f;
    float mask_threshold_ = 0.5f;
    int max_results_ = -1;
    int reg_bins_ = 16;
    int num_classes_ = -1;
};

EDGEX_REGISTER_TASK(TaskType::kInstanceSegmentation, InstanceSegmentationTask);

}  // namespace edgex
