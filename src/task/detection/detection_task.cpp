/**
 * @file detection_task.cpp
 * @brief YOLOv8 目标检测任务实现（基于 CPU 后端）。
 *
 * 支持 [1, 4+num_classes, num_boxes] 和 [1, num_boxes, 4+num_classes] 两种输出格式。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/detection/detection.h"
#include "common/image_utils.h"
#include "common/io_utils.h"
#include "common/tensor_utils.h"
#include <opencv2/dnn.hpp>
#include <chrono>

namespace edgex {

class DetectionTask : public TaskBase {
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
        return true;
    }

    TaskType Type() const override { return TaskType::kDetection; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        if (input.empty()) return false;
        auto t0 = std::chrono::high_resolution_clock::now();

        // Preprocess: letterbox + normalize + blob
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

        TensorBuffer output_tensor;
        if (!engine_->GetOutput(0, output_tensor)) return false;

        cv::Mat output;
        if (!TensorBufferToMat(output_tensor, output)) return false;
        PostProcessYOLOv8(output, input.cols, input.rows, lb, result);

        auto t1 = std::chrono::high_resolution_clock::now();
        if (result) {
            result->latency_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        }
        return true;
    }

private:
    void PostProcessYOLOv8(const cv::Mat& output, int orig_w, int orig_h,
                           const LetterboxInfo& lb,
                           std::shared_ptr<BaseResult>& result);

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    int input_w_ = 640;
    int input_h_ = 640;
    float score_threshold_ = 0.5f;
    float nms_threshold_ = 0.45f;
    int max_results_ = -1;
};

void DetectionTask::PostProcessYOLOv8(const cv::Mat& output,
                                       int orig_w, int orig_h,
                                       const LetterboxInfo& lb,
                                       std::shared_ptr<BaseResult>& result) {
    auto det_result = std::make_shared<DetectionResult>();
    if (output.dims != 3) {
        result = det_result;
        return;
    }

    // Support both [1, 4+num_classes, num_boxes] and [1, num_boxes, 4+num_classes].
    int rows = output.size[1];
    int cols = output.size[2];
    bool channels_first = output.size[1] < output.size[2];
    if (channels_first) {
        rows = output.size[2];
        cols = output.size[1];
    }
    int num_classes = cols - 4;
    if (num_classes <= 0) {
        result = det_result;
        return;
    }

    cv::Mat out_t;
    cv::Mat out_2d = output.reshape(1, {output.size[1], output.size[2]});
    if (channels_first) {
        cv::transpose(out_2d, out_t);  // [num_boxes, 4+num_classes]
    } else {
        out_t = out_2d;
    }

    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    for (int i = 0; i < rows; ++i) {
        const float* row = out_t.ptr<float>(i);
        float cx = row[0], cy = row[1], w = row[2], h = row[3];

        // Find best class
        int best_cls = 0;
        float best_score = row[4];
        for (int c = 1; c < num_classes; ++c) {
            if (row[4 + c] > best_score) {
                best_score = row[4 + c];
                best_cls = c;
            }
        }

        if (best_score < score_threshold_) continue;

        // Convert from letterbox coords to original image coords
        float x1 = (cx - w / 2 - lb.pad_w) / lb.scale;
        float y1 = (cy - h / 2 - lb.pad_h) / lb.scale;
        float bw = w / lb.scale;
        float bh = h / lb.scale;

        // Clip to image bounds
        x1 = std::max(0.0f, std::min(x1, static_cast<float>(orig_w)));
        y1 = std::max(0.0f, std::min(y1, static_cast<float>(orig_h)));
        bw = std::min(bw, static_cast<float>(orig_w) - x1);
        bh = std::min(bh, static_cast<float>(orig_h) - y1);

        boxes.push_back({x1, y1, bw, bh});
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }

    // NMS
    auto keep = NMS(boxes, scores, nms_threshold_);
    if (max_results_ > 0 && static_cast<int>(keep.size()) > max_results_) {
        keep.resize(max_results_);
    }

    for (int idx : keep) {
        DetBox box;
        box.x1 = boxes[idx].x;
        box.y1 = boxes[idx].y;
        box.x2 = boxes[idx].x + boxes[idx].width;
        box.y2 = boxes[idx].y + boxes[idx].height;
        box.score = scores[idx];
        box.class_id = class_ids[idx];
        box.label = (class_ids[idx] < static_cast<int>(labels_.size()))
                        ? labels_[class_ids[idx]] : std::to_string(class_ids[idx]);
        det_result->boxes.push_back(box);
    }

    result = det_result;
}

EDGEX_REGISTER_TASK(TaskType::kDetection, DetectionTask);

}  // namespace edgex
