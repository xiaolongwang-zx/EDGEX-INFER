#include "core/task.h"
#include "core/task_registry.h"
#include "task/detection/detection.h"
#include "common/image_utils.h"
#include "backend/cpu/cpu_engine.h"
#include <opencv2/dnn.hpp>
#include <chrono>
#include <fstream>
#include <numeric>

namespace edgex {

class DetectionTask : public ITask {
public:
    bool Init(const TaskConfig& config) override {
        config_ = config;
        engine_ = CreateEngine(config.engine.backend);
        if (!engine_ || !engine_->Init(config.engine)) return false;

        // Load labels if config file is provided
        if (!config.config_file.empty()) {
            LoadLabels(config.config_file);
        }
        return true;
    }

    TaskType Type() const override { return TaskType::kDetection; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        auto t0 = std::chrono::high_resolution_clock::now();

        // Preprocess: letterbox + normalize + blob
        cv::Mat rgb;
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);

        cv::Mat letterboxed;
        auto lb = Letterbox(rgb, letterboxed, input_w_, input_h_);

        cv::Mat blob = cv::dnn::blobFromImage(letterboxed, 1.0 / 255.0,
                                               cv::Size(input_w_, input_h_),
                                               cv::Scalar(), false, false);

        // Set input and run
        auto* cpu_engine = dynamic_cast<CpuEngine*>(engine_.get());
        if (cpu_engine) {
            cpu_engine->SetInputBlob(blob);
        } else {
            engine_->SetInput(0, blob.data, blob.total() * blob.elemSize());
        }

        if (!engine_->Run()) return false;

        // Get output
        auto out_info = engine_->GetOutputInfo();
        std::vector<float> output_data;

        if (cpu_engine) {
            const auto& outs = cpu_engine->GetOutputMats();
            if (outs.empty()) return false;
            // YOLOv8 output: [1, num_classes+4, num_boxes] or [1, num_boxes, num_classes+4]
            PostProcessYOLOv8(outs[0], input.cols, input.rows, lb, result);
        } else {
            // Generic path
            if (out_info.empty()) return false;
            int total = 1;
            for (int s : out_info[0].shape) total *= s;
            output_data.resize(total);
            engine_->GetOutput(0, output_data.data(), total * sizeof(float));
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        if (result) {
            result->latency_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        }
        return true;
    }

    bool ProcessBatch(const std::vector<cv::Mat>& inputs,
                      std::vector<std::shared_ptr<BaseResult>>& results) override {
        results.resize(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (!Process(inputs[i], results[i])) return false;
        }
        return true;
    }

private:
    void PostProcessYOLOv8(const cv::Mat& output, int orig_w, int orig_h,
                           const LetterboxInfo& lb,
                           std::shared_ptr<BaseResult>& result);
    void LoadLabels(const std::string& path);

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    int input_w_ = 640;
    int input_h_ = 640;
    float nms_threshold_ = 0.45f;
};

void DetectionTask::PostProcessYOLOv8(const cv::Mat& output,
                                       int orig_w, int orig_h,
                                       const LetterboxInfo& lb,
                                       std::shared_ptr<BaseResult>& result) {
    auto det_result = std::make_shared<DetectionResult>();

    // YOLOv8 output shape: [1, 4+num_classes, num_boxes]
    // Transpose to [num_boxes, 4+num_classes]
    int rows = output.size[2];  // num_boxes
    int cols = output.size[1];  // 4 + num_classes
    int num_classes = cols - 4;

    cv::Mat out_t;
    cv::Mat out_2d = output.reshape(1, {cols, rows});
    cv::transpose(out_2d, out_t);  // [num_boxes, 4+num_classes]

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

        if (best_score < config_.conf_threshold) continue;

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

void DetectionTask::LoadLabels(const std::string& path) {
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) labels_.push_back(line);
    }
}

EDGEX_REGISTER_TASK(TaskType::kDetection, DetectionTask);

}  // namespace edgex
