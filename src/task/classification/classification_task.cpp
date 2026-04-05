#include "core/task.h"
#include "core/task_registry.h"
#include "task/classification/classification.h"
#include "common/image_utils.h"
#include "backend/cpu/cpu_engine.h"
#include <opencv2/dnn.hpp>
#include <chrono>
#include <fstream>
#include <numeric>
#include <algorithm>

namespace edgex {

class ClassificationTask : public ITask {
public:
    bool Init(const TaskConfig& config) override {
        config_ = config;
        engine_ = CreateEngine(config.engine.backend);
        if (!engine_ || !engine_->Init(config.engine)) return false;

        if (!config.config_file.empty()) {
            LoadLabels(config.config_file);
        }
        return true;
    }

    TaskType Type() const override { return TaskType::kClassification; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        auto t0 = std::chrono::high_resolution_clock::now();

        cv::Mat rgb;
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);

        cv::Mat blob = cv::dnn::blobFromImage(rgb, 1.0 / 255.0,
                                               cv::Size(input_w_, input_h_),
                                               cv::Scalar(), false, false);

        auto* cpu_engine = dynamic_cast<CpuEngine*>(engine_.get());
        if (cpu_engine) {
            cpu_engine->SetInputBlob(blob);
        } else {
            engine_->SetInput(0, blob.data, blob.total() * blob.elemSize());
        }

        if (!engine_->Run()) return false;

        auto cls_result = std::make_shared<ClassificationResult>();

        try {
            if (cpu_engine) {
                const auto& outs = cpu_engine->GetOutputMats();
                if (outs.empty()) return false;
                PostProcess(outs[0], cls_result);
            }
        } catch (const cv::Exception&) {
            // Model output shape incompatible with classification post-process
            result = cls_result;
            return true;
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        cls_result->latency_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        result = cls_result;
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
    void PostProcess(const cv::Mat& output,
                     std::shared_ptr<ClassificationResult>& result) {
        // output shape: [1, num_classes]
        cv::Mat flat = output.reshape(1, 1);
        int num_classes = flat.cols;

        // Softmax
        cv::Mat exp_mat;
        cv::exp(flat, exp_mat);
        float sum = static_cast<float>(cv::sum(exp_mat)[0]);
        exp_mat /= sum;

        // Collect all classes with scores
        std::vector<ClassInfo> all_classes(num_classes);
        for (int i = 0; i < num_classes; ++i) {
            all_classes[i].class_id = i;
            all_classes[i].score = exp_mat.at<float>(0, i);
            all_classes[i].label = (i < static_cast<int>(labels_.size()))
                                      ? labels_[i] : std::to_string(i);
        }

        // Sort by score descending
        std::sort(all_classes.begin(), all_classes.end(),
                  [](const ClassInfo& a, const ClassInfo& b) {
                      return a.score > b.score;
                  });

        // Keep top-k
        int top_k = std::min(max_results_, num_classes);
        result->classes.assign(all_classes.begin(), all_classes.begin() + top_k);
    }

    void LoadLabels(const std::string& path) {
        std::ifstream ifs(path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) labels_.push_back(line);
        }
    }

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    int input_w_ = 224;
    int input_h_ = 224;
    int max_results_ = 5;
};

EDGEX_REGISTER_TASK(TaskType::kClassification, ClassificationTask);

}  // namespace edgex
