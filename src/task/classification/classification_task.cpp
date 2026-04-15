/**
 * @file classification_task.cpp
 * @brief 图像分类任务实现，输出经 Softmax 归一化的 Top-K 结果。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/classification/classification.h"
#include "common/io_utils.h"
#include "common/tensor_utils.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <chrono>
#include <algorithm>

namespace edgex {

class ClassificationTask : public TaskBase {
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
        if (config.max_results > 0) max_results_ = config.max_results;
        if (config.score_threshold >= 0.0f) score_threshold_ = config.score_threshold;
        else score_threshold_ = 0.0f;
        return true;
    }

    TaskType Type() const override { return TaskType::kClassification; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        if (input.empty()) return false;
        auto t0 = std::chrono::high_resolution_clock::now();

        cv::Mat rgb;
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);

        cv::Mat blob = cv::dnn::blobFromImage(rgb, 1.0 / 255.0,
                                               cv::Size(input_w_, input_h_),
                                               cv::Scalar(), false, false);

        TensorBuffer input_tensor = MatToTensorBuffer(blob, "input");
        if (!engine_->SetInput(0, input_tensor)) return false;
        if (!engine_->Run()) return false;

        auto cls_result = std::make_shared<ClassificationResult>();

        try {
            TensorBuffer output_tensor;
            if (!engine_->GetOutput(0, output_tensor)) return false;

            cv::Mat output;
            if (!TensorBufferToMat(output_tensor, output)) return false;
            PostProcess(output, cls_result);
        } catch (const cv::Exception&) {
            // Model output shape incompatible with classification post-process
            return false;
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        cls_result->latency_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        result = cls_result;
        return true;
    }

private:
    void PostProcess(const cv::Mat& output,
                     std::shared_ptr<ClassificationResult>& result) {
        // output shape: [1, num_classes]
        cv::Mat flat = output.reshape(1, 1);
        int num_classes = flat.cols;
        if (num_classes <= 0) return;

        // Numerically stable softmax
        double max_logit = 0.0;
        cv::minMaxLoc(flat, nullptr, &max_logit);
        cv::Mat shifted = flat - max_logit;
        cv::Mat exp_mat;
        cv::exp(shifted, exp_mat);
        float sum = static_cast<float>(cv::sum(exp_mat)[0]);
        if (sum <= 0.0f) return;
        exp_mat /= sum;

        // Collect all classes with scores
        std::vector<ClassInfo> all_classes;
        all_classes.reserve(num_classes);
        for (int i = 0; i < num_classes; ++i) {
            float score = exp_mat.at<float>(0, i);
            if (score < score_threshold_) continue;

            ClassInfo info;
            info.class_id = i;
            info.score = score;
            info.label = (i < static_cast<int>(labels_.size()))
                             ? labels_[i] : std::to_string(i);
            all_classes.push_back(std::move(info));
        }

        // Sort by score descending
        std::sort(all_classes.begin(), all_classes.end(),
                  [](const ClassInfo& a, const ClassInfo& b) {
                      return a.score > b.score;
                  });

        // Keep top-k
        int top_k = std::min(max_results_, static_cast<int>(all_classes.size()));
        result->classes.assign(all_classes.begin(), all_classes.begin() + top_k);
    }

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    int input_w_ = 224;
    int input_h_ = 224;
    int max_results_ = 5;
    float score_threshold_ = 0.0f;
};

EDGEX_REGISTER_TASK(TaskType::kClassification, ClassificationTask);

}  // namespace edgex
