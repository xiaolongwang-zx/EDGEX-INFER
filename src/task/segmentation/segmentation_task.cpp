/**
 * @file segmentation_task.cpp
 * @brief 语义分割任务实现，支持 [1, num_classes, H, W] 输出格式。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/segmentation/segmentation.h"
#include "common/tensor_utils.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <chrono>

namespace edgex {

class SegmentationTask : public TaskBase {
public:
    bool Init(const TaskConfig& config) override {
        config_ = config;
        engine_ = CreateEngine(config.engine.backend);
        if (!engine_ || !engine_->Init(config.engine)) return false;
        if (config.input_width > 0) input_w_ = config.input_width;
        if (config.input_height > 0) input_h_ = config.input_height;
        return true;
    }

    TaskType Type() const override { return TaskType::kSegmentation; }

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

        auto seg_result = std::make_shared<SegmentationResult>();

        try {
            TensorBuffer output_tensor;
            if (!engine_->GetOutput(0, output_tensor)) return false;

            cv::Mat output;
            if (!TensorBufferToMat(output_tensor, output)) return false;
            PostProcess(output, input.rows, input.cols, seg_result);
        } catch (const cv::Exception&) {
            // Model output shape incompatible with segmentation post-process
            return false;
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        seg_result->latency_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        result = seg_result;
        return true;
    }

private:
    void PostProcess(const cv::Mat& output, int orig_h, int orig_w,
                     std::shared_ptr<SegmentationResult>& result) {
        // output shape: [1, num_classes, H, W]
        if (output.dims != 4) return;
        int num_classes = output.size[1];
        int out_h = output.size[2];
        int out_w = output.size[3];

        result->num_classes = num_classes;

        // Argmax across classes for each pixel
        cv::Mat mask(out_h, out_w, CV_8UC1);
        for (int y = 0; y < out_h; ++y) {
            for (int x = 0; x < out_w; ++x) {
                int best_cls = 0;
                float best_val = -1e9f;
                for (int c = 0; c < num_classes; ++c) {
                    float val = output.ptr<float>(0, c, y)[x];
                    if (val > best_val) {
                        best_val = val;
                        best_cls = c;
                    }
                }
                mask.at<uint8_t>(y, x) = static_cast<uint8_t>(best_cls);
            }
        }

        // Resize mask to original image size
        cv::resize(mask, result->mask, cv::Size(orig_w, orig_h),
                   0, 0, cv::INTER_NEAREST);
    }

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    int input_w_ = 512;
    int input_h_ = 512;
};

EDGEX_REGISTER_TASK(TaskType::kSegmentation, SegmentationTask);

}  // namespace edgex
