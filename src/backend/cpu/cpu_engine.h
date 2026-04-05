#ifndef EDGEX_BACKEND_CPU_ENGINE_H
#define EDGEX_BACKEND_CPU_ENGINE_H

#include "backend/backend.h"
#include <opencv2/dnn.hpp>
#include <opencv2/core.hpp>

namespace edgex {

/// CPU backend implementation using OpenCV DNN
class CpuEngine : public IEngine {
public:
    bool Init(const EngineConfig& config) override;
    bool SetInput(int index, const void* data, size_t size) override;
    bool Run() override;
    bool GetOutput(int index, void* data, size_t size) override;
    std::vector<TensorInfo> GetInputInfo() const override;
    std::vector<TensorInfo> GetOutputInfo() const override;

    // Extended API for direct cv::Mat access
    void SetInputBlob(const cv::Mat& blob);
    const std::vector<cv::Mat>& GetOutputMats() const;

private:
    cv::dnn::Net net_;
    cv::Mat input_blob_;
    std::vector<cv::Mat> outputs_;
    std::vector<std::string> output_names_;
    bool initialized_ = false;
};

}  // namespace edgex

#endif  // EDGEX_BACKEND_CPU_ENGINE_H
