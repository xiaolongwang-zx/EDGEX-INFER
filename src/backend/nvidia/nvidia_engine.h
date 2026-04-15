// Developer: xiaolong.wang
#ifndef EDGEX_BACKEND_NVIDIA_ENGINE_H
#define EDGEX_BACKEND_NVIDIA_ENGINE_H

#include "backend/backend.h"
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

namespace edgex {

/// NVIDIA 后端基线实现。
/// 当前实现基于 OpenCV DNN CUDA，可在 CUDA 不可用时回退到 CPU。
class NvidiaEngine : public IEngine {
public:
    /// 初始化 NVIDIA 后端并加载模型。
    bool Init(const EngineConfig& config) override;
    /// 设置输入张量。
    bool SetInput(int index, const TensorBuffer& tensor) override;
    /// 执行一次推理（必要时自动回退）。
    bool Run() override;
    /// 读取输出张量。
    bool GetOutput(int index, TensorBuffer& tensor) override;
    /// 返回输入张量信息。
    std::vector<TensorInfo> GetInputInfo() const override;
    /// 返回输出张量信息。
    std::vector<TensorInfo> GetOutputInfo() const override;

private:
    /// 配置运行时（CUDA 或 CPU 回退）。
    bool ConfigureRuntime();
    /// 尝试启用 CUDA 推理环境。
    bool ConfigureCudaRuntime();
    /// 配置 CPU 回退路径。
    void ConfigureCpuFallback();
    /// 执行一次前向推理。
    bool RunOnce();
    /// 读取布尔类型配置项。
    bool GetBoolOption(const std::string& key, bool default_value) const;
    /// 读取字符串类型配置项。
    std::string GetStringOption(const std::string& key,
                                const std::string& default_value) const;

    EngineConfig config_;
    cv::dnn::Net net_;
    cv::Mat input_blob_;
    std::vector<cv::Mat> outputs_;
    std::vector<std::string> output_names_;
    bool initialized_ = false;
    bool allow_fallback_ = true;
    bool using_cuda_ = false;
    bool prefer_fp16_ = true;
};

}  // namespace edgex

#endif  // EDGEX_BACKEND_NVIDIA_ENGINE_H
