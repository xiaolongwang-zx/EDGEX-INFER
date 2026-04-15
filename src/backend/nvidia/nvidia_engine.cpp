// Developer: xiaolong.wang
#include "backend/nvidia/nvidia_engine.h"
#include "common/tensor_utils.h"
#include <algorithm>
#include <cctype>
#include <mutex>
#include <opencv2/core/cuda.hpp>

namespace edgex {

namespace {

std::once_flag g_cv_threads_flag;

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

}  // namespace

bool NvidiaEngine::Init(const EngineConfig& config) {
    config_ = config;
    allow_fallback_ = GetBoolOption("allow_fallback", true);

    std::string precision = ToLower(GetStringOption("precision", "fp16"));
    prefer_fp16_ = (precision != "fp32");

    try {
        net_ = cv::dnn::readNet(config.model_path);
        if (config.num_threads > 0) {
            std::call_once(g_cv_threads_flag,
                           [&]() { cv::setNumThreads(config.num_threads); });
        }
        output_names_ = net_.getUnconnectedOutLayersNames();
        if (!ConfigureRuntime()) return false;
        initialized_ = true;
        return true;
    } catch (const cv::Exception&) {
        return false;
    } catch (const std::exception&) {
        return false;
    } catch (...) {
        return false;
    }
}

bool NvidiaEngine::SetInput(int index, const TensorBuffer& tensor) {
    if (index != 0) return false;
    return TensorBufferToMat(tensor, input_blob_);
}

bool NvidiaEngine::Run() {
    if (!initialized_ || input_blob_.empty()) return false;

    if (RunOnce()) return true;

    if (!using_cuda_ || !allow_fallback_) return false;

    try {
        ConfigureCpuFallback();
        return RunOnce();
    } catch (...) {
        return false;
    }
}

bool NvidiaEngine::GetOutput(int index, TensorBuffer& tensor) {
    if (index < 0 || index >= static_cast<int>(outputs_.size())) return false;
    tensor = MatToTensorBuffer(outputs_[index],
                               index < static_cast<int>(output_names_.size())
                                   ? output_names_[index]
                                   : std::string());
    return true;
}

std::vector<TensorInfo> NvidiaEngine::GetInputInfo() const {
    TensorInfo info;
    info.name = "input";
    info.dtype = DataType::kFloat32;
    if (!input_blob_.empty()) {
        info.shape.assign(input_blob_.size.p, input_blob_.size.p + input_blob_.dims);
    }
    return {info};
}

std::vector<TensorInfo> NvidiaEngine::GetOutputInfo() const {
    std::vector<TensorInfo> infos;
    for (size_t i = 0; i < output_names_.size(); ++i) {
        TensorInfo info;
        info.name = output_names_[i];
        info.dtype = DataType::kFloat32;
        if (i < outputs_.size()) {
            for (int d = 0; d < outputs_[i].dims; ++d) {
                info.shape.push_back(outputs_[i].size[d]);
            }
        }
        infos.push_back(info);
    }
    return infos;
}

bool NvidiaEngine::ConfigureRuntime() {
    if (ConfigureCudaRuntime()) return true;
    if (!allow_fallback_) return false;
    ConfigureCpuFallback();
    return true;
}

bool NvidiaEngine::ConfigureCudaRuntime() {
    try {
        int device_count = cv::cuda::getCudaEnabledDeviceCount();
        if (device_count <= 0) {
            return false;
        }

        int device_id = config_.device_id;
        if (device_id < 0 || device_id >= device_count) {
            return false;
        }

        cv::cuda::setDevice(device_id);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net_.setPreferableTarget(prefer_fp16_
                                     ? cv::dnn::DNN_TARGET_CUDA_FP16
                                     : cv::dnn::DNN_TARGET_CUDA);
        using_cuda_ = true;
        return true;
    } catch (const cv::Exception&) {
        return false;
    } catch (...) {
        return false;
    }
}

void NvidiaEngine::ConfigureCpuFallback() {
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    using_cuda_ = false;
}

bool NvidiaEngine::RunOnce() {
    try {
        net_.setInput(input_blob_);
        net_.forward(outputs_, output_names_);
        return true;
    } catch (const cv::Exception&) {
        return false;
    } catch (const std::exception&) {
        return false;
    } catch (...) {
        return false;
    }
}

bool NvidiaEngine::GetBoolOption(const std::string& key, bool default_value) const {
    std::string value = ToLower(GetStringOption(key, default_value ? "true" : "false"));
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string NvidiaEngine::GetStringOption(const std::string& key,
                                          const std::string& default_value) const {
    for (const auto& option : config_.options) {
        if (option.first == key) return option.second;
    }
    return default_value;
}

EDGEX_REGISTER_BACKEND(BackendType::kNvidia, NvidiaEngine);

}  // namespace edgex
