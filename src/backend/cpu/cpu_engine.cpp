/**
 * @file cpu_engine.cpp
 * @brief 基于 OpenCV DNN 的 CPU 推理后端实现。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "backend/cpu/cpu_engine.h"
#include "common/tensor_utils.h"
#include <mutex>

namespace edgex {

namespace {
std::once_flag g_cv_threads_flag;
}  // namespace

bool CpuEngine::Init(const EngineConfig& config) {
    try {
        net_ = cv::dnn::readNet(config.model_path);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        if (config.num_threads > 0) {
            std::call_once(g_cv_threads_flag,
                           [&]() { cv::setNumThreads(config.num_threads); });
        }
        output_names_ = net_.getUnconnectedOutLayersNames();
        initialized_ = true;
        return true;
    } catch (const cv::Exception&) {
        return false;
    }
}

bool CpuEngine::SetInput(int index, const TensorBuffer& tensor) {
    if (index != 0) return false;
    return TensorBufferToMat(tensor, input_blob_);
}

bool CpuEngine::Run() {
    if (!initialized_ || input_blob_.empty()) return false;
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

bool CpuEngine::GetOutput(int index, TensorBuffer& tensor) {
    if (index < 0 || index >= static_cast<int>(outputs_.size())) return false;
    tensor = MatToTensorBuffer(outputs_[index],
                               index < static_cast<int>(output_names_.size())
                                   ? output_names_[index]
                                   : std::string());
    return true;
}

std::vector<TensorInfo> CpuEngine::GetInputInfo() const {
    TensorInfo info;
    info.name = "input";
    info.dtype = DataType::kFloat32;
    if (!input_blob_.empty()) {
        info.shape.assign(input_blob_.size.p, input_blob_.size.p + input_blob_.dims);
    }
    return {info};
}

std::vector<TensorInfo> CpuEngine::GetOutputInfo() const {
    std::vector<TensorInfo> infos;
    for (size_t i = 0; i < output_names_.size(); ++i) {
        TensorInfo info;
        info.name = output_names_[i];
        info.dtype = DataType::kFloat32;
        if (i < outputs_.size()) {
            for (int d = 0; d < outputs_[i].dims; ++d)
                info.shape.push_back(outputs_[i].size[d]);
        }
        infos.push_back(info);
    }
    return infos;
}

EDGEX_REGISTER_BACKEND(BackendType::kCPU, CpuEngine);

}  // namespace edgex
