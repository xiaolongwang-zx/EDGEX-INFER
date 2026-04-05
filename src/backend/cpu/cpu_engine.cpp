#include "backend/cpu/cpu_engine.h"
#include <cstring>

namespace edgex {

bool CpuEngine::Init(const EngineConfig& config) {
    try {
        net_ = cv::dnn::readNet(config.model_path);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        if (config.num_threads > 0) {
            cv::setNumThreads(config.num_threads);
        }
        output_names_ = net_.getUnconnectedOutLayersNames();
        initialized_ = true;
        return true;
    } catch (const cv::Exception&) {
        return false;
    }
}

bool CpuEngine::SetInput(int index, const void* data, size_t size) {
    (void)index; (void)size;
    return true;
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

bool CpuEngine::GetOutput(int index, void* data, size_t size) {
    if (index < 0 || index >= static_cast<int>(outputs_.size())) return false;
    size_t out_size = outputs_[index].total() * outputs_[index].elemSize();
    std::memcpy(data, outputs_[index].data, std::min(size, out_size));
    return true;
}

std::vector<TensorInfo> CpuEngine::GetInputInfo() const {
    return {{"input", DataType::kFloat32, {}}};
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

void CpuEngine::SetInputBlob(const cv::Mat& blob) { input_blob_ = blob; }
const std::vector<cv::Mat>& CpuEngine::GetOutputMats() const { return outputs_; }

EDGEX_REGISTER_BACKEND(BackendType::kCPU, CpuEngine);

}  // namespace edgex
