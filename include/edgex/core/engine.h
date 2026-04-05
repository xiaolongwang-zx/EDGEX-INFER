#ifndef EDGEX_CORE_ENGINE_H
#define EDGEX_CORE_ENGINE_H

#include <memory>
#include <string>
#include <vector>

namespace edgex {

/// Supported hardware backends
enum class BackendType {
    kCPU = 0,
    kQualcomm,    // SNPE / QNN
    kHorizon,     // BPU (Horizon Robotics)
    kRockchip,    // RKNN
    kNvidia,      // TensorRT / CUDA
    kBlackSesame, // BST NPU
};

/// Tensor data type
enum class DataType {
    kFloat32 = 0,
    kFloat16,
    kInt8,
    kUint8,
    kInt32,
};

/// Tensor descriptor
struct TensorInfo {
    std::string name;
    DataType dtype;
    std::vector<int> shape;
};

/// Engine configuration
struct EngineConfig {
    BackendType backend = BackendType::kCPU;
    std::string model_path;
    int num_threads = 1;
    int device_id = 0;
    // Backend-specific options as key-value pairs
    std::vector<std::pair<std::string, std::string>> options;
};

/// Abstract inference engine interface
class IEngine {
public:
    virtual ~IEngine() = default;

    virtual bool Init(const EngineConfig& config) = 0;
    virtual bool SetInput(int index, const void* data, size_t size) = 0;
    virtual bool Run() = 0;
    virtual bool GetOutput(int index, void* data, size_t size) = 0;

    virtual std::vector<TensorInfo> GetInputInfo() const = 0;
    virtual std::vector<TensorInfo> GetOutputInfo() const = 0;
};

/// Factory: create engine by backend type
std::unique_ptr<IEngine> CreateEngine(BackendType type);

}  // namespace edgex

#endif  // EDGEX_CORE_ENGINE_H
