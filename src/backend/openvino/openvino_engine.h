// Developer: xiaolong.wang
#ifndef EDGEX_BACKEND_OPENVINO_ENGINE_H
#define EDGEX_BACKEND_OPENVINO_ENGINE_H

#include "backend/backend.h"
#include <memory>
#include <string>
#include <vector>

typedef struct ov_core ov_core_t;
typedef struct ov_model ov_model_t;
typedef struct ov_compiled_model ov_compiled_model_t;
typedef struct ov_infer_request ov_infer_request_t;

namespace edgex {

/// 基于 OpenVINO C API 的原生后端实现。
/// 运行时库采用动态加载，便于在不同工具链环境中部署。
class OpenVinoEngine : public IEngine {
public:
    /// 构造函数。
    OpenVinoEngine();
    /// 析构函数，释放运行时资源。
    ~OpenVinoEngine() override;

    /// 初始化 OpenVINO 运行时并编译模型。
    bool Init(const EngineConfig& config) override;
    /// 设置输入张量。
    bool SetInput(int index, const TensorBuffer& tensor) override;
    /// 执行一次推理。
    bool Run() override;
    /// 读取输出张量。
    bool GetOutput(int index, TensorBuffer& tensor) override;
    /// 返回输入张量信息。
    std::vector<TensorInfo> GetInputInfo() const override;
    /// 返回输出张量信息。
    std::vector<TensorInfo> GetOutputInfo() const override;

private:
    struct OpenVinoApi;

    /// 配置 OpenVINO 运行时（加载库、创建 core、编译模型）。
    bool ConfigureRuntime();
    /// 加载 OpenVINO 动态库并解析符号。
    bool LoadRuntimeLibrary();
    /// 创建 OpenVINO Core 对象。
    bool CreateCore();
    /// 读取模型文件。
    bool ReadModel();
    /// 在指定设备上编译模型。
    bool CompileModelForDevice(const std::string& device_name);
    /// 查询模型输入输出端口信息。
    bool QueryModelPorts();
    /// 读取推理输出张量。
    bool LoadOutputTensors();

    /// 清理已编译模型和推理请求状态。
    void ResetCompiledState();
    /// 清理全部运行时状态。
    void ResetRuntime();

    /// 将目录加入运行时搜索路径。
    bool AppendDirectoryToSearchPath(const std::string& directory);
    /// 获取运行时库候选搜索目录。
    std::vector<std::string> GetRuntimeSearchDirectories() const;
    /// 规范化设备名称字符串。
    std::string NormalizeDeviceName(const std::string& value) const;

    /// 读取布尔配置项。
    bool GetBoolOption(const std::string& key, bool default_value) const;
    /// 读取字符串配置项。
    std::string GetStringOption(const std::string& key,
                                const std::string& default_value) const;
    /// 组装状态码错误信息。
    std::string FormatStatusMessage(const char* operation, int status) const;

    EngineConfig config_;
    std::unique_ptr<OpenVinoApi> api_;
    void* runtime_library_ = nullptr;
    ov_core_t* core_ = nullptr;
    ov_model_t* model_ = nullptr;
    ov_compiled_model_t* compiled_model_ = nullptr;
    ov_infer_request_t* infer_request_ = nullptr;
    TensorBuffer input_tensor_;
    std::vector<TensorBuffer> output_tensors_;
    std::vector<TensorInfo> input_infos_;
    std::vector<TensorInfo> output_infos_;
    std::string requested_device_;
    std::string active_device_;
    bool initialized_ = false;
    bool allow_fallback_ = true;
    bool using_openvino_ = false;
};

}  // namespace edgex

#endif  // EDGEX_BACKEND_OPENVINO_ENGINE_H
