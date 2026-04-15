/**
 * @file engine.h
 * @brief 推理引擎抽象接口及相关数据结构定义。
 *
 * 定义了后端类型枚举、张量数据类型、张量元信息、张量缓冲区、
 * 引擎配置以及抽象推理引擎接口 IEngine。所有后端实现均需继承 IEngine。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_CORE_ENGINE_H
#define EDGEX_CORE_ENGINE_H

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace edgex {

/**
 * @brief 支持的硬件后端类型。
 */
enum class BackendType {
    kCPU = 0,       ///< OpenCV DNN CPU 后端
    kQualcomm,      ///< Qualcomm SNPE / QNN
    kHorizon,       ///< 地平线 BPU
    kRockchip,      ///< 瑞芯微 RKNN
    kNvidia,        ///< NVIDIA TensorRT / CUDA
    kBlackSesame,   ///< 黑芝麻 BST NPU
    kOpenVINO,      ///< Intel OpenVINO Runtime
};

/**
 * @brief 张量元素数据类型。
 */
enum class DataType {
    kFloat32 = 0, ///< 32 位浮点
    kFloat16,     ///< 16 位浮点
    kInt8,        ///< 有符号 8 位整数
    kUint8,       ///< 无符号 8 位整数
    kInt32,       ///< 32 位整数
};

/**
 * @brief 张量元信息描述（名称、类型、形状）。
 */
struct TensorInfo {
    std::string      name;  ///< 张量名称
    DataType         dtype; ///< 数据类型
    std::vector<int> shape; ///< 各维度大小
};

/**
 * @brief 计算指定数据类型单个元素的字节数。
 *
 * @param dtype 数据类型枚举值。
 * @return 对应的字节数；未知类型返回 0。
 */
inline size_t DataTypeSize(DataType dtype) {
    switch (dtype) {
    case DataType::kFloat32: return 4;
    case DataType::kFloat16: return 2;
    case DataType::kInt8:    return 1;
    case DataType::kUint8:   return 1;
    case DataType::kInt32:   return 4;
    }
    return 0;
}

/**
 * @brief 计算张量形状对应的元素总数。
 *
 * @param shape 各维度大小列表。
 * @return 所有维度之积；空 shape 返回 1。
 */
inline size_t NumElements(const std::vector<int>& shape) {
    size_t total = 1;
    for (int dim : shape) {
        total *= static_cast<size_t>(dim);
    }
    return total;
}

/**
 * @brief 在任务与引擎边界传递的张量载体。
 *
 * 以字节数组形式持有张量数据，配合 shape 和 dtype 描述内存布局。
 */
struct TensorBuffer {
    std::string      name;                      ///< 张量名称（可为空）
    DataType         dtype = DataType::kFloat32; ///< 数据类型
    std::vector<int> shape;                     ///< 各维度大小
    std::vector<uint8_t> bytes;                 ///< 原始字节数据

    /**
     * @brief 返回当前缓冲区的字节大小。
     * @return bytes.size()。
     */
    size_t ByteSize() const { return bytes.size(); }

    /**
     * @brief 判断缓冲区是否为空。
     * @return bytes 为空时返回 true。
     */
    bool Empty() const { return bytes.empty(); }
};

/**
 * @brief 推理引擎初始化配置。
 */
struct EngineConfig {
    BackendType backend     = BackendType::kCPU; ///< 目标后端类型
    std::string model_path;                      ///< 模型文件路径
    int         num_threads = 1;                 ///< CPU 推理线程数
    int         device_id   = 0;                 ///< 设备编号（GPU/NPU）
    /// 后端专属扩展选项，以键值对形式传递。
    std::vector<std::pair<std::string, std::string>> options;
};

/**
 * @brief 抽象推理引擎接口。
 *
 * 所有后端实现均需继承此接口并实现全部纯虚函数。
 * 单个 IEngine 实例非线程安全，并发推理请使用 Pipeline。
 */
class IEngine {
public:
    /// @brief 虚析构，支持多态释放。
    virtual ~IEngine() = default;

    /**
     * @brief 初始化引擎（加载模型、准备运行时）。
     * @param config 引擎配置。
     * @return 成功返回 true，失败返回 false。
     */
    virtual bool Init(const EngineConfig& config) = 0;

    /**
     * @brief 设置第 index 个输入张量。
     * @param index 输入槽位索引，从 0 开始。
     * @param tensor 输入张量数据。
     * @return 成功返回 true，索引越界或数据非法返回 false。
     */
    virtual bool SetInput(int index, const TensorBuffer& tensor) = 0;

    /**
     * @brief 执行一次同步推理。
     * @return 推理成功返回 true，否则返回 false。
     */
    virtual bool Run() = 0;

    /**
     * @brief 获取第 index 个输出张量。
     * @param index  输出槽位索引，从 0 开始。
     * @param tensor 输出结果写入此缓冲区。
     * @return 成功返回 true，索引越界返回 false。
     */
    virtual bool GetOutput(int index, TensorBuffer& tensor) = 0;

    /**
     * @brief 查询所有输入张量的元信息。
     * @return 输入张量信息列表。
     */
    virtual std::vector<TensorInfo> GetInputInfo() const = 0;

    /**
     * @brief 查询所有输出张量的元信息。
     * @return 输出张量信息列表。
     */
    virtual std::vector<TensorInfo> GetOutputInfo() const = 0;
};

/**
 * @brief 根据后端类型创建引擎实例。
 *
 * 内部通过 BackendRegistry 查找已注册的后端工厂函数。
 * 若对应后端未注册（未链接对应编译单元），返回 nullptr。
 *
 * @param type 目标后端类型。
 * @return 引擎实例的 unique_ptr；未注册时返回 nullptr。
 */
std::unique_ptr<IEngine> CreateEngine(BackendType type);

}  // namespace edgex

#endif  // EDGEX_CORE_ENGINE_H
