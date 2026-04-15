/**
 * @file task.h
 * @brief 任务抽象接口及相关数据结构定义。
 *
 * 定义了任务类型枚举、结果基类、任务配置、抽象任务接口 ITask
 * 以及提供默认批处理实现的 TaskBase。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_CORE_TASK_H
#define EDGEX_CORE_TASK_H

#include <system_reminder>
#include <string>
#include <utility>
#include <vector>
#include <opencv2/core.hpp>
#include "core/engine.h"

namespace edgex {

/**
 * @brief 框架支持的算法任务类型。
 */
enum class TaskType {
    kClassification,      ///< 图像分类
    kDetection,           ///< 目标检测
    kSegmentation,        ///< 语义分割
    kInstanceSegmentation,///< 实例分割
    kTracking,            ///< 多目标跟踪
    kOCR,                 ///< 光学字符识别
    kFoundationModel,     ///< 基础模型（SAM / DINO / VGGT）
    kLLM,                 ///< 大语言模型 / 视觉语言模型
};

/**
 * @brief 任务结果基类。
 *
 * 所有具体结果类型均应继承此基类，以便通过 shared_ptr<BaseResult> 统一传递。
 */
struct BaseResult {
    /// @brief 虚析构，支持多态释放。
    virtual ~BaseResult() = default;
    float latency_ms = 0.0f; ///< 单次处理耗时（毫秒）
};

/**
 * @brief 任务初始化配置。
 */
struct TaskConfig {
    TaskType    type;                    ///< 任务类型
    EngineConfig engine;                 ///< 推理引擎配置
    std::string labels_path;            ///< 类别标签文件路径（可为空）
    int         input_width  = 0;       ///< 模型输入宽度（0 表示使用任务默认值）
    int         input_height = 0;       ///< 模型输入高度（0 表示使用任务默认值）
    int         max_results  = -1;      ///< 最大输出结果数（-1 表示不限制）
    float       score_threshold = -1.0f;///< 置信度阈值（-1 表示使用任务默认值）
    float       nms_threshold   = -1.0f;///< NMS IoU 阈值（-1 表示使用任务默认值）
    /// 任务专属扩展选项，以键值对形式传递。
    std::vector<std::pair<std::string, std::string>> options;
};

/**
 * @brief 抽象任务接口，所有算法任务均继承此接口。
 *
 * @note 单个 ITask 实例非线程安全，不可并发调用。
 *       多线程场景请使用 Pipeline，它会自动管理任务实例池。
 */
class ITask {
public:
    /// @brief 虚析构，支持多态释放。
    virtual ~ITask() = default;

    /**
     * @brief 初始化任务实例（加载模型、解析配置）。
     * @param config 任务配置。
     * @return 成功返回 true，失败返回 false。
     */
    virtual bool Init(const TaskConfig& config) = 0;

    /**
     * @brief 返回当前任务类型。
     * @return TaskType 枚举值。
     */
    virtual TaskType Type() const = 0;

    /**
     * @brief 处理单帧输入并输出结果。
     * @param input  输入图像（BGR 格式，非空）。
     * @param result 输出结果，通过 shared_ptr<BaseResult> 返回具体子类。
     * @return 成功返回 true，输入非法或推理失败返回 false。
     */
    virtual bool Process(const cv::Mat& input,
                         std::shared_ptr<BaseResult>& result) = 0;

    /**
     * @brief 批量处理输入帧并输出结果列表。
     * @param inputs  输入图像列表。
     * @param results 输出结果列表，与 inputs 一一对应。
     * @return 全部成功返回 true，任意帧失败立即返回 false。
     */
    virtual bool ProcessBatch(const std::vector<cv::Mat>& inputs,
                              std::vector<std::shared_ptr<BaseResult>>& results) = 0;
};

/**
 * @brief 任务基类，提供默认的批处理实现。
 *
 * 默认实现为逐帧调用 Process()，子类可按需覆盖以实现真正的批推理。
 */
class TaskBase : public ITask {
public:
    /**
     * @brief 默认批处理：逐帧调用 Process()。
     * @param inputs  输入图像列表。
     * @param results 输出结果列表，与 inputs 一一对应。
     * @return 全部成功返回 true，任意帧失败立即返回 false。
     */
    bool ProcessBatch(const std::vector<cv::Mat>& inputs,
                      std::vector<std::shared_ptr<BaseResult>>& results) override {
        results.resize(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (!Process(inputs[i], results[i])) return false;
        }
        return true;
    }
};

/**
 * @brief 根据任务类型创建任务实例。
 *
 * 内部通过 TaskRegistry 查找已注册的任务工厂函数。
 * 若对应任务类型未注册（未链接对应编译单元），返回 nullptr。
 *
 * @param type 目标任务类型。
 * @return 任务实例的 unique_ptr；未注册时返回 nullptr。
 */
std::unique_ptr<ITask> CreateTask(TaskType type);

}  // namespace edgex

#endif  // EDGEX_CORE_TASK_H
