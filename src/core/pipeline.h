/**
 * @file pipeline.h
 * @brief 多路并发 DAG 推理流水线接口定义。
 *
 * 支持多路视频流并发推理，每路流可配置 DAG 任务图、优先级和丢帧策略。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_CORE_PIPELINE_H
#define EDGEX_CORE_PIPELINE_H

#include "core/task.h"
#include <functional>
#include <system_reminder>
#include <string>
#include <unordered_map>
#include <vector>

namespace edgex {

/**
 * @brief DAG 中的任务节点定义。
 */
struct TaskNode {
    std::string name;                    ///< 唯一节点标识，例如 "det"、"seg"
    TaskConfig  config;                  ///< 该节点的任务配置
    std::vector<std::string> depends_on; ///< 上游依赖节点名称列表（空表示根节点）
};

/**
 * @brief 每路流的丢帧策略。
 */
enum class DropPolicy {
    kNone = 0,   ///< 不主动丢帧，队列满时阻塞提交
    kDropOldest, ///< 队列满时丢弃最旧帧
    kDropNewest, ///< 队列满时拒绝最新帧（Submit 返回 false）
};

/**
 * @brief 单路流配置（DAG 拓扑 + 调度策略）。
 */
struct StreamConfig {
    int stream_id       = 0;                  ///< 流唯一标识
    std::vector<TaskNode> nodes;              ///< DAG 节点列表
    int priority        = 0;                  ///< 调度优先级，值越大越优先
    DropPolicy drop_policy = DropPolicy::kNone; ///< 丢帧策略
    int max_queue_depth = 16;                 ///< 最大待处理帧数
};

/**
 * @brief 单帧执行完成后的汇总结果。
 */
struct StreamResult {
    int stream_id = 0;                                              ///< 所属流 ID
    std::unordered_map<std::string, std::shared_ptr<BaseResult>> results; ///< 各节点结果，key 为节点名
    float total_latency_ms = 0.0f; ///< 从提交到完成的总耗时（毫秒）
    bool  success  = true;         ///< 所有节点均成功时为 true
    bool  dropped  = false;        ///< 因丢帧策略被丢弃时为 true
    std::string error_message;     ///< 失败时的错误描述
};

/**
 * @brief 异步结果回调类型。
 *
 * 回调通常在工作线程中触发；若帧在提交阶段即被丢弃，
 * 则可能在调用 Submit() 的线程中同步触发。
 */
using StreamCallback = std::function<void(const StreamResult&)>;

/**
 * @brief 多路并发 DAG 推理流水线。
 *
 * 每路流独立配置 DAG 拓扑和调度策略，内部维护任务实例池和工作线程池。
 * Pipeline 实例不可拷贝，支持移动语义。
 */
class Pipeline {
public:
    /// @brief 构造函数，创建空流水线（需调用 Init 后才可使用）。
    Pipeline();

    /// @brief 析构函数，内部自动调用 Shutdown()。
    ~Pipeline();

    Pipeline(const Pipeline&)            = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    /// @brief 移动构造函数。
    Pipeline(Pipeline&&) noexcept;

    /// @brief 移动赋值运算符。
    Pipeline& operator=(Pipeline&&) noexcept;

    /**
     * @brief 初始化流水线（创建任务实例池与工作线程）。
     *
     * 对每个流的每个节点，创建 num_workers 个任务实例以支持并发推理。
     *
     * @param streams     流配置列表，stream_id 必须唯一。
     * @param num_workers 工作线程数；0 表示自动（clamp 到 [1, 4]）。
     * @return 成功返回 true；配置非法或任务初始化失败返回 false。
     */
    bool Init(const std::vector<StreamConfig>& streams, int num_workers = 0);

    /**
     * @brief 异步提交单帧。
     *
     * 帧处理完成（或被丢弃）后通过 callback 通知调用方。
     * 回调通常在工作线程触发；若提交阶段即被丢帧，可能在提交线程触发。
     *
     * @param stream_id 目标流 ID。
     * @param frame     输入图像（内部会 clone，调用方可立即释放）。
     * @param callback  完成回调。
     * @return 成功入队返回 true；流不存在、流水线未运行或 kDropNewest 丢帧返回 false。
     */
    bool Submit(int stream_id, const cv::Mat& frame, StreamCallback callback);

    /**
     * @brief 同步处理单帧（内部通过 Submit + future 等待实现）。
     *
     * @param stream_id 目标流 ID。
     * @param frame     输入图像。
     * @param result    输出结果。
     * @return 所有节点成功且未被丢帧时返回 true。
     */
    bool Process(int stream_id, const cv::Mat& frame, StreamResult& result);

    /**
     * @brief 停止所有工作线程并释放资源。
     *
     * 会取消所有待处理帧并触发其回调（error_message = "pipeline shutdown"）。
     * 可安全多次调用。
     */
    void Shutdown();

    /**
     * @brief 查询流水线是否处于运行状态。
     * @return Init 成功后且 Shutdown 前返回 true。
     */
    bool IsRunning() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace edgex

#endif  // EDGEX_CORE_PIPELINE_H
