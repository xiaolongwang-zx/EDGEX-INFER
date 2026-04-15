/**
 * @file llm.h
 * @brief 大语言模型（LLM）/ 视觉语言模型（VLM）抽象接口定义。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_TASK_LLM_H
#define EDGEX_TASK_LLM_H

#include "core/task.h"
#include <functional>
#include <string>
#include <vector>

namespace edgex {

/**
 * @brief 对话消息结构。
 */
struct ChatMessage {
    std::string role;        ///< 角色："system"、"user" 或 "assistant"
    std::string content;     ///< 文本内容
    std::string image_path;  ///< 可选图像路径（VLM 使用）
};

/**
 * @brief LLM/VLM 初始化配置。
 */
struct LLMConfig {
    EngineConfig engine;                ///< 推理引擎配置
    std::string  tokenizer_path;        ///< 分词器文件路径
    int          max_new_tokens = 512;  ///< 最大生成 token 数
    float        temperature    = 0.7f; ///< 采样温度
    float        top_p          = 0.9f; ///< Top-p 核采样概率
};

/**
 * @brief LLM/VLM 推理结果。
 */
struct LLMResult : public BaseResult {
    std::string text;               ///< 生成的完整文本
    int         prompt_tokens     = 0; ///< 输入 prompt 的 token 数
    int         completion_tokens = 0; ///< 生成的 token 数
};

/**
 * @brief LLM 流式输出回调类型。
 *
 * 每生成一个 token 调用一次；is_end 为 true 时表示生成结束。
 *
 * @note 与 pipeline.h 中的 StreamCallback 区分，避免同命名空间冲突。
 */
using LLMStreamCallback = std::function<void(const std::string& token, bool is_end)>;

/**
 * @brief LLM/VLM 抽象接口。
 */
class ILLMTask {
public:
    /// @brief 虚析构，支持多态释放。
    virtual ~ILLMTask() = default;

    /**
     * @brief 初始化 LLM/VLM 任务。
     * @param config LLM 配置。
     * @return 成功返回 true，失败返回 false。
     */
    virtual bool Init(const LLMConfig& config) = 0;

    /**
     * @brief 同步对话推理。
     * @param messages 对话历史列表。
     * @param result   输出结果。
     * @return 成功返回 true，失败返回 false。
     */
    virtual bool Chat(const std::vector<ChatMessage>& messages,
                      LLMResult& result) = 0;

    /**
     * @brief 流式对话推理，逐 token 回调。
     * @param messages 对话历史列表。
     * @param callback 每生成一个 token 调用一次的回调函数。
     * @return 成功返回 true，失败返回 false。
     */
    virtual bool ChatStream(const std::vector<ChatMessage>& messages,
                            LLMStreamCallback callback) = 0;
};

}  // namespace edgex

#endif  // EDGEX_TASK_LLM_H
