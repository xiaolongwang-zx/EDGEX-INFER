#ifndef EDGEX_TASK_LLM_H
#define EDGEX_TASK_LLM_H

#include "edgex/core/task.h"
#include <functional>
#include <string>
#include <vector>

namespace edgex {

struct ChatMessage {
    std::string role;     // "system", "user", "assistant"
    std::string content;
    std::string image_path;  // optional, for VLM
};

struct LLMConfig {
    EngineConfig engine;
    std::string tokenizer_path;
    int max_new_tokens = 512;
    float temperature = 0.7f;
    float top_p = 0.9f;
};

struct LLMResult : public BaseResult {
    std::string text;
    int prompt_tokens;
    int completion_tokens;
};

/// Streaming callback: called for each generated token
using StreamCallback = std::function<void(const std::string& token, bool is_end)>;

/// Abstract LLM/VLM interface
class ILLMTask {
public:
    virtual ~ILLMTask() = default;

    virtual bool Init(const LLMConfig& config) = 0;
    virtual bool Chat(const std::vector<ChatMessage>& messages,
                      LLMResult& result) = 0;
    virtual bool ChatStream(const std::vector<ChatMessage>& messages,
                            StreamCallback callback) = 0;
};

}  // namespace edgex

#endif  // EDGEX_TASK_LLM_H
