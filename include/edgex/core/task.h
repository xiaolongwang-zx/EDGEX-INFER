#ifndef EDGEX_CORE_TASK_H
#define EDGEX_CORE_TASK_H

#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "edgex/core/engine.h"

namespace edgex {

/// Task types supported by the framework
enum class TaskType {
    kClassification,
    kDetection,
    kSegmentation,
    kInstanceSegmentation,
    kTracking,
    kOCR,
    kFoundationModel,  // SAM, DINO, VGGT
    kLLM,              // LLM / VLM
};

/// Base result structure
struct BaseResult {
    virtual ~BaseResult() = default;
    float latency_ms = 0.0f;
};

/// Task configuration
struct TaskConfig {
    TaskType type;
    EngineConfig engine;
    std::string config_file;  // YAML/JSON task-specific config
    float conf_threshold = 0.5f;
};

/// Abstract task interface — all algorithm tasks inherit from this
class ITask {
public:
    virtual ~ITask() = default;

    virtual bool Init(const TaskConfig& config) = 0;
    virtual TaskType Type() const = 0;

    /// Process a single frame
    virtual bool Process(const cv::Mat& input,
                         std::shared_ptr<BaseResult>& result) = 0;

    /// Process a batch
    virtual bool ProcessBatch(const std::vector<cv::Mat>& inputs,
                              std::vector<std::shared_ptr<BaseResult>>& results) = 0;
};

/// Factory: create task by type
std::unique_ptr<ITask> CreateTask(TaskType type);

}  // namespace edgex

#endif  // EDGEX_CORE_TASK_H
