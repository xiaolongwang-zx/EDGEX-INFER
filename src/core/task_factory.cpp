#include "core/task.h"
#include "core/task_registry.h"

namespace edgex {

std::unique_ptr<ITask> CreateTask(TaskType type) {
    return TaskRegistry::Instance().Create(type);
}

}  // namespace edgex
