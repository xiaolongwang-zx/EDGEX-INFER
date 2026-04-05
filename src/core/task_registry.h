#ifndef EDGEX_CORE_TASK_REGISTRY_H
#define EDGEX_CORE_TASK_REGISTRY_H

#include "core/task.h"
#include <functional>
#include <unordered_map>

namespace edgex {

class TaskRegistry {
public:
    using TaskCreator = std::function<std::unique_ptr<ITask>()>;

    static TaskRegistry& Instance() {
        static TaskRegistry instance;
        return instance;
    }

    void Register(TaskType type, TaskCreator creator) {
        creators_[static_cast<int>(type)] = std::move(creator);
    }

    std::unique_ptr<ITask> Create(TaskType type) {
        auto it = creators_.find(static_cast<int>(type));
        if (it == creators_.end()) return nullptr;
        return it->second();
    }

private:
    std::unordered_map<int, TaskCreator> creators_;
};

#define EDGEX_REGISTER_TASK(type, cls)                              \
    static bool _reg_task_##cls = []() {                            \
        TaskRegistry::Instance().Register(type, []() {              \
            return std::make_unique<cls>();                          \
        });                                                         \
        return true;                                                \
    }()

}  // namespace edgex

#endif  // EDGEX_CORE_TASK_REGISTRY_H
