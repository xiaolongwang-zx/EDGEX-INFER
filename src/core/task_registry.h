/**
 * @file task_registry.h
 * @brief 任务注册中心，管理任务类型到工厂函数的映射。
 *
 * 提供 EDGEX_REGISTER_TASK 宏，在编译单元加载时自动完成任务注册。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_CORE_TASK_REGISTRY_H
#define EDGEX_CORE_TASK_REGISTRY_H

#include "core/task.h"
#include <functional>
#include <unordered_map>

namespace edgex {

/**
 * @brief 任务注册中心（单例）。
 *
 * 负责维护 TaskType → 工厂函数 的映射。
 * 通常不直接使用，而是通过 EDGEX_REGISTER_TASK 宏和 CreateTask() 间接访问。
 */
class TaskRegistry {
public:
    /// @brief 工厂函数类型。
    using TaskCreator = std::function<std::unique_ptr<ITask>()>;

    /**
     * @brief 获取全局单例实例。
     * @return TaskRegistry 单例引用。
     */
    static TaskRegistry& Instance() {
        static TaskRegistry instance;
        return instance;
    }

    /**
     * @brief 注册任务工厂函数。
     *
     * 若同一类型已注册，新注册会覆盖旧注册。
     *
     * @param type    任务类型。
     * @param creator 工厂函数，调用时返回新建任务实例。
     */
    void Register(TaskType type, TaskCreator creator) {
        creators_[static_cast<int>(type)] = std::move(creator);
    }

    /**
     * @brief 根据任务类型创建任务实例。
     * @param type 目标任务类型。
     * @return 新建任务实例；类型未注册时返回 nullptr。
     */
    std::unique_ptr<ITask> Create(TaskType type) {
        auto it = creators_.find(static_cast<int>(type));
        if (it == creators_.end()) return nullptr;
        return it->second();
    }

private:
    std::unordered_map<int, TaskCreator> creators_;
};

/**
 * @brief 任务静态注册宏。
 *
 * 在对应编译单元（.cpp）的全局初始化阶段自动向 TaskRegistry 注册工厂函数。
 * 使用方式：在任务实现文件末尾调用，例如：
 * @code
 *   EDGEX_REGISTER_TASK(TaskType::kDetection, DetectionTask);
 * @endcode
 *
 * @param type 任务类型枚举值。
 * @param cls  实现 ITask 的具体任务类名。
 */
#define EDGEX_REGISTER_TASK(type, cls)                              \
    static bool _reg_task_##cls = []() {                            \
        TaskRegistry::Instance().Register(type, []() {              \
            return std::make_unique<cls>();                         \
        });                                                          \
        return true;                                                 \
    }()

}  // namespace edgex

#endif  // EDGEX_CORE_TASK_REGISTRY_H
