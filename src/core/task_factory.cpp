/**
 * @file task_factory.cpp
 * @brief CreateTask() 工厂函数实现，委托给 TaskRegistry 单例。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "core/task.h"
#include "core/task_registry.h"

namespace edgex {

std::unique_ptr<ITask> CreateTask(TaskType type) {
    return TaskRegistry::Instance().Create(type);
}

}  // namespace edgex
