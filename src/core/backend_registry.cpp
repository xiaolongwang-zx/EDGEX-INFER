/**
 * @file backend_registry.cpp
 * @brief BackendRegistry 单例实现及 CreateEngine() 工厂函数。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "backend/backend.h"
#include <stdexcept>

namespace edgex {

BackendRegistry& BackendRegistry::Instance() {
    static BackendRegistry instance;
    return instance;
}

void BackendRegistry::Register(BackendType type, Creator creator) {
    creators_[static_cast<int>(type)] = std::move(creator);
}

std::unique_ptr<IEngine> BackendRegistry::Create(BackendType type) {
    auto it = creators_.find(static_cast<int>(type));
    if (it == creators_.end()) {
        return nullptr;
    }
    return it->second();
}

std::unique_ptr<IEngine> CreateEngine(BackendType type) {
    return BackendRegistry::Instance().Create(type);
}

}  // namespace edgex
