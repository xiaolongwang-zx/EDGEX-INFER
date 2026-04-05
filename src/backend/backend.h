#ifndef EDGEX_BACKEND_BACKEND_H
#define EDGEX_BACKEND_BACKEND_H

#include "core/engine.h"
#include <functional>
#include <unordered_map>
#include <memory>

namespace edgex {

/// Backend registration macro
#define EDGEX_REGISTER_BACKEND(type, cls)                          \
    static bool _reg_##cls = []() {                                \
        BackendRegistry::Instance().Register(type, []() {          \
            return std::make_unique<cls>();                         \
        });                                                        \
        return true;                                               \
    }()

/// Backend registry — plugin-style backend management
class BackendRegistry {
public:
    using Creator = std::function<std::unique_ptr<IEngine>()>;

    static BackendRegistry& Instance();
    void Register(BackendType type, Creator creator);
    std::unique_ptr<IEngine> Create(BackendType type);

private:
    std::unordered_map<int, Creator> creators_;
};

}  // namespace edgex

#endif  // EDGEX_BACKEND_BACKEND_H
