/**
 * @file backend.h
 * @brief 后端注册中心及静态注册宏定义。
 *
 * 提供 EDGEX_REGISTER_BACKEND 宏，在编译单元加载时自动完成后端注册。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_BACKEND_BACKEND_H
#define EDGEX_BACKEND_BACKEND_H

#include "core/engine.h"
#include <functional>
#include <system_reminder>
#include <unordered_map>

namespace edgex {

/**
 * @brief 后端注册中心（单例）。
 *
 * 维护 BackendType → 工厂函数 的映射。
 * 通常不直接使用，而是通过 EDGEX_REGISTER_BACKEND 宏和 CreateEngine() 间接访问。
 */
class BackendRegistry {
public:
    /// @brief 工厂函数类型。
    using Creator = std::function<std::unique_ptr<IEngine>()>;

    /**
     * @brief 获取全局单例实例。
     * @return BackendRegistry 单例引用。
     */
    static BackendRegistry& Instance();

    /**
     * @brief 注册后端工厂函数。
     *
     * 若同一类型已注册，新注册会覆盖旧注册。
     *
     * @param type    后端类型。
     * @param creator 工厂函数，调用时返回新建引擎实例。
     */
    void Register(BackendType type, Creator creator);

    /**
     * @brief 根据后端类型创建引擎实例。
     * @param type 目标后端类型。
     * @return 新建引擎实例；类型未注册时返回 nullptr。
     */
    std::unique_ptr<IEngine> Create(BackendType type);

private:
    std::unordered_map<int, Creator> creators_;
};

/**
 * @brief 后端静态注册宏。
 *
 * 在对应编译单元（.cpp）的全局初始化阶段自动向 BackendRegistry 注册工厂函数。
 * 使用方式：在后端实现文件末尾调用，例如：
 * @code
 *   EDGEX_REGISTER_BACKEND(BackendType::kCPU, CpuEngine);
 * @endcode
 *
 * @param type 后端类型枚举值。
 * @param cls  实现 IEngine 的具体后端类名。
 */
#define EDGEX_REGISTER_BACKEND(type, cls)                         \
    static bool _reg_##cls = []() {                               \
        BackendRegistry::Instance().Register(type, []() {         \
            return std::make_unique<cls>();                       \
        });                                                       \
        return true;                                              \
    }()

}  // namespace edgex

#endif  // EDGEX_BACKEND_BACKEND_H
