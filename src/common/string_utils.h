/**
 * @file string_utils.h
 * @brief 字符串工具函数：后端名称解析等。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_COMMON_STRING_UTILS_H
#define EDGEX_COMMON_STRING_UTILS_H

#include "core/engine.h"
#include <string>

namespace edgex {

/**
 * @brief 将后端名称字符串解析为 BackendType 枚举。
 *
 * 大小写敏感，未匹配时默认返回 kCPU。
 *
 * @param name 后端名称字符串（"cpu"、"nvidia"、"openvino" 等）。
 * @return 对应的 BackendType；未知名称返回 BackendType::kCPU。
 */
inline BackendType ParseBackend(const std::string& name) {
    if (name == "qualcomm")    return BackendType::kQualcomm;
    if (name == "horizon")     return BackendType::kHorizon;
    if (name == "rockchip")    return BackendType::kRockchip;
    if (name == "nvidia")      return BackendType::kNvidia;
    if (name == "blacksesame") return BackendType::kBlackSesame;
    if (name == "openvino")    return BackendType::kOpenVINO;
    return BackendType::kCPU;
}

/**
 * @brief 判断字符串是否为受支持的后端名称。
 * @param value 待检查的字符串。
 * @return 是已知后端名称返回 true，否则返回 false。
 */
inline bool IsBackendName(const std::string& value) {
    return value == "cpu"      || value == "qualcomm" ||
           value == "horizon"  || value == "rockchip" ||
           value == "nvidia"   || value == "blacksesame" ||
           value == "openvino";
}

}  // namespace edgex

#endif  // EDGEX_COMMON_STRING_UTILS_H
