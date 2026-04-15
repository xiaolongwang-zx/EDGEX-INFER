/**
 * @file io_utils.h
 * @brief 文件 I/O 工具函数：标签文件加载等。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_COMMON_IO_UTILS_H
#define EDGEX_COMMON_IO_UTILS_H

#include <fstream>
#include <string>
#include <vector>

namespace edgex {

/**
 * @brief 从文本文件加载类别标签（每行一个标签，空行跳过）。
 *
 * @param path 标签文件路径。
 * @return 标签字符串列表；文件不存在或无法打开时返回空列表。
 */
inline std::vector<std::string> LoadLabels(const std::string& path) {
    std::vector<std::string> labels;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) labels.push_back(line);
    }
    return labels;
}

}  // namespace edgex

#endif  // EDGEX_COMMON_IO_UTILS_H
