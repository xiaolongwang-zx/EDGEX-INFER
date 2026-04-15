/**
 * @file classification.h
 * @brief 图像分类任务结果数据结构定义。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_TASK_CLASSIFICATION_H
#define EDGEX_TASK_CLASSIFICATION_H

#include "core/task.h"
#include <vector>

namespace edgex {

/**
 * @brief 单个分类结果。
 */
struct ClassInfo {
    int   class_id; ///< 类别索引
    float score;    ///< Softmax 概率分数 [0, 1]
    std::string label; ///< 类别名称（由标签文件映射，未提供时为 class_id 字符串）
};

/**
 * @brief 图像分类任务结果。
 */
struct ClassificationResult : public BaseResult {
    std::vector<ClassInfo> classes; ///< Top-K 分类结果，按 score 降序排列
};

}  // namespace edgex

#endif  // EDGEX_TASK_CLASSIFICATION_H
