/**
 * @file segmentation.h
 * @brief 语义分割与实例分割任务结果数据结构定义。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_TASK_SEGMENTATION_H
#define EDGEX_TASK_SEGMENTATION_H

#include "core/task.h"
#include <vector>

namespace edgex {

/**
 * @brief 语义分割任务结果。
 */
struct SegmentationResult : public BaseResult {
    cv::Mat mask;        ///< H×W，CV_8UC1，每像素值为类别 ID
    int num_classes = 0; ///< 模型输出的类别总数
};

/**
 * @brief 单个实例的分割信息。
 */
struct InstanceInfo {
    int   instance_id = 0;  ///< 实例唯一 ID
    int   class_id    = 0;  ///< 类别索引
    float score       = 0.0f; ///< 置信度分数 [0, 1]
    cv::Mat mask;            ///< 该实例的二值掩码（CV_8UC1，与原图同尺寸）
    std::string label;       ///< 类别名称
};

/**
 * @brief 实例分割任务结果。
 */
struct InstanceSegResult : public BaseResult {
    std::vector<InstanceInfo> instances; ///< 实例列表，按 score 降序排列
};

}  // namespace edgex

#endif  // EDGEX_TASK_SEGMENTATION_H
