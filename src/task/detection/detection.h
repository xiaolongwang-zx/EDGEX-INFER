/**
 * @file detection.h
 * @brief 目标检测任务结果数据结构定义。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_TASK_DETECTION_H
#define EDGEX_TASK_DETECTION_H

#include "core/task.h"
#include <vector>

namespace edgex {

/**
 * @brief 单个检测框信息。
 */
struct DetBox {
    float x1;       ///< 左上角 x 坐标（像素，原图坐标系）
    float y1;       ///< 左上角 y 坐标
    float x2;       ///< 右下角 x 坐标
    float y2;       ///< 右下角 y 坐标
    float score;    ///< 置信度分数 [0, 1]
    int   class_id; ///< 类别索引
    std::string label; ///< 类别名称（由标签文件映射，未提供时为 class_id 字符串）
};

/**
 * @brief 目标检测任务结果。
 */
struct DetectionResult : public BaseResult {
    std::vector<DetBox> boxes; ///< 检测框列表，按置信度降序排列
};

}  // namespace edgex

#endif  // EDGEX_TASK_DETECTION_H
