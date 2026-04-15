/**
 * @file tracking.h
 * @brief 多目标跟踪任务结果数据结构定义。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_TASK_TRACKING_H
#define EDGEX_TASK_TRACKING_H

#include "core/task.h"
#include <vector>

namespace edgex {

/**
 * @brief 单个跟踪目标信息。
 */
struct TrackObject {
    int   track_id = 0;   ///< 跨帧唯一跟踪 ID
    int   class_id = 0;   ///< 类别索引
    float x1 = 0.0f;     ///< 左上角 x 坐标（原图坐标系）
    float y1 = 0.0f;     ///< 左上角 y 坐标
    float x2 = 0.0f;     ///< 右下角 x 坐标
    float y2 = 0.0f;     ///< 右下角 y 坐标
    float score = 0.0f;  ///< 检测置信度 [0, 1]
    std::string label;   ///< 类别名称
};

/**
 * @brief 多目标跟踪任务结果。
 */
struct TrackingResult : public BaseResult {
    std::vector<TrackObject> tracks; ///< 当前帧所有活跃跟踪目标
    int frame_id = 0;                ///< 当前帧编号（由调用方维护）
};

}  // namespace edgex

#endif  // EDGEX_TASK_TRACKING_H
