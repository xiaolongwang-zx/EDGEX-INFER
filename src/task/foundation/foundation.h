/**
 * @file foundation.h
 * @brief 基础视觉模型（SAM / Grounding DINO / VGGT）结果数据结构定义。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_TASK_FOUNDATION_H
#define EDGEX_TASK_FOUNDATION_H

#include "core/task.h"
#include "task/detection/detection.h"
#include <vector>

namespace edgex {

/**
 * @brief SAM（Segment Anything Model）提示输入。
 */
struct SAMPrompt {
    std::vector<cv::Point2f> points;      ///< 提示点坐标列表（原图坐标系）
    std::vector<int>         point_labels; ///< 点标签：1=前景，0=背景
    cv::Rect2f               box;         ///< 可选的边界框提示
};

/**
 * @brief SAM 推理结果。
 */
struct SAMResult : public BaseResult {
    std::vector<cv::Mat>  masks;      ///< 预测掩码列表（CV_8UC1 二值图）
    std::vector<float>    iou_scores; ///< 各掩码对应的预测 IoU 分数
};

/**
 * @brief Grounding DINO 开放词汇检测结果。
 */
struct DINOResult : public BaseResult {
    std::vector<DetBox>      boxes;   ///< 检测框列表
    std::vector<std::string> phrases; ///< 各框对应的文本短语
};

/**
 * @brief VGGT（Visual Geometry Grounded Transformer）三维重建结果。
 */
struct VGGTResult : public BaseResult {
    std::vector<cv::Mat> point_maps;    ///< 各视角点云图（CV_32FC3）
    cv::Mat              depth_map;     ///< 深度图（CV_32FC1）
    cv::Mat              confidence_map;///< 置信度图（CV_32FC1）
};

}  // namespace edgex

#endif  // EDGEX_TASK_FOUNDATION_H
