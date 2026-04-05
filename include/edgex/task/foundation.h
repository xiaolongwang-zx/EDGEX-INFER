#ifndef EDGEX_TASK_FOUNDATION_H
#define EDGEX_TASK_FOUNDATION_H

#include "edgex/core/task.h"
#include <vector>

namespace edgex {

/// SAM prompt types
struct SAMPrompt {
    std::vector<cv::Point2f> points;
    std::vector<int> point_labels;  // 1=foreground, 0=background
    cv::Rect2f box;
};

struct SAMResult : public BaseResult {
    std::vector<cv::Mat> masks;
    std::vector<float> iou_scores;
};

/// DINO result
struct DINOResult : public BaseResult {
    std::vector<DetBox> boxes;
    std::vector<std::string> phrases;
};

/// VGGT result
struct VGGTResult : public BaseResult {
    std::vector<cv::Mat> point_maps;
    cv::Mat depth_map;
    cv::Mat confidence_map;
};

}  // namespace edgex

#endif  // EDGEX_TASK_FOUNDATION_H
