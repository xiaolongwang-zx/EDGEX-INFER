#ifndef EDGEX_TASK_SEGMENTATION_H
#define EDGEX_TASK_SEGMENTATION_H

#include "edgex/core/task.h"
#include <vector>

namespace edgex {

struct SegmentationResult : public BaseResult {
    cv::Mat mask;       // H x W, each pixel = class_id
    int num_classes;
};

struct InstanceInfo {
    int instance_id;
    int class_id;
    float score;
    cv::Mat mask;       // binary mask for this instance
    std::string label;
};

struct InstanceSegResult : public BaseResult {
    std::vector<InstanceInfo> instances;
};

}  // namespace edgex

#endif  // EDGEX_TASK_SEGMENTATION_H
