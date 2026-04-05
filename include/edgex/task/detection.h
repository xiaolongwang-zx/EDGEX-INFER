#ifndef EDGEX_TASK_DETECTION_H
#define EDGEX_TASK_DETECTION_H

#include "edgex/core/task.h"
#include <vector>

namespace edgex {

struct DetBox {
    float x1, y1, x2, y2;
    float score;
    int class_id;
    std::string label;
};

struct DetectionResult : public BaseResult {
    std::vector<DetBox> boxes;
};

}  // namespace edgex

#endif  // EDGEX_TASK_DETECTION_H
