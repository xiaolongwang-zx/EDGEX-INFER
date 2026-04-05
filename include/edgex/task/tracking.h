#ifndef EDGEX_TASK_TRACKING_H
#define EDGEX_TASK_TRACKING_H

#include "edgex/core/task.h"
#include <vector>

namespace edgex {

struct TrackObject {
    int track_id;
    int class_id;
    float x1, y1, x2, y2;
    float score;
    std::string label;
};

struct TrackingResult : public BaseResult {
    std::vector<TrackObject> tracks;
    int frame_id;
};

}  // namespace edgex

#endif  // EDGEX_TASK_TRACKING_H
