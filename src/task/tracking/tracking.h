/**
 * @file tracking.h
 * @brief Multi-object tracking result data structures.
 */
#ifndef EDGEX_TASK_TRACKING_H
#define EDGEX_TASK_TRACKING_H

#include "core/task.h"
#include <string>
#include <vector>

namespace edgex {

struct TrackBox {
    int track_id = -1;
    int class_id = -1;
    std::string label;
    float score = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    int age = 0;
    int hits = 0;
};

struct TrackingResult : public BaseResult {
    int frame_id = 0;
    std::string algorithm;
    std::vector<TrackBox> tracks;
};

}  // namespace edgex

#endif  // EDGEX_TASK_TRACKING_H
