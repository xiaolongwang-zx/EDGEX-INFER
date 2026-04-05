#ifndef EDGEX_TASK_CLASSIFICATION_H
#define EDGEX_TASK_CLASSIFICATION_H

#include "edgex/core/task.h"
#include <vector>

namespace edgex {

struct ClassInfo {
    int class_id;
    float score;
    std::string label;
};

struct ClassificationResult : public BaseResult {
    std::vector<ClassInfo> classes;  // sorted by score desc
};

}  // namespace edgex

#endif  // EDGEX_TASK_CLASSIFICATION_H
