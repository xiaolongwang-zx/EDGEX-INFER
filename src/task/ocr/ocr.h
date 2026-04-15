// Developer: xiaolong.wang
#ifndef EDGEX_TASK_OCR_H
#define EDGEX_TASK_OCR_H

#include "core/task.h"
#include <vector>

namespace edgex {

struct TextBlock {
    std::vector<cv::Point2f> polygon;  // text region polygon
    std::string text;
    float confidence;
};

struct OCRResult : public BaseResult {
    std::vector<TextBlock> blocks;
};

}  // namespace edgex

#endif  // EDGEX_TASK_OCR_H
