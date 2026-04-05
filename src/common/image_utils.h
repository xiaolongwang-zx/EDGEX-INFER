#ifndef EDGEX_COMMON_IMAGE_UTILS_H
#define EDGEX_COMMON_IMAGE_UTILS_H

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cstring>

namespace edgex {

/// Letterbox resize: maintain aspect ratio with padding
struct LetterboxInfo {
    float scale;
    int pad_w;
    int pad_h;
};

inline LetterboxInfo Letterbox(const cv::Mat& src, cv::Mat& dst,
                               int target_w, int target_h,
                               const cv::Scalar& pad_color = cv::Scalar(114, 114, 114)) {
    float scale = std::min(static_cast<float>(target_w) / src.cols,
                           static_cast<float>(target_h) / src.rows);
    int new_w = static_cast<int>(src.cols * scale);
    int new_h = static_cast<int>(src.rows * scale);
    int pad_w = (target_w - new_w) / 2;
    int pad_h = (target_h - new_h) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h));
    dst = cv::Mat(target_h, target_w, src.type(), pad_color);
    resized.copyTo(dst(cv::Rect(pad_w, pad_h, new_w, new_h)));

    return {scale, pad_w, pad_h};
}

/// Normalize image to float [0, 1]
inline cv::Mat Normalize(const cv::Mat& src, float scale = 1.0f / 255.0f) {
    cv::Mat dst;
    src.convertTo(dst, CV_32F, scale);
    return dst;
}

/// Convert HWC to CHW (for model input)
inline void HWC2CHW(const cv::Mat& src, std::vector<float>& dst) {
    int channels = src.channels();
    int h = src.rows;
    int w = src.cols;
    dst.resize(channels * h * w);

    std::vector<cv::Mat> planes(channels);
    cv::split(src, planes);
    for (int c = 0; c < channels; ++c) {
        std::memcpy(dst.data() + c * h * w,
                    planes[c].data, h * w * sizeof(float));
    }
}

/// NMS (Non-Maximum Suppression)
inline std::vector<int> NMS(const std::vector<cv::Rect2f>& boxes,
                            const std::vector<float>& scores,
                            float nms_threshold) {
    std::vector<int> indices;
    std::vector<int> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&scores](int a, int b) { return scores[a] > scores[b]; });

    std::vector<bool> suppressed(scores.size(), false);
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        int idx = order[i];
        if (suppressed[idx]) continue;
        indices.push_back(idx);

        for (int j = i + 1; j < static_cast<int>(order.size()); ++j) {
            int jdx = order[j];
            if (suppressed[jdx]) continue;

            float inter_x1 = std::max(boxes[idx].x, boxes[jdx].x);
            float inter_y1 = std::max(boxes[idx].y, boxes[jdx].y);
            float inter_x2 = std::min(boxes[idx].x + boxes[idx].width,
                                       boxes[jdx].x + boxes[jdx].width);
            float inter_y2 = std::min(boxes[idx].y + boxes[idx].height,
                                       boxes[jdx].y + boxes[jdx].height);
            float inter_area = std::max(0.0f, inter_x2 - inter_x1) *
                               std::max(0.0f, inter_y2 - inter_y1);
            float union_area = boxes[idx].width * boxes[idx].height +
                               boxes[jdx].width * boxes[jdx].height - inter_area;
            if (inter_area / union_area > nms_threshold) {
                suppressed[jdx] = true;
            }
        }
    }
    return indices;
}

}  // namespace edgex

#endif  // EDGEX_COMMON_IMAGE_UTILS_H
