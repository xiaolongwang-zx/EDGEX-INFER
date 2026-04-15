/**
 * @file image_utils.h
 * @brief 图像预处理工具函数：Letterbox 缩放、归一化、HWC→CHW 转换、NMS。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_COMMON_IMAGE_UTILS_H
#define EDGEX_COMMON_IMAGE_UTILS_H

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cstring>

namespace edgex {

/**
 * @brief Letterbox 缩放的参数信息，用于后处理坐标还原。
 */
struct LetterboxInfo {
    float scale; ///< 缩放比例（原图 → 缩放后）
    int pad_w;   ///< 水平方向单侧填充像素数
    int pad_h;   ///< 垂直方向单侧填充像素数
};

/**
 * @brief 对图像进行 Letterbox 缩放，保持宽高比并用指定颜色填充边缘。
 *
 * @param src       输入图像。
 * @param dst       输出图像（target_w × target_h）。
 * @param target_w  目标宽度。
 * @param target_h  目标高度。
 * @param pad_color 填充颜色，默认灰色 (114, 114, 114)。
 * @return LetterboxInfo 缩放参数，供后处理坐标还原使用。
 */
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

/**
 * @brief 将图像像素值归一化到 float [0, 1]（或自定义 scale）。
 *
 * @param src   输入图像（任意深度）。
 * @param scale 缩放系数，默认 1/255。
 * @return 归一化后的 CV_32F 图像。
 */
inline cv::Mat Normalize(const cv::Mat& src, float scale = 1.0f / 255.0f) {
    cv::Mat dst;
    src.convertTo(dst, CV_32F, scale);
    return dst;
}

/**
 * @brief 将 HWC 布局的 float 图像转换为 CHW 一维数组。
 *
 * @param src 输入图像（CV_32F，HWC 布局）。
 * @param dst 输出一维数组，长度为 C×H×W。
 */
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

/**
 * @brief 非极大值抑制（NMS）。
 *
 * 按置信度降序处理，抑制与已选框 IoU 超过阈值的候选框。
 *
 * @param boxes         候选框列表（x, y, w, h 格式）。
 * @param scores        各候选框的置信度分数。
 * @param nms_threshold IoU 抑制阈值。
 * @return 保留框的索引列表，按置信度降序排列。
 */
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
