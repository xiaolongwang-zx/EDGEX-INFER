/**
 * @file visualize.h
 * @brief 推理结果可视化工具函数：检测框绘制、分类结果展示、分割掩码叠加、看板拼接。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_COMMON_VISUALIZE_H
#define EDGEX_COMMON_VISUALIZE_H

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "task/segmentation/segmentation.h"
#include "task/tracking/tracking.h"

namespace edgex {

/// @brief 检测框颜色表（BGR），循环使用。
inline const cv::Scalar kDetColors[] = {
    {0,255,0}, {0,0,255}, {255,0,0}, {0,255,255}, {255,0,255},
    {255,255,0}, {0,128,255}, {255,128,0}, {128,0,255}, {0,255,128}
};

/// @brief VOC 风格分割调色板（BGR），共 21 色。
inline const cv::Vec3b kSegPalette[] = {
    {0,0,0}, {0,0,128}, {0,128,0}, {0,128,128}, {128,0,0},
    {128,0,128}, {128,128,0}, {128,128,128}, {0,0,64}, {0,0,192},
    {0,128,64}, {0,128,192}, {128,0,64}, {128,0,192}, {128,128,64},
    {128,128,192}, {0,64,0}, {0,64,128}, {0,192,0}, {0,192,128},
    {128,64,0}
};

/**
 * @brief 在图像上绘制检测框及标签。
 *
 * @param image  原始图像（BGR）。
 * @param result 检测结果。
 * @return 绘制了检测框和延迟信息的可视化图像（深拷贝）。
 */
inline cv::Mat VisualizeDetection(const cv::Mat& image,
                                   const DetectionResult& result) {
    cv::Mat vis = image.clone();
    for (size_t i = 0; i < result.boxes.size(); ++i) {
        const auto& b = result.boxes[i];
        auto color = kDetColors[i % 10];
        cv::rectangle(vis, cv::Point(b.x1, b.y1), cv::Point(b.x2, b.y2), color, 2);

        std::string text = b.label + " " + std::to_string((int)(b.score * 100)) + "%";
        int baseline = 0;
        auto sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        cv::rectangle(vis, cv::Point(b.x1, b.y1 - sz.height - 8),
                      cv::Point(b.x1 + sz.width + 4, b.y1), color, -1);
        cv::putText(vis, text, cv::Point(b.x1 + 2, b.y1 - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
    }
    std::string info = "Detection: " + std::to_string(result.boxes.size()) +
                       " objects | " + std::to_string((int)result.latency_ms) + "ms";
    cv::putText(vis, info, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
    return vis;
}

/**
 * @brief 在图像上绘制 Top-K 分类结果（带半透明背景和进度条）。
 *
 * @param image  原始图像（BGR）。
 * @param result 分类结果。
 * @return 绘制了分类信息的可视化图像（深拷贝）。
 */
inline cv::Mat VisualizeClassification(const cv::Mat& image,
                                        const ClassificationResult& result) {
    cv::Mat vis = image.clone();
    cv::Mat overlay = vis.clone();
    int n = std::min((int)result.classes.size(), 5);
    cv::rectangle(overlay, cv::Point(0, 0), cv::Point(420, 40 + n * 35),
                  cv::Scalar(0, 0, 0), -1);
    cv::addWeighted(overlay, 0.7, vis, 0.3, 0, vis);

    std::string info = "Classification | " + std::to_string((int)result.latency_ms) + "ms";
    cv::putText(vis, info, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);

    for (int i = 0; i < n; ++i) {
        const auto& c = result.classes[i];
        int y = 55 + i * 35;
        int bar_w = static_cast<int>(c.score * 300);
        cv::rectangle(vis, cv::Point(10, y), cv::Point(10 + bar_w, y + 20),
                      cv::Scalar(0, 200, 0), -1);
        cv::rectangle(vis, cv::Point(10, y), cv::Point(310, y + 20),
                      cv::Scalar(100, 100, 100), 1);
        std::string text = std::to_string(i + 1) + ". " + c.label + ": " +
                           std::to_string((int)(c.score * 100)) + "%";
        cv::putText(vis, text, cv::Point(15, y + 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
    return vis;
}

/**
 * @brief 在图像上叠加语义分割掩码（VOC 调色板，alpha=0.5）。
 *
 * @param image  原始图像（BGR）。
 * @param result 分割结果。
 * @return 叠加了彩色掩码的可视化图像（深拷贝）。
 */
inline cv::Mat VisualizeSegmentation(const cv::Mat& image,
                                      const SegmentationResult& result) {
    cv::Mat vis = image.clone();
    if (result.mask.empty()) return vis;

    cv::Mat mask = result.mask;
    if (mask.size() != image.size()) {
        cv::resize(mask, mask, image.size(), 0, 0, cv::INTER_NEAREST);
    }

    cv::Mat color_mask = cv::Mat::zeros(image.size(), CV_8UC3);
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            int cls = mask.at<uint8_t>(y, x);
            if (cls > 0) {
                color_mask.at<cv::Vec3b>(y, x) = kSegPalette[cls % 21];
            }
        }
    }
    cv::addWeighted(image, 0.5, color_mask, 0.5, 0, vis);

    std::string info = "Segmentation: " + std::to_string(result.num_classes) +
                       " classes | " + std::to_string((int)result.latency_ms) + "ms";
    cv::putText(vis, info, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
    return vis;
}

// Overlay per-instance masks, labels, and latency on a BGR image.
inline cv::Mat VisualizeInstanceSegmentation(const cv::Mat& image,
                                             const InstanceSegResult& result) {
    cv::Mat vis = image.clone();
    for (size_t i = 0; i < result.instances.size(); ++i) {
        const auto& inst = result.instances[i];
        if (inst.mask.empty()) continue;

        cv::Mat mask = inst.mask;
        if (mask.size() != image.size()) {
            cv::resize(mask, mask, image.size(), 0, 0, cv::INTER_NEAREST);
        }

        cv::Mat binary;
        cv::threshold(mask, binary, 0, 255, cv::THRESH_BINARY);
        binary.convertTo(binary, CV_8UC1);
        if (cv::countNonZero(binary) == 0) continue;

        cv::Scalar color = kDetColors[i % 10];
        cv::Mat overlay = vis.clone();
        overlay.setTo(color, binary);
        cv::addWeighted(overlay, 0.45, vis, 0.55, 0, vis);

        cv::Rect bbox = cv::boundingRect(binary);
        cv::rectangle(vis, bbox, color, 2);

        std::string text = inst.label + " " +
                           std::to_string(static_cast<int>(inst.score * 100)) + "%";
        int baseline = 0;
        auto sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        int label_y = std::max(0, bbox.y - sz.height - 8);
        cv::rectangle(vis, cv::Point(bbox.x, label_y),
                      cv::Point(bbox.x + sz.width + 4, label_y + sz.height + 8),
                      color, -1);
        cv::putText(vis, text, cv::Point(bbox.x + 2, label_y + sz.height + 3),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
    }

    std::string info = "Instance Segmentation: " +
                       std::to_string(result.instances.size()) +
                       " instances | " + std::to_string((int)result.latency_ms) + "ms";
    cv::putText(vis, info, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
    return vis;
}

// Draw multi-object tracking boxes and stable track IDs.
inline cv::Mat VisualizeTracking(const cv::Mat& image,
                                 const TrackingResult& result) {
    cv::Mat vis = image.clone();
    for (const auto& track : result.tracks) {
        cv::Scalar color = kDetColors[std::abs(track.track_id) % 10];
        cv::Rect box(cv::Point(cvRound(track.x1), cvRound(track.y1)),
                     cv::Point(cvRound(track.x2), cvRound(track.y2)));
        box &= cv::Rect(0, 0, image.cols, image.rows);
        if (box.empty()) continue;

        cv::rectangle(vis, box, color, 2);
        std::string text = "#" + std::to_string(track.track_id) + " " +
                           track.label + " " +
                           std::to_string(static_cast<int>(track.score * 100)) + "%";
        int baseline = 0;
        auto sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        int label_y = std::max(0, box.y - sz.height - 8);
        cv::rectangle(vis, cv::Point(box.x, label_y),
                      cv::Point(box.x + sz.width + 4, label_y + sz.height + 8),
                      color, -1);
        cv::putText(vis, text, cv::Point(box.x + 2, label_y + sz.height + 3),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
    }

    std::string info = "Tracking(" + result.algorithm + "): " +
                       std::to_string(result.tracks.size()) +
                       " tracks | " + std::to_string((int)result.latency_ms) + "ms";
    cv::putText(vis, info, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
    return vis;
}

// Compose original, detection, classification, and segmentation views.
inline cv::Mat MakeDashboard(const cv::Mat& original,
                              const cv::Mat& detection,
                              const cv::Mat& classification,
                              const cv::Mat& segmentation) {
    int h = original.rows, w = original.cols;
    cv::Mat dashboard(h * 2, w * 2, CV_8UC3);

    auto fit = [&](const cv::Mat& src, cv::Rect roi) {
        cv::Mat resized;
        cv::resize(src, resized, cv::Size(roi.width, roi.height));
        resized.copyTo(dashboard(roi));
    };

    cv::Mat orig = original.clone();
    cv::putText(orig, "Original", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 255), 2);

    fit(orig,           cv::Rect(0, 0, w, h));
    fit(detection,      cv::Rect(w, 0, w, h));
    fit(classification, cv::Rect(0, h, w, h));
    fit(segmentation,   cv::Rect(w, h, w, h));

    return dashboard;
}

}  // namespace edgex

#endif  // EDGEX_COMMON_VISUALIZE_H
