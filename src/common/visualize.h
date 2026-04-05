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

namespace edgex {

// Detection box colors (BGR)
static const cv::Scalar kDetColors[] = {
    {0,255,0}, {0,0,255}, {255,0,0}, {0,255,255}, {255,0,255},
    {255,255,0}, {0,128,255}, {255,128,0}, {128,0,255}, {0,255,128}
};

// VOC-style segmentation palette (BGR)
static const cv::Vec3b kSegPalette[] = {
    {0,0,0}, {0,0,128}, {0,128,0}, {0,128,128}, {128,0,0},
    {128,0,128}, {128,128,0}, {128,128,128}, {0,0,64}, {0,0,192},
    {0,128,64}, {0,128,192}, {128,0,64}, {128,0,192}, {128,128,64},
    {128,128,192}, {0,64,0}, {0,64,128}, {0,192,0}, {0,192,128},
    {128,64,0}
};

/// Draw detection boxes on image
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
    // Latency label
    std::string info = "Detection: " + std::to_string(result.boxes.size()) +
                       " objects | " + std::to_string((int)result.latency_ms) + "ms";
    cv::putText(vis, info, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
    return vis;
}

/// Draw classification results on image
inline cv::Mat VisualizeClassification(const cv::Mat& image,
                                        const ClassificationResult& result) {
    cv::Mat vis = image.clone();
    // Semi-transparent overlay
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

/// Draw segmentation mask overlay on image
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

/// Combine 4 images into a 2x2 dashboard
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

    // Label original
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
