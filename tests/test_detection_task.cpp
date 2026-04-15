// Developer: xiaolong.wang
#include <gtest/gtest.h>
#include "task/detection/detection.h"
#include "common/image_utils.h"
#include <opencv2/core.hpp>

using namespace edgex;

// ============================================================
// Test YOLOv8 post-processing logic directly
// ============================================================

// Simulate YOLOv8 output: [1, 4+num_classes, num_boxes]
static cv::Mat MakeYOLOv8Output(int num_classes, int num_boxes,
                                 const std::vector<std::vector<float>>& data) {
    int dims[] = {1, 4 + num_classes, num_boxes};
    cv::Mat output(3, dims, CV_32F, cv::Scalar(0));

    for (int b = 0; b < num_boxes && b < static_cast<int>(data.size()); ++b) {
        const auto& row = data[b];
        for (int c = 0; c < 4 + num_classes && c < static_cast<int>(row.size()); ++c) {
            output.at<float>(0, c, b) = row[c];
        }
    }
    return output;
}

TEST(DetectionPostProcess, BasicDetection) {
    // 2 classes, 3 boxes
    // box format: cx, cy, w, h, class0_score, class1_score
    std::vector<std::vector<float>> data = {
        {320, 320, 100, 100, 0.9f, 0.1f},  // high confidence class 0
        {100, 100, 50, 50, 0.1f, 0.8f},    // high confidence class 1
        {320, 320, 90, 90, 0.3f, 0.2f},     // low confidence, should be filtered
    };

    auto output = MakeYOLOv8Output(2, 3, data);

    // Simulate post-processing manually (same logic as DetectionTask)
    int rows = output.size[2];
    int cols = output.size[1];
    int num_classes = cols - 4;
    float conf_threshold = 0.5f;
    float nms_threshold = 0.45f;

    cv::Mat out_2d = output.reshape(1, {cols, rows});
    cv::Mat out_t;
    cv::transpose(out_2d, out_t);

    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    LetterboxInfo lb{1.0f, 0, 0};  // no letterbox

    for (int i = 0; i < rows; ++i) {
        const float* row = out_t.ptr<float>(i);
        float cx = row[0], cy = row[1], w = row[2], h = row[3];

        int best_cls = 0;
        float best_score = row[4];
        for (int c = 1; c < num_classes; ++c) {
            if (row[4 + c] > best_score) {
                best_score = row[4 + c];
                best_cls = c;
            }
        }

        if (best_score < conf_threshold) continue;

        float x1 = (cx - w / 2 - lb.pad_w) / lb.scale;
        float y1 = (cy - h / 2 - lb.pad_h) / lb.scale;
        boxes.push_back({x1, y1, w / lb.scale, h / lb.scale});
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }

    auto keep = NMS(boxes, scores, nms_threshold);

    // Should have 2 detections (third filtered by confidence)
    EXPECT_EQ(keep.size(), 2u);
    EXPECT_EQ(class_ids[keep[0]], 0);  // highest score first
    EXPECT_EQ(class_ids[keep[1]], 1);
}

TEST(DetectionPostProcess, NMSSuppression) {
    // Two overlapping boxes of same class
    std::vector<std::vector<float>> data = {
        {320, 320, 100, 100, 0.95f, 0.0f},
        {325, 325, 100, 100, 0.90f, 0.0f},  // heavily overlaps with box 0
    };

    auto output = MakeYOLOv8Output(2, 2, data);

    int rows = output.size[2];
    int cols = output.size[1];
    cv::Mat out_2d = output.reshape(1, {cols, rows});
    cv::Mat out_t;
    cv::transpose(out_2d, out_t);

    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;

    for (int i = 0; i < rows; ++i) {
        const float* row = out_t.ptr<float>(i);
        float cx = row[0], cy = row[1], w = row[2], h = row[3];
        boxes.push_back({cx - w / 2, cy - h / 2, w, h});
        scores.push_back(row[4]);
    }

    auto keep = NMS(boxes, scores, 0.5f);
    EXPECT_EQ(keep.size(), 1u);  // second box suppressed
    EXPECT_EQ(keep[0], 0);       // higher score kept
}

TEST(DetectionPostProcess, EmptyOutput) {
    auto output = MakeYOLOv8Output(80, 0, {});
    EXPECT_EQ(output.size[2], 0);
}

TEST(DetectionPostProcess, AllBelowThreshold) {
    std::vector<std::vector<float>> data = {
        {100, 100, 50, 50, 0.1f, 0.2f},
        {200, 200, 50, 50, 0.05f, 0.15f},
    };

    auto output = MakeYOLOv8Output(2, 2, data);
    int rows = output.size[2];
    int cols = output.size[1];
    cv::Mat out_2d = output.reshape(1, {cols, rows});
    cv::Mat out_t;
    cv::transpose(out_2d, out_t);

    float conf_threshold = 0.5f;
    int count = 0;
    for (int i = 0; i < rows; ++i) {
        const float* row = out_t.ptr<float>(i);
        float best = std::max(row[4], row[5]);
        if (best >= conf_threshold) count++;
    }
    EXPECT_EQ(count, 0);
}

TEST(DetectionResult, StructLayout) {
    DetectionResult result;
    EXPECT_TRUE(result.boxes.empty());
    EXPECT_FLOAT_EQ(result.latency_ms, 0.0f);

    DetBox box{10, 20, 100, 200, 0.95f, 3, "car"};
    result.boxes.push_back(box);
    EXPECT_EQ(result.boxes.size(), 1u);
    EXPECT_EQ(result.boxes[0].label, "car");
    EXPECT_FLOAT_EQ(result.boxes[0].score, 0.95f);
}
