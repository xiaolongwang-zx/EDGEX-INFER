// Developer: xiaolong.wang
#include <gtest/gtest.h>
#include "task/segmentation/segmentation.h"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

using namespace edgex;

// Simulate argmax post-processing (same logic as SegmentationTask)
static cv::Mat SimulateArgmax(const cv::Mat& output, int orig_h, int orig_w) {
    int num_classes = output.size[1];
    int out_h = output.size[2];
    int out_w = output.size[3];

    cv::Mat mask(out_h, out_w, CV_8UC1);
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            int best_cls = 0;
            float best_val = -1e9f;
            for (int c = 0; c < num_classes; ++c) {
                float val = output.ptr<float>(0, c, y)[x];
                if (val > best_val) {
                    best_val = val;
                    best_cls = c;
                }
            }
            mask.at<uint8_t>(y, x) = static_cast<uint8_t>(best_cls);
        }
    }

    cv::Mat resized;
    cv::resize(mask, resized, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_NEAREST);
    return resized;
}

// Helper: create a [1, C, H, W] tensor
static cv::Mat MakeSegOutput(int num_classes, int h, int w,
                              int dominant_class = 0) {
    int dims[] = {1, num_classes, h, w};
    cv::Mat output(4, dims, CV_32F, cv::Scalar(0));

    // Set dominant class to high value
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx[] = {0, dominant_class, y, x};
            output.at<float>(idx) = 10.0f;
        }
    }
    return output;
}

TEST(SegmentationPostProcess, UniformClass) {
    auto output = MakeSegOutput(21, 64, 64, 5);
    auto mask = SimulateArgmax(output, 128, 128);

    EXPECT_EQ(mask.rows, 128);
    EXPECT_EQ(mask.cols, 128);

    // All pixels should be class 5
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            EXPECT_EQ(mask.at<uint8_t>(y, x), 5);
        }
    }
}

TEST(SegmentationPostProcess, TwoRegions) {
    int dims[] = {1, 3, 4, 4};
    cv::Mat output(4, dims, CV_32F, cv::Scalar(0));

    // Top half: class 1 dominant
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 4; ++x)
        {
            int idx[] = {0, 1, y, x};
            output.at<float>(idx) = 10.0f;
        }

    // Bottom half: class 2 dominant
    for (int y = 2; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            int idx[] = {0, 2, y, x};
            output.at<float>(idx) = 10.0f;
        }

    auto mask = SimulateArgmax(output, 4, 4);

    // Top half should be class 1
    EXPECT_EQ(mask.at<uint8_t>(0, 0), 1);
    EXPECT_EQ(mask.at<uint8_t>(1, 3), 1);

    // Bottom half should be class 2
    EXPECT_EQ(mask.at<uint8_t>(2, 0), 2);
    EXPECT_EQ(mask.at<uint8_t>(3, 3), 2);
}

TEST(SegmentationPostProcess, ResizeToOriginal) {
    auto output = MakeSegOutput(5, 32, 32, 3);
    auto mask = SimulateArgmax(output, 480, 640);

    EXPECT_EQ(mask.rows, 480);
    EXPECT_EQ(mask.cols, 640);
    EXPECT_EQ(mask.at<uint8_t>(240, 320), 3);
}

TEST(SegmentationPostProcess, SinglePixel) {
    auto output = MakeSegOutput(10, 1, 1, 7);
    auto mask = SimulateArgmax(output, 1, 1);

    EXPECT_EQ(mask.rows, 1);
    EXPECT_EQ(mask.cols, 1);
    EXPECT_EQ(mask.at<uint8_t>(0, 0), 7);
}

TEST(SegmentationPostProcess, Checkerboard) {
    int dims[] = {1, 2, 4, 4};
    cv::Mat output(4, dims, CV_32F, cv::Scalar(0));

    // Checkerboard pattern
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            int cls = (y + x) % 2;
            int idx[] = {0, cls, y, x};
            output.at<float>(idx) = 10.0f;
        }
    }

    auto mask = SimulateArgmax(output, 4, 4);

    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            EXPECT_EQ(mask.at<uint8_t>(y, x), (y + x) % 2);
        }
    }
}

TEST(SegmentationResult, StructLayout) {
    SegmentationResult result;
    EXPECT_TRUE(result.mask.empty());
    EXPECT_EQ(result.num_classes, 0);
    EXPECT_FLOAT_EQ(result.latency_ms, 0.0f);

    result.mask = cv::Mat(10, 10, CV_8UC1, cv::Scalar(3));
    result.num_classes = 21;
    EXPECT_EQ(result.mask.rows, 10);
    EXPECT_EQ(result.num_classes, 21);
}

TEST(InstanceSegmentationResult, StructLayout) {
    InstanceSegResult result;
    EXPECT_TRUE(result.instances.empty());
    EXPECT_FLOAT_EQ(result.latency_ms, 0.0f);

    InstanceInfo instance;
    instance.instance_id = 7;
    instance.class_id = 5;
    instance.score = 0.85f;
    instance.label = "bus";
    instance.mask = cv::Mat(8, 8, CV_8UC1, cv::Scalar(255));
    result.instances.push_back(instance);

    ASSERT_EQ(result.instances.size(), 1u);
    EXPECT_EQ(result.instances[0].instance_id, 7);
    EXPECT_EQ(result.instances[0].class_id, 5);
    EXPECT_EQ(result.instances[0].label, "bus");
    EXPECT_EQ(cv::countNonZero(result.instances[0].mask), 64);
}

TEST(InstanceSegmentationTask, Registered) {
    auto task = CreateTask(TaskType::kInstanceSegmentation);
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->Type(), TaskType::kInstanceSegmentation);
}
