// Developer: xiaolong.wang
#include <gtest/gtest.h>
#include "common/image_utils.h"
#include <opencv2/imgproc.hpp>
#include <numeric>

using namespace edgex;

// ============================================================
// Letterbox Tests
// ============================================================

TEST(ImageUtils, LetterboxSquareImage) {
    cv::Mat src(640, 640, CV_8UC3, cv::Scalar(100, 150, 200));
    cv::Mat dst;
    auto info = Letterbox(src, dst, 640, 640);

    EXPECT_EQ(dst.cols, 640);
    EXPECT_EQ(dst.rows, 640);
    EXPECT_FLOAT_EQ(info.scale, 1.0f);
    EXPECT_EQ(info.pad_w, 0);
    EXPECT_EQ(info.pad_h, 0);
}

TEST(ImageUtils, LetterboxWideImage) {
    cv::Mat src(300, 600, CV_8UC3, cv::Scalar(100, 150, 200));
    cv::Mat dst;
    auto info = Letterbox(src, dst, 640, 640);

    EXPECT_EQ(dst.cols, 640);
    EXPECT_EQ(dst.rows, 640);
    // scale = 640/600 = 1.0667
    EXPECT_NEAR(info.scale, 640.0f / 600.0f, 0.01f);
    EXPECT_EQ(info.pad_w, 0);
    EXPECT_GT(info.pad_h, 0);  // vertical padding
}

TEST(ImageUtils, LetterboxTallImage) {
    cv::Mat src(800, 400, CV_8UC3, cv::Scalar(100, 150, 200));
    cv::Mat dst;
    auto info = Letterbox(src, dst, 640, 640);

    EXPECT_EQ(dst.cols, 640);
    EXPECT_EQ(dst.rows, 640);
    EXPECT_NEAR(info.scale, 640.0f / 800.0f, 0.01f);
    EXPECT_GT(info.pad_w, 0);  // horizontal padding
    EXPECT_EQ(info.pad_h, 0);
}

// ============================================================
// Normalize Tests
// ============================================================

TEST(ImageUtils, NormalizeDefault) {
    cv::Mat src(2, 2, CV_8UC3, cv::Scalar(255, 128, 0));
    cv::Mat dst = Normalize(src);

    EXPECT_EQ(dst.type(), CV_32FC3);
    // pixel (0,0) channel 0 should be 255/255 = 1.0
    EXPECT_NEAR(dst.at<cv::Vec3f>(0, 0)[0], 1.0f, 0.01f);
    // pixel (0,0) channel 1 should be 128/255 ≈ 0.502
    EXPECT_NEAR(dst.at<cv::Vec3f>(0, 0)[1], 128.0f / 255.0f, 0.01f);
    // pixel (0,0) channel 2 should be 0/255 = 0.0
    EXPECT_NEAR(dst.at<cv::Vec3f>(0, 0)[2], 0.0f, 0.01f);
}

// ============================================================
// HWC2CHW Tests
// ============================================================

TEST(ImageUtils, HWC2CHW) {
    // 2x3 image, 3 channels, float
    cv::Mat src(2, 3, CV_32FC3);
    // Fill with known values: pixel(y,x) channel c = y*10 + x + c*100
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
            src.at<cv::Vec3f>(y, x) = cv::Vec3f(
                y * 10.0f + x,
                y * 10.0f + x + 100.0f,
                y * 10.0f + x + 200.0f
            );
        }
    }

    std::vector<float> chw;
    HWC2CHW(src, chw);

    EXPECT_EQ(chw.size(), 2u * 3u * 3u);

    // Channel 0: [0,1,2, 10,11,12]
    EXPECT_FLOAT_EQ(chw[0], 0.0f);
    EXPECT_FLOAT_EQ(chw[1], 1.0f);
    EXPECT_FLOAT_EQ(chw[2], 2.0f);
    EXPECT_FLOAT_EQ(chw[3], 10.0f);

    // Channel 1 starts at offset 6: [100,101,102, 110,111,112]
    EXPECT_FLOAT_EQ(chw[6], 100.0f);
    EXPECT_FLOAT_EQ(chw[7], 101.0f);
}

// ============================================================
// NMS Tests
// ============================================================

TEST(ImageUtils, NMSNoOverlap) {
    std::vector<cv::Rect2f> boxes = {
        {0, 0, 10, 10},
        {100, 100, 10, 10},
        {200, 200, 10, 10}
    };
    std::vector<float> scores = {0.9f, 0.8f, 0.7f};

    auto keep = NMS(boxes, scores, 0.5f);
    EXPECT_EQ(keep.size(), 3u);  // no suppression
}

TEST(ImageUtils, NMSFullOverlap) {
    std::vector<cv::Rect2f> boxes = {
        {0, 0, 10, 10},
        {0, 0, 10, 10},
        {0, 0, 10, 10}
    };
    std::vector<float> scores = {0.9f, 0.8f, 0.7f};

    auto keep = NMS(boxes, scores, 0.5f);
    EXPECT_EQ(keep.size(), 1u);  // only highest score kept
    EXPECT_EQ(keep[0], 0);
}

TEST(ImageUtils, NMSPartialOverlap) {
    std::vector<cv::Rect2f> boxes = {
        {0, 0, 10, 10},
        {5, 5, 10, 10},   // overlaps with box 0
        {100, 100, 10, 10} // no overlap
    };
    std::vector<float> scores = {0.9f, 0.85f, 0.7f};

    // IoU of box0 and box1: intersection=25, union=200-25=175, IoU=0.143
    auto keep = NMS(boxes, scores, 0.1f);  // strict threshold
    EXPECT_EQ(keep.size(), 2u);  // box1 suppressed
}

TEST(ImageUtils, NMSEmpty) {
    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    auto keep = NMS(boxes, scores, 0.5f);
    EXPECT_TRUE(keep.empty());
}
