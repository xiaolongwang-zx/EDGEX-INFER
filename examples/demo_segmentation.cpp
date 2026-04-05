/// edgex-infer example: semantic segmentation demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "core/task.h"
#include "task/segmentation/segmentation.h"

// VOC-style color palette (21 classes)
static const cv::Vec3b PALETTE[] = {
    {0,0,0}, {128,0,0}, {0,128,0}, {128,128,0}, {0,0,128},
    {128,0,128}, {0,128,128}, {128,128,128}, {64,0,0}, {192,0,0},
    {64,128,0}, {192,128,0}, {64,0,128}, {192,0,128}, {64,128,128},
    {192,128,128}, {0,64,0}, {128,64,0}, {0,192,0}, {128,192,0},
    {0,64,128}
};

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_segmentation <model_path> <image_path> [output_path]"
                  << std::endl;
        std::cerr << "  model_path  : ONNX segmentation model (e.g. deeplabv3.onnx)"
                  << std::endl;
        std::cerr << "  image_path  : Input image file" << std::endl;
        std::cerr << "  output_path : (optional) Output visualization, default: seg_output.jpg"
                  << std::endl;
        return 1;
    }

    std::string output_path = (argc >= 4) ? argv[3] : "seg_output.jpg";

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kSegmentation;
    config.engine.model_path = argv[1];
    config.engine.backend = edgex::BackendType::kCPU;
    config.engine.num_threads = 4;

    // Create and init task
    auto task = edgex::CreateTask(edgex::TaskType::kSegmentation);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init segmentation task" << std::endl;
        return 1;
    }

    // Load image
    cv::Mat image = cv::imread(argv[2]);
    if (image.empty()) {
        std::cerr << "Failed to load image: " << argv[2] << std::endl;
        return 1;
    }

    // Run inference
    std::shared_ptr<edgex::BaseResult> result;
    if (!task->Process(image, result)) {
        std::cerr << "Inference failed" << std::endl;
        return 1;
    }

    auto seg = std::dynamic_pointer_cast<edgex::SegmentationResult>(result);
    std::cout << "Segmentation done (latency: " << seg->latency_ms << "ms)"
              << std::endl;
    std::cout << "  Classes: " << seg->num_classes << std::endl;
    std::cout << "  Mask size: " << seg->mask.cols << "x" << seg->mask.rows
              << std::endl;

    // Colorize mask
    cv::Mat color_mask(seg->mask.rows, seg->mask.cols, CV_8UC3);
    for (int y = 0; y < seg->mask.rows; ++y) {
        for (int x = 0; x < seg->mask.cols; ++x) {
            int cls = seg->mask.at<uint8_t>(y, x);
            color_mask.at<cv::Vec3b>(y, x) =
                (cls < 21) ? PALETTE[cls] : cv::Vec3b(128, 128, 128);
        }
    }

    // Blend with original image
    cv::Mat blended;
    cv::addWeighted(image, 0.5, color_mask, 0.5, 0, blended);
    cv::imwrite(output_path, blended);
    std::cout << "  Output saved to: " << output_path << std::endl;

    return 0;
}
