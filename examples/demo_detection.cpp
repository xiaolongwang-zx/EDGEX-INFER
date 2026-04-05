/// edgex-infer example: detection demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include "edgex/core/task.h"
#include "edgex/task/detection.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_detection <model_path> <image_path>" << std::endl;
        return 1;
    }

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kDetection;
    config.engine.model_path = argv[1];
    config.engine.backend = edgex::BackendType::kCPU;  // change per platform
    config.conf_threshold = 0.5f;

    // Create and init task
    auto task = edgex::CreateTask(edgex::TaskType::kDetection);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init detection task" << std::endl;
        return 1;
    }

    // Run inference
    cv::Mat image = cv::imread(argv[2]);
    std::shared_ptr<edgex::BaseResult> result;
    if (!task->Process(image, result)) {
        std::cerr << "Inference failed" << std::endl;
        return 1;
    }

    // Print results
    auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(result);
    std::cout << "Detected " << det->boxes.size() << " objects:" << std::endl;
    for (const auto& box : det->boxes) {
        std::cout << "  [" << box.label << "] score=" << box.score
                  << " box=(" << box.x1 << "," << box.y1
                  << "," << box.x2 << "," << box.y2 << ")" << std::endl;
    }

    return 0;
}
