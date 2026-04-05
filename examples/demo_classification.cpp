/// edgex-infer example: classification demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include "core/task.h"
#include "task/classification/classification.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_classification <model_path> <image_path> [labels_path]"
                  << std::endl;
        std::cerr << "  model_path  : ONNX classification model (e.g. mobilenetv2.onnx)"
                  << std::endl;
        std::cerr << "  image_path  : Input image file" << std::endl;
        std::cerr << "  labels_path : (optional) Class labels file, one per line"
                  << std::endl;
        return 1;
    }

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kClassification;
    config.engine.model_path = argv[1];
    config.engine.backend = edgex::BackendType::kCPU;
    config.engine.num_threads = 4;
    if (argc >= 4) {
        config.config_file = argv[3];  // labels file
    }

    // Create and init task
    auto task = edgex::CreateTask(edgex::TaskType::kClassification);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init classification task" << std::endl;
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

    // Print results
    auto cls = std::dynamic_pointer_cast<edgex::ClassificationResult>(result);
    std::cout << "Classification results (latency: " << cls->latency_ms << "ms):"
              << std::endl;
    for (const auto& c : cls->classes) {
        std::cout << "  [" << c.class_id << "] " << c.label
                  << ": " << (c.score * 100.0f) << "%" << std::endl;
    }

    return 0;
}
