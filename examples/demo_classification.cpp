// Developer: xiaolong.wang
/// edgex-infer example: classification demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include "core/task.h"
#include "task/classification/classification.h"

static edgex::BackendType ParseBackend(const std::string& name) {
    if (name == "qualcomm") return edgex::BackendType::kQualcomm;
    if (name == "horizon") return edgex::BackendType::kHorizon;
    if (name == "rockchip") return edgex::BackendType::kRockchip;
    if (name == "nvidia") return edgex::BackendType::kNvidia;
    if (name == "blacksesame") return edgex::BackendType::kBlackSesame;
    if (name == "openvino") return edgex::BackendType::kOpenVINO;
    return edgex::BackendType::kCPU;
}

static bool IsBackendName(const std::string& value) {
    return value == "cpu" || value == "qualcomm" || value == "horizon" ||
           value == "rockchip" || value == "nvidia" ||
           value == "blacksesame" || value == "openvino";
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_classification <model_path> <image_path> [labels_path] [backend]"
                  << std::endl;
        std::cerr << "  model_path  : ONNX classification model (e.g. mobilenetv2.onnx)"
                  << std::endl;
        std::cerr << "  image_path  : Input image file" << std::endl;
        std::cerr << "  labels_path : (optional) Class labels file, one per line"
                  << std::endl;
        std::cerr << "  backend     : (optional) cpu | qualcomm | horizon | rockchip |"
                  << " nvidia | blacksesame | openvino" << std::endl;
        return 1;
    }

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kClassification;
    config.engine.model_path = argv[1];
    config.engine.backend = edgex::BackendType::kCPU;
    config.engine.num_threads = 4;
    config.input_width = 224;
    config.input_height = 224;
    config.max_results = 5;
    if (argc >= 4 && !IsBackendName(argv[3])) {
        config.labels_path = argv[3];
    }
    if (argc >= 4 && IsBackendName(argv[argc - 1])) {
        config.engine.backend = ParseBackend(argv[argc - 1]);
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
