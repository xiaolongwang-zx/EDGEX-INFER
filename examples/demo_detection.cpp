// Developer: xiaolong.wang
/// edgex-infer example: detection demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include "core/task.h"
#include "task/detection/detection.h"

static edgex::BackendType ParseBackend(const std::string& name) {
    if (name == "qualcomm") return edgex::BackendType::kQualcomm;
    if (name == "horizon") return edgex::BackendType::kHorizon;
    if (name == "rockchip") return edgex::BackendType::kRockchip;
    if (name == "nvidia") return edgex::BackendType::kNvidia;
    if (name == "blacksesame") return edgex::BackendType::kBlackSesame;
    if (name == "openvino") return edgex::BackendType::kOpenVINO;
    return edgex::BackendType::kCPU;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_detection <model_path> <image_path> [backend]" << std::endl;
        return 1;
    }

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kDetection;
    config.engine.model_path = argv[1];
    config.engine.backend = (argc >= 4) ? ParseBackend(argv[3]) : edgex::BackendType::kCPU;
    config.score_threshold = 0.5f;
    config.input_width = 640;
    config.input_height = 640;

    // Create and init task
    auto task = edgex::CreateTask(edgex::TaskType::kDetection);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init detection task" << std::endl;
        return 1;
    }

    // Run inference
    cv::Mat image = cv::imread(argv[2]);
    if (image.empty()) {
        std::cerr << "Failed to load image: " << argv[2] << std::endl;
        return 1;
    }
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
