// Developer: xiaolong.wang
/// edgex-infer example: detection demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include "core/task.h"
#include "task/detection/detection.h"
#include "common/string_utils.h"
#include "common/visualize.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_detection <model_path> <image_path> [output_path] [backend]"
                  << std::endl;
        std::cerr << "  model_path  : ONNX detection model (e.g. yolov8n.onnx)"
                  << std::endl;
        std::cerr << "  image_path  : Input image file" << std::endl;
        std::cerr << "  output_path : (optional) Output visualization, default: det_output.jpg"
                  << std::endl;
        std::cerr << "  backend     : (optional) cpu | qualcomm | horizon | rockchip |"
                  << " nvidia | blacksesame | openvino" << std::endl;
        return 1;
    }

    std::string output_path = "det_output.jpg";
    if (argc >= 4 && !edgex::IsBackendName(argv[3])) {
        output_path = argv[3];
    }

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kDetection;
    config.engine.model_path = argv[1];
    config.engine.backend = (argc >= 4 && edgex::IsBackendName(argv[argc - 1]))
                                ? edgex::ParseBackend(argv[argc - 1])
                                : edgex::BackendType::kCPU;
    config.engine.num_threads = 4;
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
    std::cout << "Detected " << det->boxes.size()
              << " objects (latency: " << det->latency_ms << "ms):"
              << std::endl;
    for (const auto& box : det->boxes) {
        std::cout << "  [" << box.label << "] score=" << box.score
                  << " box=(" << box.x1 << "," << box.y1
                  << "," << box.x2 << "," << box.y2 << ")" << std::endl;
    }

    cv::Mat vis = edgex::VisualizeDetection(image, *det);
    if (!cv::imwrite(output_path, vis)) {
        std::cerr << "Failed to save output image: " << output_path << std::endl;
        return 1;
    }
    std::cout << "  Output saved to: " << output_path << std::endl;

    return 0;
}
