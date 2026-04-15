// Developer: xiaolong.wang
/// edgex-infer example: semantic segmentation demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "core/task.h"
#include "task/segmentation/segmentation.h"
#include "common/string_utils.h"
#include "common/visualize.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: demo_segmentation <model_path> <image_path> [output_path] [backend]"
                  << std::endl;
        std::cerr << "  model_path  : ONNX segmentation model (e.g. deeplabv3.onnx)"
                  << std::endl;
        std::cerr << "  image_path  : Input image file" << std::endl;
        std::cerr << "  output_path : (optional) Output visualization, default: seg_output.jpg"
                  << std::endl;
        std::cerr << "  backend     : (optional) cpu | qualcomm | horizon | rockchip |"
                  << " nvidia | blacksesame | openvino" << std::endl;
        return 1;
    }

    std::string output_path = "seg_output.jpg";
    if (argc >= 4 && !edgex::IsBackendName(argv[3])) {
        output_path = argv[3];
    }

    // Configure task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kSegmentation;
    config.engine.model_path = argv[1];
    config.engine.backend = (argc >= 4 && edgex::IsBackendName(argv[argc - 1]))
                                ? edgex::ParseBackend(argv[argc - 1])
                                : edgex::BackendType::kCPU;
    config.engine.num_threads = 4;
    config.input_width = 512;
    config.input_height = 512;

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

    cv::Mat blended = edgex::VisualizeSegmentation(image, *seg);
    cv::imwrite(output_path, blended);
    std::cout << "  Output saved to: " << output_path << std::endl;

    return 0;
}
