// Developer: xiaolong.wang
/// edgex-infer example: instance segmentation demo
#include <iostream>
#include <memory>
#include <string>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include "core/task.h"
#include "task/segmentation/segmentation.h"
#include "common/string_utils.h"
#include "common/visualize.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr
            << "Usage: demo_instance_segmentation <model_path> <image_path> "
            << "[output_path] [labels_path] [backend]" << std::endl;
        std::cerr << "  model_path  : ONNX instance segmentation model" << std::endl;
        std::cerr << "  image_path  : Input image file" << std::endl;
        std::cerr << "  output_path : (optional) Output visualization, default: inst_seg_output.jpg"
                  << std::endl;
        std::cerr << "  labels_path : (optional) Class labels, one label per line" << std::endl;
        std::cerr << "  backend     : (optional) cpu | qualcomm | horizon | rockchip |"
                  << " nvidia | blacksesame | openvino" << std::endl;
        return 1;
    }

    edgex::BackendType backend = edgex::BackendType::kCPU;
    int positional_end = argc;
    if (argc >= 4 && edgex::IsBackendName(argv[argc - 1])) {
        backend = edgex::ParseBackend(argv[argc - 1]);
        positional_end = argc - 1;
    }

    std::string output_path = "inst_seg_output.jpg";
    std::string labels_path;
    if (positional_end >= 4) output_path = argv[3];
    if (positional_end >= 5) labels_path = argv[4];

    edgex::TaskConfig config;
    config.type = edgex::TaskType::kInstanceSegmentation;
    config.engine.model_path = argv[1];
    config.engine.backend = backend;
    config.engine.num_threads = 4;
    config.input_width = 640;
    config.input_height = 640;
    config.score_threshold = 0.25f;
    config.nms_threshold = 0.45f;
    config.max_results = 20;
    config.labels_path = labels_path;
    config.options.push_back({"mask_threshold", "0.5"});
    config.options.push_back({"reg_bins", "16"});

    auto task = edgex::CreateTask(edgex::TaskType::kInstanceSegmentation);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init instance segmentation task" << std::endl;
        return 1;
    }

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

    auto inst = std::dynamic_pointer_cast<edgex::InstanceSegResult>(result);
    if (!inst) {
        std::cerr << "Unexpected result type" << std::endl;
        return 1;
    }

    std::cout << "Instance segmentation done (latency: "
              << inst->latency_ms << "ms)" << std::endl;
    std::cout << "  Instances: " << inst->instances.size() << std::endl;
    for (const auto& item : inst->instances) {
        int area = item.mask.empty() ? 0 : cv::countNonZero(item.mask);
        std::cout << "  [" << item.label << "] score=" << item.score
                  << " mask_area=" << area << std::endl;
    }

    cv::Mat vis = edgex::VisualizeInstanceSegmentation(image, *inst);
    if (!cv::imwrite(output_path, vis)) {
        std::cerr << "Failed to save output image: " << output_path << std::endl;
        return 1;
    }
    std::cout << "  Output saved to: " << output_path << std::endl;
    return 0;
}
