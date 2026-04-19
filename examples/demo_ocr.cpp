// Developer: xiaolong.wang
/// edgex-infer example: OCR demo
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "core/task.h"
#include "task/ocr/ocr.h"
#include "common/string_utils.h"

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "Usage: demo_ocr <det_model_path> <rec_model_path> <image_path> "
                  << "<charset_path> [output_path] [backend]" << std::endl;
        std::cerr << "  det_model_path : ONNX text detection model" << std::endl;
        std::cerr << "  rec_model_path : ONNX text recognition model" << std::endl;
        std::cerr << "  image_path     : Input image file" << std::endl;
        std::cerr << "  charset_path   : Text recognition charset, one token per line"
                  << std::endl;
        std::cerr << "  output_path    : (optional) Output visualization, default: ocr_output.jpg"
                  << std::endl;
        std::cerr << "  backend        : (optional) cpu | qualcomm | horizon | rockchip |"
                  << " nvidia | blacksesame | openvino" << std::endl;
        return 1;
    }

    std::string output_path = "ocr_output.jpg";
    if (argc >= 6 && !edgex::IsBackendName(argv[5])) {
        output_path = argv[5];
    }

    edgex::TaskConfig config;
    config.type = edgex::TaskType::kOCR;
    config.engine.model_path = argv[1];
    config.engine.backend = (argc >= 6 && edgex::IsBackendName(argv[argc - 1]))
                                ? edgex::ParseBackend(argv[argc - 1])
                                : edgex::BackendType::kCPU;
    config.engine.num_threads = 4;
    config.labels_path = argv[4];
    config.score_threshold = 0.5f;
    config.nms_threshold = 1.0f;
    config.max_results = 200;
    config.options = {
        {"mode", "pipeline"},
        {"det_algorithm", "db"},
        {"det_model_path", argv[1]},
        {"rec_model_path", argv[2]},
        {"rec_char_dict_path", argv[4]},
        {"det_input_width", "736"},
        {"det_input_height", "736"},
        {"det_binary_threshold", "0.3"},
        {"det_box_threshold", "0.5"},
        {"det_unclip_ratio", "2.0"},
        {"rec_input_width", "100"},
        {"rec_input_height", "32"},
        {"rec_channels", "1"},
        {"ctc_blank_index", "0"}
    };

    auto task = edgex::CreateTask(edgex::TaskType::kOCR);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init OCR task" << std::endl;
        return 1;
    }

    cv::Mat image = cv::imread(argv[3]);
    if (image.empty()) {
        std::cerr << "Failed to load image: " << argv[3] << std::endl;
        return 1;
    }

    std::shared_ptr<edgex::BaseResult> result;
    if (!task->Process(image, result)) {
        std::cerr << "OCR inference failed" << std::endl;
        return 1;
    }

    auto ocr = std::dynamic_pointer_cast<edgex::OCRResult>(result);
    if (!ocr) {
        std::cerr << "Unexpected OCR result type" << std::endl;
        return 1;
    }

    std::cout << "OCR results (latency: " << ocr->latency_ms << "ms, blocks: "
              << ocr->blocks.size() << "):" << std::endl;

    cv::Mat vis = image.clone();
    for (size_t i = 0; i < ocr->blocks.size(); ++i) {
        const auto& block = ocr->blocks[i];
        std::vector<cv::Point> points;
        points.reserve(block.polygon.size());
        for (const auto& p : block.polygon) {
            points.emplace_back(cv::Point(cvRound(p.x), cvRound(p.y)));
        }
        if (points.size() >= 2) {
            cv::polylines(vis, points, true, cv::Scalar(0, 255, 0), 2);
            cv::putText(vis, block.text, points.front(), cv::FONT_HERSHEY_SIMPLEX,
                        0.6, cv::Scalar(0, 0, 255), 2);
        }

        std::cout << "  #" << i << " score=" << block.confidence
                  << " text=\"" << block.text << "\"" << std::endl;
    }

    cv::imwrite(output_path, vis);
    std::cout << "  Output saved to: " << output_path << std::endl;

    return 0;
}
