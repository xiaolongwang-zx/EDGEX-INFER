// Developer: xiaolong.wang
/// EdgeX-Infer: multi-task pipeline with on-device visualization
/// Runs detection + classification + segmentation, saves visualization images
/// Use "none" as model path to skip a task
#include <iostream>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "core/task.h"
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "task/segmentation/segmentation.h"
#include "common/visualize.h"

static edgex::BackendType ParseBackend(const std::string& name) {
    if (name == "qualcomm")      return edgex::BackendType::kQualcomm;
    if (name == "horizon")       return edgex::BackendType::kHorizon;
    if (name == "rockchip")      return edgex::BackendType::kRockchip;
    if (name == "nvidia")        return edgex::BackendType::kNvidia;
    if (name == "blacksesame")   return edgex::BackendType::kBlackSesame;
    if (name == "openvino")      return edgex::BackendType::kOpenVINO;
    return edgex::BackendType::kCPU;
}

static bool IsSkipped(const std::string& path) {
    return path == "none" || path == "skip" || path.empty();
}

int main(int argc, char* argv[]) {
    if (argc < 6) {
        std::cerr << "Usage: demo_pipeline <det_model> <cls_model> <seg_model> "
                  << "<image> <output_dir> [backend]" << std::endl;
        std::cerr << "  Use 'none' to skip a task. Example:" << std::endl;
        std::cerr << "  demo_pipeline yolov8n.onnx none none test.jpg output/ cpu" << std::endl;
        return 1;
    }

    std::string det_model = argv[1];
    std::string cls_model = argv[2];
    std::string seg_model = argv[3];
    std::string output_dir = argv[5];
    auto backend = (argc >= 7) ? ParseBackend(argv[6]) : edgex::BackendType::kCPU;

    cv::Mat image = cv::imread(argv[4]);
    if (image.empty()) {
        std::cerr << "Failed to load: " << argv[4] << std::endl;
        return 1;
    }

    std::cout << "Image: " << image.cols << "x" << image.rows << std::endl;
    std::cout << "Output: " << output_dir << std::endl;
    std::cout << "========================================" << std::endl;

    cv::Mat vis_det = image.clone();
    cv::Mat vis_cls = image.clone();
    cv::Mat vis_seg = image.clone();

    // --- Detection ---
    if (!IsSkipped(det_model)) {
        edgex::TaskConfig cfg;
        cfg.type = edgex::TaskType::kDetection;
        cfg.engine.model_path = det_model;
        cfg.engine.backend = backend;
        cfg.engine.num_threads = 4;
        cfg.score_threshold = 0.5f;
        cfg.input_width = 640;
        cfg.input_height = 640;

        auto task = edgex::CreateTask(edgex::TaskType::kDetection);
        if (task && task->Init(cfg)) {
            std::shared_ptr<edgex::BaseResult> result;
            if (task->Process(image, result) && result) {
                auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(result);
                if (det) {
                    vis_det = edgex::VisualizeDetection(image, *det);
                    cv::imwrite(output_dir + "/vis_detection.jpg", vis_det);
                    std::cout << "[Detection] " << det->boxes.size() << " objects ("
                              << det->latency_ms << "ms)" << std::endl;
                }
            } else {
                std::cerr << "[Detection] Process failed" << std::endl;
            }
        } else {
            std::cerr << "[Detection] Init failed" << std::endl;
        }
    } else {
        std::cout << "[Detection] Skipped" << std::endl;
    }

    // --- Classification ---
    if (!IsSkipped(cls_model)) {
        edgex::TaskConfig cfg;
        cfg.type = edgex::TaskType::kClassification;
        cfg.engine.model_path = cls_model;
        cfg.engine.backend = backend;
        cfg.engine.num_threads = 4;
        cfg.input_width = 224;
        cfg.input_height = 224;
        cfg.max_results = 5;

        auto task = edgex::CreateTask(edgex::TaskType::kClassification);
        if (task && task->Init(cfg)) {
            std::shared_ptr<edgex::BaseResult> result;
            if (task->Process(image, result) && result) {
                auto cls = std::dynamic_pointer_cast<edgex::ClassificationResult>(result);
                if (cls && !cls->classes.empty()) {
                    vis_cls = edgex::VisualizeClassification(image, *cls);
                    cv::imwrite(output_dir + "/vis_classification.jpg", vis_cls);
                    std::cout << "[Classification] top=" << cls->classes[0].label
                              << " (" << cls->latency_ms << "ms)" << std::endl;
                }
            } else {
                std::cerr << "[Classification] Process failed" << std::endl;
            }
        } else {
            std::cerr << "[Classification] Init failed" << std::endl;
        }
    } else {
        std::cout << "[Classification] Skipped" << std::endl;
    }

    // --- Segmentation ---
    if (!IsSkipped(seg_model)) {
        edgex::TaskConfig cfg;
        cfg.type = edgex::TaskType::kSegmentation;
        cfg.engine.model_path = seg_model;
        cfg.engine.backend = backend;
        cfg.engine.num_threads = 4;
        cfg.input_width = 512;
        cfg.input_height = 512;

        auto task = edgex::CreateTask(edgex::TaskType::kSegmentation);
        if (task && task->Init(cfg)) {
            std::shared_ptr<edgex::BaseResult> result;
            if (task->Process(image, result) && result) {
                auto seg = std::dynamic_pointer_cast<edgex::SegmentationResult>(result);
                if (seg) {
                    vis_seg = edgex::VisualizeSegmentation(image, *seg);
                    cv::imwrite(output_dir + "/vis_segmentation.jpg", vis_seg);
                    std::cout << "[Segmentation] " << seg->num_classes << " classes ("
                              << seg->latency_ms << "ms)" << std::endl;
                }
            } else {
                std::cerr << "[Segmentation] Process failed" << std::endl;
            }
        } else {
            std::cerr << "[Segmentation] Init failed" << std::endl;
        }
    } else {
        std::cout << "[Segmentation] Skipped" << std::endl;
    }

    // --- Dashboard ---
    cv::Mat dashboard = edgex::MakeDashboard(image, vis_det, vis_cls, vis_seg);
    cv::imwrite(output_dir + "/dashboard.jpg", dashboard);

    std::cout << "========================================" << std::endl;
    std::cout << "Saved: dashboard.jpg" << std::endl;
    return 0;
}
