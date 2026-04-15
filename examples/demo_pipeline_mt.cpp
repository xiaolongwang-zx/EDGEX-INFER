// Developer: xiaolong.wang
/// EdgeX-Infer example: multi-stream concurrent DAG inference
///
/// Demonstrates:
///   - Detection and Classification run in PARALLEL (no dependency)
///   - Both complete before the frame callback fires
///   - Multiple streams run concurrently with priority scheduling
///   - DropPolicy prevents queue overflow
///
/// Usage:
///   demo_pipeline_mt <det_model> <cls_model> <image> [num_streams] [backend]

#include <iostream>
#include <atomic>
#include <chrono>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include "core/pipeline.h"
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "common/string_utils.h"

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: demo_pipeline_mt <det_model> <cls_model> <image>"
                  << " [num_streams] [backend]" << std::endl;
        return 1;
    }

    std::string det_model = argv[1];
    std::string cls_model = argv[2];
    int num_streams = (argc >= 5) ? std::atoi(argv[4]) : 2;
    auto backend = (argc >= 6) ? edgex::ParseBackend(argv[5])
                               : edgex::BackendType::kCPU;

    cv::Mat image = cv::imread(argv[3]);
    if (image.empty()) {
        std::cerr << "Failed to load: " << argv[3] << std::endl;
        return 1;
    }

    // --- Build DAG-based stream configs ---
    std::vector<edgex::StreamConfig> streams;
    for (int i = 0; i < num_streams; ++i) {
        edgex::StreamConfig sc;
        sc.stream_id = i;
        sc.priority = num_streams - i;  // stream 0 has highest priority
        sc.drop_policy = edgex::DropPolicy::kDropOldest;
        sc.max_queue_depth = 8;

        // Detection config
        edgex::TaskConfig det_cfg;
        det_cfg.type = edgex::TaskType::kDetection;
        det_cfg.engine.model_path = det_model;
        det_cfg.engine.backend = backend;
        det_cfg.engine.num_threads = 2;
        det_cfg.score_threshold = 0.5f;
        det_cfg.input_width = 640;
        det_cfg.input_height = 640;

        // Classification config
        edgex::TaskConfig cls_cfg;
        cls_cfg.type = edgex::TaskType::kClassification;
        cls_cfg.engine.model_path = cls_model;
        cls_cfg.engine.backend = backend;
        cls_cfg.engine.num_threads = 2;
        cls_cfg.input_width = 224;
        cls_cfg.input_height = 224;
        cls_cfg.max_results = 3;

        // DAG: det and cls run in parallel (no dependencies)
        sc.nodes = {
            {"det", det_cfg, {}},    // root — starts immediately
            {"cls", cls_cfg, {}},    // root — starts in parallel with det
        };

        streams.push_back(sc);
    }

    // --- Init pipeline ---
    edgex::Pipeline pipeline;
    int num_workers = std::min(num_streams * 2, 8);  // 2 per stream (det + cls parallel)
    std::cout << "Initializing DAG pipeline: " << num_streams << " streams, "
              << num_workers << " workers" << std::endl;
    std::cout << "DAG: [det] ──parallel──> [cls]" << std::endl;
    std::cout << "Drop policy: DropOldest (max_depth=8)" << std::endl;
    std::cout << "========================================" << std::endl;

    if (!pipeline.Init(streams, num_workers)) {
        std::cerr << "Pipeline init failed" << std::endl;
        return 1;
    }

    // --- Submit frames ---
    std::atomic<int> completed{0};
    int total_frames = num_streams * 3;

    auto t0 = std::chrono::high_resolution_clock::now();

    for (int round = 0; round < 3; ++round) {
        for (int s = 0; s < num_streams; ++s) {
            pipeline.Submit(s, image,
                [&completed, s, round](const edgex::StreamResult& sr) {
                    // Detection
                    std::string det_info = "?";
                    auto det_it = sr.results.find("det");
                    if (det_it != sr.results.end() && det_it->second) {
                        auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(
                            det_it->second);
                        if (det) det_info = std::to_string(det->boxes.size()) + " objects";
                    }

                    // Classification
                    std::string cls_info = "?";
                    auto cls_it = sr.results.find("cls");
                    if (cls_it != sr.results.end() && cls_it->second) {
                        auto cls = std::dynamic_pointer_cast<edgex::ClassificationResult>(
                            cls_it->second);
                        if (cls && !cls->classes.empty())
                            cls_info = cls->classes[0].label;
                    }

                    std::cout << "  [S" << s << "/F" << round << "] "
                              << det_info << " | top=" << cls_info
                              << " | " << sr.total_latency_ms << " ms"
                              << std::endl;

                    completed++;
                });
        }
    }

    // Wait for all
    while (completed < total_frames) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    float wall_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    std::cout << "========================================" << std::endl;
    std::cout << "Total: " << total_frames << " frames in "
              << wall_ms << " ms ("
              << (total_frames * 1000.0f / wall_ms) << " fps)" << std::endl;

    pipeline.Shutdown();
    return 0;
}
