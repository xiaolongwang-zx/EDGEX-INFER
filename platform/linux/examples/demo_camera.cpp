// Developer: xiaolong.wang
/// EdgeX-Infer Linux example: V4L2 camera real-time inference
#include <iostream>
#include <chrono>
#include <opencv2/videoio.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include "core/task.h"
#include "task/detection/detection.h"

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: demo_camera <model_path> [camera_id] [backend]" << std::endl;
        std::cerr << "  model_path : Detection model (ONNX/RKNN/DLC/Engine)" << std::endl;
        std::cerr << "  camera_id  : V4L2 camera index, default 0" << std::endl;
        std::cerr << "  backend    : cpu(default) | qualcomm | horizon | rockchip | nvidia | openvino"
                  << std::endl;
        return 1;
    }

    int cam_id = (argc >= 3) ? std::atoi(argv[2]) : 0;

    // Parse backend
    edgex::BackendType backend = edgex::BackendType::kCPU;
    if (argc >= 4) {
        std::string b = argv[3];
        if (b == "qualcomm")      backend = edgex::BackendType::kQualcomm;
        else if (b == "horizon")  backend = edgex::BackendType::kHorizon;
        else if (b == "rockchip") backend = edgex::BackendType::kRockchip;
        else if (b == "nvidia")   backend = edgex::BackendType::kNvidia;
        else if (b == "openvino") backend = edgex::BackendType::kOpenVINO;
    }

    // Configure detection task
    edgex::TaskConfig config;
    config.type = edgex::TaskType::kDetection;
    config.engine.model_path = argv[1];
    config.engine.backend = backend;
    config.engine.num_threads = 4;
    config.score_threshold = 0.5f;
    config.input_width = 640;
    config.input_height = 640;

    auto task = edgex::CreateTask(edgex::TaskType::kDetection);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init detection task" << std::endl;
        return 1;
    }

    // Open V4L2 camera
    cv::VideoCapture cap(cam_id, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        // Fallback to default API
        cap.open(cam_id);
    }
    if (!cap.isOpened()) {
        std::cerr << "Failed to open camera " << cam_id << std::endl;
        return 1;
    }

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    std::cout << "Camera opened. Press Ctrl+C to exit." << std::endl;

    bool has_display = false;
    try {
        cv::namedWindow("EdgeX Detection", cv::WINDOW_AUTOSIZE);
        has_display = true;
    } catch (...) {
        std::cout << "No display available, running headless." << std::endl;
    }

    cv::Mat frame;
    int frame_count = 0;
    auto t_start = std::chrono::steady_clock::now();

    while (cap.read(frame)) {
        std::shared_ptr<edgex::BaseResult> result;
        task->Process(frame, result);

        auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(result);
        if (det) {
            // Draw results
            for (const auto& box : det->boxes) {
                cv::rectangle(frame,
                    cv::Point(box.x1, box.y1), cv::Point(box.x2, box.y2),
                    cv::Scalar(0, 255, 0), 2);
                cv::putText(frame, box.label + " " + std::to_string((int)(box.score * 100)) + "%",
                    cv::Point(box.x1, box.y1 - 5), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 1);
            }

            // FPS counter
            frame_count++;
            auto t_now = std::chrono::steady_clock::now();
            float elapsed = std::chrono::duration<float>(t_now - t_start).count();
            if (elapsed >= 2.0f) {
                float fps = frame_count / elapsed;
                std::cout << "\rFPS: " << fps
                          << " | Objects: " << det->boxes.size()
                          << " | Latency: " << det->latency_ms << "ms   " << std::flush;
                frame_count = 0;
                t_start = t_now;
            }
        }

        if (has_display) {
            cv::imshow("EdgeX Detection", frame);
            if (cv::waitKey(1) == 27) break;  // ESC to exit
        }
    }

    std::cout << std::endl;
    return 0;
}
