// Developer: xiaolong.wang
/// edgex-infer example: multi-object tracking demo
#include <iostream>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include "core/task.h"
#include "task/tracking/tracking.h"
#include "common/string_utils.h"
#include "common/visualize.h"

namespace {

bool IsTrackingAlgorithm(const std::string& value) {
    return value == "bytetrack" || value == "byte_track" || value == "byte-track" ||
           value == "botsort" || value == "bot_sort" || value == "bot-sort" ||
           value == "ocsort" || value == "oc_sort" || value == "oc-sort";
}

std::string NormalizeAlgorithm(const std::string& value) {
    if (value == "bot_sort" || value == "bot-sort") return "botsort";
    if (value == "oc_sort" || value == "oc-sort") return "ocsort";
    if (value == "byte_track" || value == "byte-track") return "bytetrack";
    return value;
}

bool ParseRepeat(const std::string& value, int& repeat) {
    std::string raw = value;
    const std::string prefix = "repeat=";
    if (raw.rfind(prefix, 0) == 0) {
        raw = raw.substr(prefix.size());
    } else if (raw.rfind("--repeat=", 0) == 0) {
        raw = raw.substr(9);
    } else {
        return false;
    }

    try {
        size_t pos = 0;
        int parsed = std::stoi(raw, &pos);
        if (pos != raw.size() || parsed <= 0) return false;
        repeat = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool EnsureParentDir(const std::string& path) {
    std::filesystem::path output(path);
    auto parent = output.parent_path();
    if (parent.empty()) return true;

    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    return !ec;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: demo_tracking <det_model_path> <input_image_or_video> "
                  << "<output_path> [labels_path|none] [bytetrack|botsort|ocsort] "
                  << "[backend] [repeat=N]"
                  << std::endl;
        std::cerr << "  det_model_path : ONNX detection model, YOLOv8 layout" << std::endl;
        std::cerr << "  input          : image or video path" << std::endl;
        std::cerr << "  output_path    : output image/video path" << std::endl;
        std::cerr << "  labels_path    : optional labels file, pass none to skip" << std::endl;
        std::cerr << "  algorithm      : optional bytetrack | botsort | ocsort" << std::endl;
        std::cerr << "  backend        : optional cpu | qualcomm | horizon | rockchip |"
                  << " nvidia | blacksesame | openvino" << std::endl;
        std::cerr << "  repeat=N       : optional image benchmark loop, default 1" << std::endl;
        return 1;
    }

    std::string labels_path;
    std::string algorithm = "bytetrack";
    edgex::BackendType backend = edgex::BackendType::kCPU;
    int repeat = 1;

    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (edgex::IsBackendName(arg)) {
            backend = edgex::ParseBackend(arg);
        } else if (IsTrackingAlgorithm(arg)) {
            algorithm = NormalizeAlgorithm(arg);
        } else if (ParseRepeat(arg, repeat)) {
            continue;
        } else if (arg != "none" && arg != "skip") {
            labels_path = arg;
        }
    }

    edgex::TaskConfig config;
    config.type = edgex::TaskType::kTracking;
    config.engine.model_path = argv[1];
    config.engine.backend = backend;
    config.engine.num_threads = 4;
    config.input_width = 640;
    config.input_height = 640;
    config.labels_path = labels_path;
    config.score_threshold = 0.5f;
    config.nms_threshold = 0.45f;
    config.max_results = 100;
    config.options = {
        {"algorithm", algorithm},
        {"track_high_threshold", "0.5"},
        {"track_low_threshold", "0.1"},
        {"new_track_threshold", "0.6"},
        {"match_threshold", "0.5"},
        {"second_match_threshold", "0.3"},
        {"max_age", "30"},
        {"min_hits", "1"}
    };

    auto task = edgex::CreateTask(edgex::TaskType::kTracking);
    if (!task || !task->Init(config)) {
        std::cerr << "Failed to init tracking task" << std::endl;
        return 1;
    }

    std::string input_path = argv[2];
    std::string output_path = argv[3];

    cv::Mat image = cv::imread(input_path);
    if (!image.empty()) {
        std::shared_ptr<edgex::TrackingResult> tracking;
        double total_latency = 0.0;
        for (int i = 0; i < repeat; ++i) {
            std::shared_ptr<edgex::BaseResult> base;
            if (!task->Process(image, base)) {
                std::cerr << "Tracking failed at repeat frame " << i << std::endl;
                return 1;
            }
            tracking = std::dynamic_pointer_cast<edgex::TrackingResult>(base);
            if (!tracking) {
                std::cerr << "Unexpected tracking result type" << std::endl;
                return 1;
            }
            total_latency += tracking->latency_ms;
        }

        std::cout << "Tracking(" << tracking->algorithm << ") frame="
                  << tracking->frame_id << " tracks=" << tracking->tracks.size()
                  << " repeat=" << repeat
                  << " latency: " << (total_latency / repeat) << " ms" << std::endl;
        for (const auto& track : tracking->tracks) {
            std::cout << "  id=" << track.track_id << " [" << track.label
                      << "] score=" << track.score << " box=("
                      << track.x1 << "," << track.y1 << ","
                      << track.x2 << "," << track.y2 << ")" << std::endl;
        }

        if (!EnsureParentDir(output_path)) {
            std::cerr << "Failed to create output directory for: " << output_path << std::endl;
            return 1;
        }

        cv::Mat vis = edgex::VisualizeTracking(image, *tracking);
        if (!cv::imwrite(output_path, vis)) {
            std::cerr << "Failed to save output image: " << output_path << std::endl;
            return 1;
        }
        std::cout << "  Output saved to: " << output_path << std::endl;
        return 0;
    }

    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open input as image or video: " << input_path << std::endl;
        return 1;
    }

    int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) fps = 25.0;

    if (!EnsureParentDir(output_path)) {
        std::cerr << "Failed to create output directory for: " << output_path << std::endl;
        return 1;
    }

    cv::VideoWriter writer(
        output_path,
        cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
        fps,
        cv::Size(width, height));
    if (!writer.isOpened()) {
        std::cerr << "Failed to open output video: " << output_path << std::endl;
        return 1;
    }

    int frames = 0;
    double total_latency = 0.0;
    cv::Mat frame;
    while (cap.read(frame)) {
        std::shared_ptr<edgex::BaseResult> base;
        if (!task->Process(frame, base)) {
            std::cerr << "Tracking failed at frame " << frames << std::endl;
            return 1;
        }
        auto tracking = std::dynamic_pointer_cast<edgex::TrackingResult>(base);
        cv::Mat vis = edgex::VisualizeTracking(frame, *tracking);
        writer.write(vis);
        total_latency += tracking->latency_ms;
        frames++;
    }

    std::cout << "Tracking(" << algorithm << ") frames=" << frames
              << " avg_latency: " << (frames > 0 ? total_latency / frames : 0.0)
              << " ms" << std::endl;
    std::cout << "  Output saved to: " << output_path << std::endl;
    return 0;
}
