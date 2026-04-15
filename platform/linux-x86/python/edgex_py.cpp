// Developer: xiaolong.wang
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cstring>
#include <stdexcept>
#include <opencv2/core.hpp>
#include "core/engine.h"
#include "core/task.h"
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "task/segmentation/segmentation.h"

namespace py = pybind11;

// 将 numpy 数组 (H, W, 3) uint8 转换为 cv::Mat 视图。
static cv::Mat numpy_to_mat(py::array_t<uint8_t> arr) {
    auto buf = arr.request();
    if (buf.ndim != 3 || buf.shape[2] != 3)
        throw std::runtime_error("Expected (H, W, 3) uint8 array");
    return cv::Mat(buf.shape[0], buf.shape[1], CV_8UC3, buf.ptr);
}

// 将 cv::Mat 拷贝为 numpy 数组，避免悬垂指针。
static py::array_t<uint8_t> mat_to_numpy(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array_t<uint8_t>({0, 0});
    }
    cv::Mat contiguous = mat.isContinuous() ? mat : mat.clone();
    py::array_t<uint8_t> out({contiguous.rows, contiguous.cols});
    std::memcpy(out.mutable_data(), contiguous.data,
                static_cast<size_t>(contiguous.rows * contiguous.cols));
    return out;
}

PYBIND11_MODULE(edgex, m) {
    m.doc() = "EdgeX-Infer Python binding";
    m.def("version", []() { return "0.1.0"; });

    // BackendType enum
    py::enum_<edgex::BackendType>(m, "Backend")
        .value("CPU", edgex::BackendType::kCPU)
        .value("QUALCOMM", edgex::BackendType::kQualcomm)
        .value("HORIZON", edgex::BackendType::kHorizon)
        .value("ROCKCHIP", edgex::BackendType::kRockchip)
        .value("NVIDIA", edgex::BackendType::kNvidia)
        .value("BLACK_SESAME", edgex::BackendType::kBlackSesame)
        .value("OPENVINO", edgex::BackendType::kOpenVINO);

    // DetBox
    py::class_<edgex::DetBox>(m, "DetBox")
        .def_readonly("x1", &edgex::DetBox::x1)
        .def_readonly("y1", &edgex::DetBox::y1)
        .def_readonly("x2", &edgex::DetBox::x2)
        .def_readonly("y2", &edgex::DetBox::y2)
        .def_readonly("score", &edgex::DetBox::score)
        .def_readonly("class_id", &edgex::DetBox::class_id)
        .def_readonly("label", &edgex::DetBox::label)
        .def("__repr__", [](const edgex::DetBox& b) {
            return "<DetBox " + b.label + " " + std::to_string(b.score) + ">";
        });

    // ClassInfo
    py::class_<edgex::ClassInfo>(m, "ClassInfo")
        .def_readonly("class_id", &edgex::ClassInfo::class_id)
        .def_readonly("score", &edgex::ClassInfo::score)
        .def_readonly("label", &edgex::ClassInfo::label);

    // Detector wrapper
    py::class_<edgex::DetectionResult>(m, "DetectionResult")
        .def_readonly("boxes", &edgex::DetectionResult::boxes)
        .def_readonly("latency_ms", &edgex::DetectionResult::latency_ms);

    py::class_<edgex::ClassificationResult>(m, "ClassificationResult")
        .def_readonly("classes", &edgex::ClassificationResult::classes)
        .def_readonly("latency_ms", &edgex::ClassificationResult::latency_ms);

    // High-level API
    m.def("detect", [](const std::string& model_path, py::array_t<uint8_t> image,
                        edgex::BackendType backend, float conf_threshold) {
        edgex::TaskConfig cfg;
        cfg.type = edgex::TaskType::kDetection;
        cfg.engine.model_path = model_path;
        cfg.engine.backend = backend;
        cfg.engine.num_threads = 4;
        cfg.score_threshold = conf_threshold;
        cfg.input_width = 640;
        cfg.input_height = 640;

        auto task = edgex::CreateTask(edgex::TaskType::kDetection);
        if (!task || !task->Init(cfg))
            throw std::runtime_error("Failed to init detection task");

        cv::Mat mat = numpy_to_mat(image);
        std::shared_ptr<edgex::BaseResult> result;
        if (!task->Process(mat, result) || !result) {
            throw std::runtime_error("Detection inference failed");
        }
        auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(result);
        if (!det) {
            throw std::runtime_error("Detection result type mismatch");
        }
        return *det;
    }, py::arg("model_path"), py::arg("image"),
       py::arg("backend") = edgex::BackendType::kCPU,
       py::arg("conf_threshold") = 0.5f,
       "Run object detection on a numpy image (H,W,3 BGR uint8)");

    m.def("classify", [](const std::string& model_path, py::array_t<uint8_t> image,
                          edgex::BackendType backend) {
        edgex::TaskConfig cfg;
        cfg.type = edgex::TaskType::kClassification;
        cfg.engine.model_path = model_path;
        cfg.engine.backend = backend;
        cfg.engine.num_threads = 4;
        cfg.input_width = 224;
        cfg.input_height = 224;
        cfg.max_results = 5;

        auto task = edgex::CreateTask(edgex::TaskType::kClassification);
        if (!task || !task->Init(cfg))
            throw std::runtime_error("Failed to init classification task");

        cv::Mat mat = numpy_to_mat(image);
        std::shared_ptr<edgex::BaseResult> result;
        if (!task->Process(mat, result) || !result) {
            throw std::runtime_error("Classification inference failed");
        }
        auto cls = std::dynamic_pointer_cast<edgex::ClassificationResult>(result);
        if (!cls) {
            throw std::runtime_error("Classification result type mismatch");
        }
        return *cls;
    }, py::arg("model_path"), py::arg("image"),
       py::arg("backend") = edgex::BackendType::kCPU,
       "Run image classification on a numpy image (H,W,3 BGR uint8)");

    m.def("segment", [](const std::string& model_path, py::array_t<uint8_t> image,
                         edgex::BackendType backend) -> py::array_t<uint8_t> {
        edgex::TaskConfig cfg;
        cfg.type = edgex::TaskType::kSegmentation;
        cfg.engine.model_path = model_path;
        cfg.engine.backend = backend;
        cfg.engine.num_threads = 4;
        cfg.input_width = 512;
        cfg.input_height = 512;

        auto task = edgex::CreateTask(edgex::TaskType::kSegmentation);
        if (!task || !task->Init(cfg))
            throw std::runtime_error("Failed to init segmentation task");

        cv::Mat mat = numpy_to_mat(image);
        std::shared_ptr<edgex::BaseResult> result;
        if (!task->Process(mat, result) || !result) {
            throw std::runtime_error("Segmentation inference failed");
        }
        auto seg = std::dynamic_pointer_cast<edgex::SegmentationResult>(result);
        if (!seg) {
            throw std::runtime_error("Segmentation result type mismatch");
        }
        return mat_to_numpy(seg->mask);
    }, py::arg("model_path"), py::arg("image"),
       py::arg("backend") = edgex::BackendType::kCPU,
       "Run segmentation, returns mask as numpy array (H,W) uint8");
}
