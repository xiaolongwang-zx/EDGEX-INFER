/**
 * @file detection_task.cpp
 * @brief Ultralytics YOLO 目标检测任务实现。
 *
 * 支持 YOLOv8/YOLO11 风格的中心点检测输出
 * [1, 4+num_classes, num_boxes] / [1, num_boxes, 4+num_classes]，
 * 同时支持 YOLO26 end-to-end 输出 [1, max_det, 6]：
 * [x1, y1, x2, y2, score, class_id]。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 * @note 作者简介：EdgeX-Infer 项目开发者，负责模型后处理、后端集成与
 *       benchmark 工具链维护。
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/detection/detection.h"
#include "common/image_utils.h"
#include "common/io_utils.h"
#include "common/tensor_utils.h"

#include <opencv2/dnn.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <string>
#include <vector>

namespace edgex {

namespace {

enum class DetectionOutputLayout {
    kAuto,
    kYoloCenter,
    kYoloEndToEnd,
};

/**
 * @brief 将字符串转换为小写。
 * @param value 输入字符串。
 * @return 转换为小写后的字符串。
 */
std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

/**
 * @brief 将配置中的输出布局名称解析为检测后处理布局枚举。
 * @param value 配置字符串，例如 "yolo11"、"yolo26" 或 "end2end"。
 * @return 解析后的 DetectionOutputLayout；未知字符串返回 kAuto。
 */
DetectionOutputLayout ParseLayout(const std::string& value) {
    std::string v = ToLower(value);
    if (v == "yolo_end2end" || v == "yolo_end_to_end" ||
        v == "end2end" || v == "end_to_end" || v == "yolo26") {
        return DetectionOutputLayout::kYoloEndToEnd;
    }
    if (v == "yolo_center" || v == "yolov8" || v == "yolo11" ||
        v == "yoloe" || v == "center") {
        return DetectionOutputLayout::kYoloCenter;
    }
    return DetectionOutputLayout::kAuto;
}

/**
 * @brief 将检测框裁剪到原始图像范围内。
 * @param x1 检测框左上角 x 坐标。
 * @param y1 检测框左上角 y 坐标。
 * @param x2 检测框右下角 x 坐标。
 * @param y2 检测框右下角 y 坐标。
 * @param image_w 原始图像宽度。
 * @param image_h 原始图像高度。
 * @return 裁剪后的 OpenCV 矩形，格式为 x、y、width、height。
 */
cv::Rect2f ClipBox(float x1, float y1, float x2, float y2,
                   int image_w, int image_h) {
    x1 = std::max(0.0f, std::min(x1, static_cast<float>(image_w)));
    y1 = std::max(0.0f, std::min(y1, static_cast<float>(image_h)));
    x2 = std::max(0.0f, std::min(x2, static_cast<float>(image_w)));
    y2 = std::max(0.0f, std::min(y2, static_cast<float>(image_h)));
    return {x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1)};
}

/**
 * @brief 判断检测输出是否更像 end-to-end YOLO 输出。
 * @param rows 输出按候选框展开后的行数。
 * @param cols 每个候选框的字段数。
 * @param channels_first 原始输出是否为 [1, channels, boxes] 布局。
 * @param requested 用户或 manifest 显式指定的输出布局。
 * @return 应按 end-to-end 格式解析返回 true，否则返回 false。
 */
bool IsLikelyEndToEnd(int rows, int cols, bool channels_first,
                      DetectionOutputLayout requested) {
    if (requested == DetectionOutputLayout::kYoloEndToEnd) return true;
    if (requested == DetectionOutputLayout::kYoloCenter) return false;
    // A 2-class YOLOv8-style head can also have 6 columns, but it normally has
    // thousands of rows and often appears as [1, 6, N].
    return cols == 6 && rows <= 1000 && !channels_first;
}

}  // namespace

class DetectionTask : public TaskBase {
public:
    /**
     * @brief 初始化检测任务，加载推理后端并读取阈值、标签和后处理配置。
     * @param config 任务配置，包含模型路径、后端类型、输入尺寸和可选参数。
     * @return 初始化成功返回 true；后端创建或模型加载失败返回 false。
     */
    bool Init(const TaskConfig& config) override {
        config_ = config;
        engine_ = CreateEngine(config.engine.backend);
        if (!engine_ || !engine_->Init(config.engine)) return false;

        if (!config.labels_path.empty()) {
            labels_ = LoadLabels(config.labels_path);
        }
        if (config.input_width > 0) input_w_ = config.input_width;
        if (config.input_height > 0) input_h_ = config.input_height;
        if (config.nms_threshold >= 0.0f) nms_threshold_ = config.nms_threshold;
        if (config.max_results > 0) max_results_ = config.max_results;
        if (config.score_threshold >= 0.0f) score_threshold_ = config.score_threshold;

        for (const auto& opt : config.options) {
            if (opt.first == "postprocess" || opt.first == "output_layout" ||
                opt.first == "algorithm" || opt.first == "model_family") {
                output_layout_ = ParseLayout(opt.second);
            }
        }
        return true;
    }

    /**
     * @brief 返回当前任务类型。
     * @return TaskType::kDetection。
     */
    TaskType Type() const override { return TaskType::kDetection; }

    /**
     * @brief 对输入图像执行一次检测推理。
     * @param input 输入 BGR 图像。
     * @param result 输出检测结果，成功时写入 DetectionResult。
     * @return 推理和后处理成功返回 true；输入为空或后端执行失败返回 false。
     */
    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        if (input.empty()) return false;
        auto t0 = std::chrono::high_resolution_clock::now();

        cv::Mat rgb;
        cv::cvtColor(input, rgb, cv::COLOR_BGR2RGB);

        cv::Mat letterboxed;
        auto lb = Letterbox(rgb, letterboxed, input_w_, input_h_);

        cv::Mat blob = cv::dnn::blobFromImage(letterboxed, 1.0 / 255.0,
                                               cv::Size(input_w_, input_h_),
                                               cv::Scalar(), false, false);

        TensorBuffer input_tensor = MatToTensorBuffer(blob, "input");
        if (!engine_->SetInput(0, input_tensor)) return false;
        if (!engine_->Run()) return false;

        TensorBuffer output_tensor;
        if (!engine_->GetOutput(0, output_tensor)) return false;

        cv::Mat output;
        if (!TensorBufferToMat(output_tensor, output)) return false;
        PostProcessYOLO(output, input.cols, input.rows, lb, result);

        auto t1 = std::chrono::high_resolution_clock::now();
        if (result) {
            result->latency_ms =
                std::chrono::duration<float, std::milli>(t1 - t0).count();
        }
        return true;
    }

private:
    /**
     * @brief 根据输出布局自动选择 YOLO 中心点或 end-to-end 后处理。
     * @param output 推理输出张量。
     * @param orig_w 原始图像宽度。
     * @param orig_h 原始图像高度。
     * @param lb Letterbox 缩放和填充信息。
     * @param result 输出检测结果指针。
     */
    void PostProcessYOLO(const cv::Mat& output, int orig_w, int orig_h,
                         const LetterboxInfo& lb,
                         std::shared_ptr<BaseResult>& result);
    /**
     * @brief 解析 YOLOv8/YOLO11 中心点格式检测输出。
     * @param out_rows 已转换为 [num_boxes, 4+num_classes] 的输出矩阵。
     * @param rows 候选框数量。
     * @param cols 每个候选框的字段数。
     * @param orig_w 原始图像宽度。
     * @param orig_h 原始图像高度。
     * @param lb Letterbox 缩放和填充信息。
     * @param boxes 输出候选框列表。
     * @param scores 输出候选框置信度列表。
     * @param class_ids 输出候选框类别 ID 列表。
     */
    void DecodeYoloCenter(const cv::Mat& out_rows, int rows, int cols,
                          int orig_w, int orig_h, const LetterboxInfo& lb,
                          std::vector<cv::Rect2f>& boxes,
                          std::vector<float>& scores,
                          std::vector<int>& class_ids) const;
    /**
     * @brief 解析 YOLO26 end-to-end 格式检测输出。
     * @param out_rows 已转换为 [max_det, 6] 的输出矩阵。
     * @param rows 候选框数量。
     * @param orig_w 原始图像宽度。
     * @param orig_h 原始图像高度。
     * @param lb Letterbox 缩放和填充信息。
     * @param boxes 输出候选框列表。
     * @param scores 输出候选框置信度列表。
     * @param class_ids 输出候选框类别 ID 列表。
     */
    void DecodeYoloEndToEnd(const cv::Mat& out_rows, int rows,
                            int orig_w, int orig_h, const LetterboxInfo& lb,
                            std::vector<cv::Rect2f>& boxes,
                            std::vector<float>& scores,
                            std::vector<int>& class_ids) const;
    /**
     * @brief 对候选框执行 NMS 并写入检测结果。
     * @param boxes 候选框列表。
     * @param scores 候选框置信度列表。
     * @param class_ids 候选框类别 ID 列表。
     * @param det_result 输出检测结果对象。
     */
    void EmitDetections(const std::vector<cv::Rect2f>& boxes,
                        const std::vector<float>& scores,
                        const std::vector<int>& class_ids,
                        DetectionResult& det_result) const;

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    int input_w_ = 640;
    int input_h_ = 640;
    float score_threshold_ = 0.5f;
    float nms_threshold_ = 0.45f;
    int max_results_ = -1;
    DetectionOutputLayout output_layout_ = DetectionOutputLayout::kAuto;
};

void DetectionTask::PostProcessYOLO(const cv::Mat& output,
                                    int orig_w, int orig_h,
                                    const LetterboxInfo& lb,
                                    std::shared_ptr<BaseResult>& result) {
    auto det_result = std::make_shared<DetectionResult>();
    if (output.dims != 3) {
        result = det_result;
        return;
    }

    int rows = output.size[1];
    int cols = output.size[2];
    bool channels_first = output.size[1] < output.size[2];
    if (channels_first) {
        rows = output.size[2];
        cols = output.size[1];
    }

    cv::Mat out_rows;
    cv::Mat out_2d = output.reshape(1, {output.size[1], output.size[2]});
    if (channels_first) {
        cv::transpose(out_2d, out_rows);
    } else {
        out_rows = out_2d;
    }

    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    if (IsLikelyEndToEnd(rows, cols, channels_first, output_layout_)) {
        DecodeYoloEndToEnd(out_rows, rows, orig_w, orig_h, lb,
                           boxes, scores, class_ids);
    } else {
        DecodeYoloCenter(out_rows, rows, cols, orig_w, orig_h, lb,
                         boxes, scores, class_ids);
    }

    EmitDetections(boxes, scores, class_ids, *det_result);
    result = det_result;
}

void DetectionTask::DecodeYoloCenter(const cv::Mat& out_rows,
                                     int rows, int cols,
                                     int orig_w, int orig_h,
                                     const LetterboxInfo& lb,
                                     std::vector<cv::Rect2f>& boxes,
                                     std::vector<float>& scores,
                                     std::vector<int>& class_ids) const {
    int num_classes = cols - 4;
    if (num_classes <= 0) return;

    for (int i = 0; i < rows; ++i) {
        const float* row = out_rows.ptr<float>(i);
        float cx = row[0], cy = row[1], w = row[2], h = row[3];

        int best_cls = 0;
        float best_score = row[4];
        for (int c = 1; c < num_classes; ++c) {
            if (row[4 + c] > best_score) {
                best_score = row[4 + c];
                best_cls = c;
            }
        }
        if (best_score < score_threshold_) continue;

        auto box = ClipBox((cx - w / 2.0f - lb.pad_w) / lb.scale,
                           (cy - h / 2.0f - lb.pad_h) / lb.scale,
                           (cx + w / 2.0f - lb.pad_w) / lb.scale,
                           (cy + h / 2.0f - lb.pad_h) / lb.scale,
                           orig_w, orig_h);
        if (box.width <= 1.0f || box.height <= 1.0f) continue;

        boxes.push_back(box);
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }
}

void DetectionTask::DecodeYoloEndToEnd(const cv::Mat& out_rows,
                                       int rows,
                                       int orig_w, int orig_h,
                                       const LetterboxInfo& lb,
                                       std::vector<cv::Rect2f>& boxes,
                                       std::vector<float>& scores,
                                       std::vector<int>& class_ids) const {
    for (int i = 0; i < rows; ++i) {
        const float* row = out_rows.ptr<float>(i);
        float score = row[4];
        if (score < score_threshold_) continue;

        int class_id = static_cast<int>(std::round(row[5]));
        if (class_id < 0) continue;

        auto box = ClipBox((row[0] - lb.pad_w) / lb.scale,
                           (row[1] - lb.pad_h) / lb.scale,
                           (row[2] - lb.pad_w) / lb.scale,
                           (row[3] - lb.pad_h) / lb.scale,
                           orig_w, orig_h);
        if (box.width <= 1.0f || box.height <= 1.0f) continue;

        boxes.push_back(box);
        scores.push_back(score);
        class_ids.push_back(class_id);
    }
}

void DetectionTask::EmitDetections(const std::vector<cv::Rect2f>& boxes,
                                   const std::vector<float>& scores,
                                   const std::vector<int>& class_ids,
                                   DetectionResult& det_result) const {
    auto keep = NMS(boxes, scores, nms_threshold_);
    if (max_results_ > 0 && static_cast<int>(keep.size()) > max_results_) {
        keep.resize(max_results_);
    }

    for (int idx : keep) {
        DetBox box;
        box.x1 = boxes[idx].x;
        box.y1 = boxes[idx].y;
        box.x2 = boxes[idx].x + boxes[idx].width;
        box.y2 = boxes[idx].y + boxes[idx].height;
        box.score = scores[idx];
        box.class_id = class_ids[idx];
        box.label = (class_ids[idx] < static_cast<int>(labels_.size()))
                        ? labels_[class_ids[idx]] : std::to_string(class_ids[idx]);
        det_result.boxes.push_back(box);
    }
}

EDGEX_REGISTER_TASK(TaskType::kDetection, DetectionTask);

}  // namespace edgex
