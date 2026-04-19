/**
 * @file ocr_task.cpp
 * @brief CPU-runnable OCR task implementation for DB/DBNet detection and CTC text recognition.
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/ocr/ocr.h"
#include "common/image_utils.h"
#include "common/io_utils.h"
#include "common/tensor_utils.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace edgex {

namespace {

constexpr float kPi = 3.14159265358979323846f;

enum class DetAlgorithm {
    kDB,
    kEAST,
};

using Options = std::unordered_map<std::string, std::string>;

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

Options MakeOptions(const TaskConfig& config) {
    Options options;
    for (const auto& kv : config.options) {
        options[ToLower(kv.first)] = kv.second;
    }
    return options;
}

std::string GetOption(const Options& options,
                      const std::string& key,
                      const std::string& default_value = std::string()) {
    auto it = options.find(ToLower(key));
    return it == options.end() ? default_value : it->second;
}

int GetIntOption(const Options& options, const std::string& key, int default_value) {
    auto value = GetOption(options, key);
    if (value.empty()) return default_value;
    try {
        return std::stoi(value);
    } catch (...) {
        return default_value;
    }
}

float GetFloatOption(const Options& options, const std::string& key, float default_value) {
    auto value = GetOption(options, key);
    if (value.empty()) return default_value;
    try {
        return std::stof(value);
    } catch (...) {
        return default_value;
    }
}

bool GetBoolOption(const Options& options, const std::string& key, bool default_value) {
    auto value = ToLower(GetOption(options, key));
    if (value.empty()) return default_value;
    if (value == "1" || value == "true" || value == "yes" || value == "on") return true;
    if (value == "0" || value == "false" || value == "no" || value == "off") return false;
    return default_value;
}

std::vector<float> ParseFloatList(const std::string& value,
                                  const std::vector<float>& fallback,
                                  size_t expected_size) {
    if (value.empty()) return fallback;

    std::vector<float> parsed;
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        try {
            parsed.push_back(std::stof(item));
        } catch (...) {
            return fallback;
        }
    }

    if (parsed.size() == 1 && expected_size > 1) {
        parsed.resize(expected_size, parsed.front());
    }
    return parsed.size() == expected_size ? parsed : fallback;
}

DetAlgorithm ParseDetAlgorithm(const Options& options) {
    auto name = ToLower(GetOption(options, "det_algorithm",
                                  GetOption(options, "algorithm", "db")));
    if (name == "east") return DetAlgorithm::kEAST;
    return DetAlgorithm::kDB;
}

cv::Mat EnsureBgr(const cv::Mat& input) {
    if (input.channels() == 3) return input;

    cv::Mat bgr;
    if (input.channels() == 1) {
        cv::cvtColor(input, bgr, cv::COLOR_GRAY2BGR);
    } else if (input.channels() == 4) {
        cv::cvtColor(input, bgr, cv::COLOR_BGRA2BGR);
    } else {
        bgr = input.clone();
    }
    return bgr;
}

cv::Mat MakeRgbBlob(const cv::Mat& bgr,
                    int input_w,
                    int input_h,
                    const std::vector<float>& mean,
                    const std::vector<float>& std_values) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(input_w, input_h));

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    std::vector<cv::Mat> channels;
    cv::split(rgb, channels);
    for (int c = 0; c < 3; ++c) {
        channels[c] = (channels[c] - mean[c]) / std_values[c];
    }
    cv::merge(channels, rgb);

    return cv::dnn::blobFromImage(rgb, 1.0, cv::Size(input_w, input_h),
                                  cv::Scalar(), false, false);
}

cv::Mat MakeGrayBlob(const cv::Mat& bgr, int input_w, int input_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(input_w, input_h));

    cv::Mat gray;
    cv::cvtColor(resized, gray, cv::COLOR_BGR2GRAY);
    return cv::dnn::blobFromImage(gray, 1.0 / 127.5, cv::Size(input_w, input_h),
                                  cv::Scalar(127.5), false, false);
}

float Distance(const cv::Point2f& a, const cv::Point2f& b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

std::vector<cv::Point2f> OrderPointsClockwise(const std::vector<cv::Point2f>& points) {
    std::vector<cv::Point2f> ordered(4);
    if (points.size() != 4) return points;

    auto sum_cmp = [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x + a.y < b.x + b.y;
    };
    auto diff_cmp = [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.y - a.x < b.y - b.x;
    };

    ordered[0] = *std::min_element(points.begin(), points.end(), sum_cmp);
    ordered[2] = *std::max_element(points.begin(), points.end(), sum_cmp);
    ordered[1] = *std::min_element(points.begin(), points.end(), diff_cmp);
    ordered[3] = *std::max_element(points.begin(), points.end(), diff_cmp);
    return ordered;
}

std::vector<cv::Point2f> RotatedRectPoints(const cv::RotatedRect& rect) {
    cv::Point2f raw[4];
    rect.points(raw);
    std::vector<cv::Point2f> points(raw, raw + 4);
    return OrderPointsClockwise(points);
}

std::vector<cv::Point2f> MinAreaBox(const std::vector<cv::Point>& contour) {
    if (contour.size() < 3) return {};
    return RotatedRectPoints(cv::minAreaRect(contour));
}

std::vector<cv::Point2f> ExpandBox(const std::vector<cv::Point2f>& box,
                                   float unclip_ratio) {
    if (box.size() != 4) return box;

    float area = static_cast<float>(std::abs(cv::contourArea(box)));
    float perimeter = static_cast<float>(cv::arcLength(box, true));
    if (area <= 0.0f || perimeter <= 0.0f) return box;

    float distance = area * unclip_ratio / perimeter;
    cv::RotatedRect rect = cv::minAreaRect(box);
    rect.size.width += 2.0f * distance;
    rect.size.height += 2.0f * distance;
    return RotatedRectPoints(rect);
}

float MinSideLength(const std::vector<cv::Point2f>& box) {
    if (box.size() != 4) return 0.0f;
    float w = std::min(Distance(box[0], box[1]), Distance(box[2], box[3]));
    float h = std::min(Distance(box[0], box[3]), Distance(box[1], box[2]));
    return std::min(w, h);
}

cv::Point2f ClipPoint(const cv::Point2f& p, int width, int height) {
    return {
        std::max(0.0f, std::min(p.x, static_cast<float>(std::max(0, width - 1)))),
        std::max(0.0f, std::min(p.y, static_cast<float>(std::max(0, height - 1))))
    };
}

float BoxScore(const cv::Mat& prob_map, const std::vector<cv::Point>& contour) {
    if (contour.empty()) return 0.0f;

    cv::Mat mask = cv::Mat::zeros(prob_map.size(), CV_8UC1);
    std::vector<std::vector<cv::Point>> contours{contour};
    cv::fillPoly(mask, contours, cv::Scalar(255));
    return static_cast<float>(cv::mean(prob_map, mask)[0]);
}

cv::Rect2f BoundingRect2f(const std::vector<cv::Point2f>& points) {
    if (points.empty()) return {};

    float min_x = points.front().x;
    float min_y = points.front().y;
    float max_x = points.front().x;
    float max_y = points.front().y;
    for (const auto& point : points) {
        min_x = std::min(min_x, point.x);
        min_y = std::min(min_y, point.y);
        max_x = std::max(max_x, point.x);
        max_y = std::max(max_y, point.y);
    }
    return {min_x, min_y, max_x - min_x, max_y - min_y};
}

void SortTextBlocks(std::vector<TextBlock>& blocks) {
    std::sort(blocks.begin(), blocks.end(), [](const TextBlock& a, const TextBlock& b) {
        auto rect_a = cv::boundingRect(a.polygon);
        auto rect_b = cv::boundingRect(b.polygon);
        int row_tolerance = std::max(8, std::min(rect_a.height, rect_b.height) / 2);
        if (std::abs(rect_a.y - rect_b.y) > row_tolerance) {
            return rect_a.y < rect_b.y;
        }
        return rect_a.x < rect_b.x;
    });
}

std::vector<TextBlock> ApplyBlockNms(const std::vector<TextBlock>& blocks,
                                     float nms_threshold,
                                     int max_results) {
    if (blocks.empty()) return {};
    if (nms_threshold < 0.0f || nms_threshold >= 1.0f) {
        std::vector<TextBlock> sorted = blocks;
        SortTextBlocks(sorted);
        if (max_results > 0 && static_cast<int>(sorted.size()) > max_results) {
            sorted.resize(max_results);
        }
        return sorted;
    }

    std::vector<cv::Rect2f> rects;
    std::vector<float> scores;
    rects.reserve(blocks.size());
    scores.reserve(blocks.size());
    for (const auto& block : blocks) {
        rects.push_back(BoundingRect2f(block.polygon));
        scores.push_back(block.confidence);
    }

    std::vector<int> keep = NMS(rects, scores, nms_threshold);
    if (max_results > 0 && static_cast<int>(keep.size()) > max_results) {
        keep.resize(max_results);
    }

    std::vector<TextBlock> filtered;
    filtered.reserve(keep.size());
    for (int index : keep) {
        filtered.push_back(blocks[index]);
    }
    SortTextBlocks(filtered);
    return filtered;
}

bool ExtractDbProbabilityMap(const cv::Mat& output, cv::Mat& prob_map) {
    if (output.empty()) return false;

    if (output.dims == 4) {
        int n = output.size[0];
        int c = output.size[1];
        int h = output.size[2];
        int w = output.size[3];
        if (n >= 1 && c >= 1 && h > 0 && w > 0) {
            prob_map = cv::Mat(h, w, CV_32F,
                               const_cast<float*>(output.ptr<float>(0, 0))).clone();
            return true;
        }

        if (n >= 1 && output.size[3] == 1 && output.size[1] > 0 && output.size[2] > 0) {
            h = output.size[1];
            w = output.size[2];
            prob_map = cv::Mat(h, w, CV_32F);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    int idx[] = {0, y, x, 0};
                    prob_map.at<float>(y, x) = output.at<float>(idx);
                }
            }
            return true;
        }
    }

    if (output.dims == 3) {
        if (output.size[0] == 1) {
            int h = output.size[1];
            int w = output.size[2];
            prob_map = cv::Mat(h, w, CV_32F,
                               const_cast<float*>(output.ptr<float>(0))).clone();
            return true;
        }

        if (output.size[2] == 1) {
            int h = output.size[0];
            int w = output.size[1];
            prob_map = cv::Mat(h, w, CV_32F);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    int idx[] = {y, x, 0};
                    prob_map.at<float>(y, x) = output.at<float>(idx);
                }
            }
            return true;
        }
    }

    if (output.dims == 2) {
        output.convertTo(prob_map, CV_32F);
        return true;
    }

    return false;
}

int ChannelCount(const cv::Mat& output) {
    return output.dims == 4 ? output.size[1] : 0;
}

cv::Mat GetRotateCropImage(const cv::Mat& bgr,
                           const std::vector<cv::Point2f>& polygon) {
    if (polygon.size() != 4) {
        cv::Rect rect = cv::boundingRect(polygon) & cv::Rect(0, 0, bgr.cols, bgr.rows);
        return rect.empty() ? cv::Mat() : bgr(rect).clone();
    }

    auto points = OrderPointsClockwise(polygon);
    float crop_w = std::max(Distance(points[0], points[1]), Distance(points[2], points[3]));
    float crop_h = std::max(Distance(points[0], points[3]), Distance(points[1], points[2]));
    int width = std::max(1, static_cast<int>(std::round(crop_w)));
    int height = std::max(1, static_cast<int>(std::round(crop_h)));

    std::vector<cv::Point2f> dst_points = {
        {0.0f, 0.0f},
        {static_cast<float>(width - 1), 0.0f},
        {static_cast<float>(width - 1), static_cast<float>(height - 1)},
        {0.0f, static_cast<float>(height - 1)}
    };

    cv::Mat transform = cv::getPerspectiveTransform(points, dst_points);
    cv::Mat crop;
    cv::warpPerspective(bgr, crop, transform, cv::Size(width, height),
                        cv::INTER_CUBIC, cv::BORDER_REPLICATE);

    if (crop.rows >= crop.cols * 1.5) {
        cv::Mat rotated;
        cv::rotate(crop, rotated, cv::ROTATE_90_CLOCKWISE);
        crop = rotated;
    }
    return crop;
}

}  // namespace

class OCRTask : public TaskBase {
public:
    bool Init(const TaskConfig& config) override {
        config_ = config;
        options_ = MakeOptions(config);

        det_algorithm_ = ParseDetAlgorithm(options_);
        auto mode = ToLower(GetOption(options_, "mode", "pipeline"));

        std::string det_model_path = GetOption(options_, "det_model_path", config.engine.model_path);
        std::string rec_model_path = GetOption(options_, "rec_model_path",
                                               GetOption(options_, "recognition_model_path"));

        if (mode == "rec" || mode == "recognition") {
            enable_det_ = false;
            enable_rec_ = true;
            if (rec_model_path.empty()) rec_model_path = config.engine.model_path;
        } else if (mode == "det" || mode == "detect" || mode == "detection") {
            enable_det_ = true;
            enable_rec_ = false;
        } else {
            enable_det_ = !det_model_path.empty();
            enable_rec_ = !rec_model_path.empty();
        }

        if (!enable_det_ && !enable_rec_) return false;

        det_input_w_ = config.input_width > 0 ? config.input_width : det_input_w_;
        det_input_h_ = config.input_height > 0 ? config.input_height : det_input_h_;
        det_input_w_ = GetIntOption(options_, "det_input_width", det_input_w_);
        det_input_h_ = GetIntOption(options_, "det_input_height", det_input_h_);
        rec_input_w_ = GetIntOption(options_, "rec_input_width", rec_input_w_);
        rec_input_h_ = GetIntOption(options_, "rec_input_height", rec_input_h_);
        rec_channels_ = GetIntOption(options_, "rec_channels", rec_channels_);
        east_stride_ = GetFloatOption(options_, "east_stride", east_stride_);

        if (det_input_w_ <= 0 || det_input_h_ <= 0 ||
            rec_input_w_ <= 0 || rec_input_h_ <= 0 ||
            (rec_channels_ != 1 && rec_channels_ != 3)) {
            return false;
        }

        det_binary_threshold_ = GetFloatOption(options_, "det_binary_threshold",
            GetFloatOption(options_, "det_db_threshold", det_binary_threshold_));
        det_box_threshold_ = config.score_threshold >= 0.0f ? config.score_threshold
                                                            : det_box_threshold_;
        det_box_threshold_ = GetFloatOption(options_, "det_box_threshold", det_box_threshold_);
        rec_score_threshold_ = GetFloatOption(options_, "rec_score_threshold",
                                              rec_score_threshold_);
        unclip_ratio_ = GetFloatOption(options_, "det_unclip_ratio", unclip_ratio_);
        min_box_size_ = GetFloatOption(options_, "det_min_box_size", min_box_size_);
        nms_threshold_ = config.nms_threshold >= 0.0f ? config.nms_threshold : nms_threshold_;
        nms_threshold_ = GetFloatOption(options_, "nms_threshold", nms_threshold_);
        max_results_ = config.max_results > 0 ? config.max_results : max_results_;
        max_results_ = GetIntOption(options_, "max_results", max_results_);
        det_dilate_ = GetBoolOption(options_, "det_dilate", det_dilate_);

        det_mean_ = ParseFloatList(GetOption(options_, "det_mean"), det_mean_, 3);
        det_std_ = ParseFloatList(GetOption(options_, "det_std"), det_std_, 3);
        rec_mean_ = ParseFloatList(GetOption(options_, "rec_mean"), rec_mean_, 3);
        rec_std_ = ParseFloatList(GetOption(options_, "rec_std"), rec_std_, 3);

        ctc_blank_index_ = GetIntOption(options_, "ctc_blank_index", ctc_blank_index_);
        ctc_dict_offset_ = GetIntOption(options_, "ctc_dict_offset", ctc_dict_offset_);
        ctc_merge_repeated_ = GetBoolOption(options_, "ctc_merge_repeated",
                                            ctc_merge_repeated_);

        std::string dict_path = GetOption(options_, "rec_char_dict_path",
                                          GetOption(options_, "dict_path", config.labels_path));
        if (!dict_path.empty()) {
            char_dict_ = LoadLabels(dict_path);
        }

        if (enable_det_) {
            EngineConfig det_config = config.engine;
            det_config.model_path = det_model_path;
            det_engine_ = CreateEngine(det_config.backend);
            if (!det_engine_ || !det_engine_->Init(det_config)) return false;
        }

        if (enable_rec_) {
            EngineConfig rec_config = config.engine;
            rec_config.model_path = rec_model_path;
            rec_engine_ = CreateEngine(rec_config.backend);
            if (!rec_engine_ || !rec_engine_->Init(rec_config)) return false;
        }

        return true;
    }

    TaskType Type() const override { return TaskType::kOCR; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        if (input.empty()) return false;
        auto t0 = std::chrono::high_resolution_clock::now();

        cv::Mat bgr = EnsureBgr(input);
        auto ocr_result = std::make_shared<OCRResult>();

        if (enable_det_) {
            if (!DetectText(bgr, ocr_result->blocks)) return false;
        } else {
            TextBlock block;
            block.polygon = {
                {0.0f, 0.0f},
                {static_cast<float>(bgr.cols - 1), 0.0f},
                {static_cast<float>(bgr.cols - 1), static_cast<float>(bgr.rows - 1)},
                {0.0f, static_cast<float>(bgr.rows - 1)}
            };
            block.confidence = 1.0f;
            ocr_result->blocks.push_back(std::move(block));
        }

        if (enable_rec_ && !RecognizeText(bgr, ocr_result->blocks)) return false;

        auto t1 = std::chrono::high_resolution_clock::now();
        ocr_result->latency_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        result = ocr_result;
        return true;
    }

private:
    struct CtcLayout {
        int time_steps = 0;
        int classes = 0;
        int layout = 0;
    };

    struct CtcDecodeResult {
        std::string text;
        float confidence = 0.0f;
    };

    bool DetectText(const cv::Mat& bgr, std::vector<TextBlock>& blocks) {
        return det_algorithm_ == DetAlgorithm::kEAST
                   ? DetectTextEast(bgr, blocks)
                   : DetectTextDb(bgr, blocks);
    }

    bool DetectTextDb(const cv::Mat& bgr, std::vector<TextBlock>& blocks) {
        cv::Mat blob = MakeRgbBlob(bgr, det_input_w_, det_input_h_, det_mean_, det_std_);
        TensorBuffer input_tensor = MatToTensorBuffer(blob, "input");
        if (!det_engine_->SetInput(0, input_tensor)) return false;
        if (!det_engine_->Run()) return false;

        TensorBuffer output_tensor;
        if (!det_engine_->GetOutput(0, output_tensor)) return false;

        cv::Mat output;
        if (!TensorBufferToMat(output_tensor, output)) return false;

        cv::Mat prob_map;
        if (!ExtractDbProbabilityMap(output, prob_map)) return false;

        cv::Mat bitmap;
        cv::threshold(prob_map, bitmap, det_binary_threshold_, 255.0, cv::THRESH_BINARY);
        bitmap.convertTo(bitmap, CV_8UC1);
        if (det_dilate_) {
            cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
            cv::dilate(bitmap, bitmap, kernel);
        }

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

        std::vector<TextBlock> candidates;
        float scale_x = static_cast<float>(bgr.cols) / static_cast<float>(prob_map.cols);
        float scale_y = static_cast<float>(bgr.rows) / static_cast<float>(prob_map.rows);

        for (const auto& contour : contours) {
            if (contour.size() < 3) continue;

            float score = BoxScore(prob_map, contour);
            if (score < det_box_threshold_) continue;

            auto box = MinAreaBox(contour);
            if (box.size() != 4) continue;

            box = ExpandBox(box, unclip_ratio_);
            box = OrderPointsClockwise(box);

            TextBlock block;
            block.confidence = score;
            block.polygon.reserve(4);
            for (auto point : box) {
                point.x *= scale_x;
                point.y *= scale_y;
                block.polygon.push_back(ClipPoint(point, bgr.cols, bgr.rows));
            }

            if (MinSideLength(block.polygon) < min_box_size_) continue;
            candidates.push_back(std::move(block));
        }

        blocks = ApplyBlockNms(candidates, nms_threshold_, max_results_);
        return true;
    }

    bool DetectTextEast(const cv::Mat& bgr, std::vector<TextBlock>& blocks) {
        cv::Mat blob = cv::dnn::blobFromImage(
            bgr, 1.0, cv::Size(det_input_w_, det_input_h_),
            cv::Scalar(123.68, 116.78, 103.94), true, false);
        TensorBuffer input_tensor = MatToTensorBuffer(blob, "input");
        if (!det_engine_->SetInput(0, input_tensor)) return false;
        if (!det_engine_->Run()) return false;

        TensorBuffer out0_tensor;
        TensorBuffer out1_tensor;
        if (!det_engine_->GetOutput(0, out0_tensor)) return false;
        if (!det_engine_->GetOutput(1, out1_tensor)) return false;

        cv::Mat out0;
        cv::Mat out1;
        if (!TensorBufferToMat(out0_tensor, out0)) return false;
        if (!TensorBufferToMat(out1_tensor, out1)) return false;

        cv::Mat scores = ChannelCount(out0) == 1 ? out0 : out1;
        cv::Mat geometry = ChannelCount(out0) == 5 ? out0 : out1;
        if (ChannelCount(scores) != 1 || ChannelCount(geometry) != 5) return false;

        int height = scores.size[2];
        int width = scores.size[3];
        std::vector<cv::RotatedRect> rotated_boxes;
        std::vector<cv::Rect2f> axis_boxes;
        std::vector<float> confidences;

        for (int y = 0; y < height; ++y) {
            const float* scores_data = scores.ptr<float>(0, 0, y);
            const float* x0_data = geometry.ptr<float>(0, 0, y);
            const float* x1_data = geometry.ptr<float>(0, 1, y);
            const float* x2_data = geometry.ptr<float>(0, 2, y);
            const float* x3_data = geometry.ptr<float>(0, 3, y);
            const float* angle_data = geometry.ptr<float>(0, 4, y);

            for (int x = 0; x < width; ++x) {
                float score = scores_data[x];
                if (score < det_box_threshold_) continue;

                float offset_x = x * east_stride_;
                float offset_y = y * east_stride_;
                float angle = angle_data[x];
                float cos_a = std::cos(angle);
                float sin_a = std::sin(angle);
                float h = x0_data[x] + x2_data[x];
                float w = x1_data[x] + x3_data[x];

                cv::Point2f offset(offset_x + cos_a * x1_data[x] + sin_a * x2_data[x],
                                   offset_y - sin_a * x1_data[x] + cos_a * x2_data[x]);
                cv::Point2f p1(-sin_a * h, -cos_a * h);
                cv::Point2f p3(-cos_a * w, sin_a * w);
                cv::RotatedRect rect(0.5f * (p1 + p3) + offset,
                                     cv::Size2f(w, h),
                                     -angle * 180.0f / kPi);

                rotated_boxes.push_back(rect);
                axis_boxes.push_back(rect.boundingRect2f());
                confidences.push_back(score);
            }
        }

        auto keep = NMS(axis_boxes, confidences, nms_threshold_);
        if (max_results_ > 0 && static_cast<int>(keep.size()) > max_results_) {
            keep.resize(max_results_);
        }

        std::vector<TextBlock> candidates;
        float scale_x = static_cast<float>(bgr.cols) / static_cast<float>(det_input_w_);
        float scale_y = static_cast<float>(bgr.rows) / static_cast<float>(det_input_h_);
        for (int index : keep) {
            auto box = RotatedRectPoints(rotated_boxes[index]);
            TextBlock block;
            block.confidence = confidences[index];
            block.polygon.reserve(4);
            for (auto point : box) {
                point.x *= scale_x;
                point.y *= scale_y;
                block.polygon.push_back(ClipPoint(point, bgr.cols, bgr.rows));
            }
            if (MinSideLength(block.polygon) < min_box_size_) continue;
            candidates.push_back(std::move(block));
        }

        SortTextBlocks(candidates);
        blocks = std::move(candidates);
        return true;
    }

    bool RecognizeText(const cv::Mat& bgr, std::vector<TextBlock>& blocks) {
        std::vector<TextBlock> recognized;
        recognized.reserve(blocks.size());

        for (auto block : blocks) {
            cv::Mat crop = GetRotateCropImage(bgr, block.polygon);
            if (crop.empty()) continue;

            cv::Mat blob = MakeRecognitionBlob(crop);
            TensorBuffer input_tensor = MatToTensorBuffer(blob, "input");
            if (!rec_engine_->SetInput(0, input_tensor)) return false;
            if (!rec_engine_->Run()) return false;

            TensorBuffer output_tensor;
            if (!rec_engine_->GetOutput(0, output_tensor)) return false;

            cv::Mat output;
            if (!TensorBufferToMat(output_tensor, output)) return false;

            auto decoded = DecodeCtc(output);
            if (decoded.confidence < rec_score_threshold_) continue;

            block.text = decoded.text;
            block.confidence *= decoded.confidence;
            recognized.push_back(std::move(block));
        }

        blocks = std::move(recognized);
        return true;
    }

    cv::Mat MakeRecognitionBlob(const cv::Mat& crop) const {
        int resized_w = rec_input_w_;
        if (crop.rows > 0 && crop.cols > 0) {
            float ratio = static_cast<float>(crop.cols) / static_cast<float>(crop.rows);
            resized_w = static_cast<int>(std::ceil(rec_input_h_ * ratio));
            resized_w = std::max(1, std::min(resized_w, rec_input_w_));
        }

        cv::Mat resized;
        cv::resize(crop, resized, cv::Size(resized_w, rec_input_h_));
        cv::Mat padded(rec_input_h_, rec_input_w_, crop.type(), cv::Scalar(0, 0, 0));
        resized.copyTo(padded(cv::Rect(0, 0, resized_w, rec_input_h_)));

        if (rec_channels_ == 1) {
            return MakeGrayBlob(padded, rec_input_w_, rec_input_h_);
        }
        return MakeRgbBlob(padded, rec_input_w_, rec_input_h_, rec_mean_, rec_std_);
    }

    CtcDecodeResult DecodeCtc(const cv::Mat& output) const {
        CtcDecodeResult result;
        CtcLayout layout = ResolveCtcLayout(output);
        if (layout.time_steps <= 0 || layout.classes <= 0) return result;

        int prev_index = -1;
        float confidence_sum = 0.0f;
        int confidence_count = 0;

        for (int t = 0; t < layout.time_steps; ++t) {
            auto best = ArgMaxAtTime(output, layout, t);
            int cls = best.first;
            float prob = best.second;

            if (ctc_merge_repeated_ && cls == prev_index) {
                prev_index = cls;
                continue;
            }
            prev_index = cls;

            if (cls == ctc_blank_index_) continue;

            std::string token = LookupToken(cls, layout.classes);
            if (token.empty()) continue;

            result.text += token;
            confidence_sum += prob;
            ++confidence_count;
        }

        result.confidence = confidence_count > 0
                                ? confidence_sum / static_cast<float>(confidence_count)
                                : 0.0f;
        return result;
    }

    CtcLayout ResolveCtcLayout(const cv::Mat& output) const {
        CtcLayout layout;

        auto expected_class_dim = [this](int dim) {
            return (!char_dict_.empty() &&
                    (dim == static_cast<int>(char_dict_.size()) ||
                     dim == static_cast<int>(char_dict_.size()) + 1));
        };

        if (output.dims == 2) {
            layout.time_steps = output.rows;
            layout.classes = output.cols;
            layout.layout = 0;
            return layout;
        }

        if (output.dims == 3) {
            int d0 = output.size[0];
            int d1 = output.size[1];
            int d2 = output.size[2];
            if (d0 == 1) {
                bool d1_is_class = expected_class_dim(d1) || (char_dict_.empty() && d1 > d2 * 2);
                layout.time_steps = d1_is_class ? d2 : d1;
                layout.classes = d1_is_class ? d1 : d2;
                layout.layout = d1_is_class ? 2 : 1;
                return layout;
            }
            if (d1 == 1) {
                layout.time_steps = d0;
                layout.classes = d2;
                layout.layout = 3;
                return layout;
            }
        }

        if (output.dims == 4) {
            int d0 = output.size[0];
            int d1 = output.size[1];
            int d2 = output.size[2];
            int d3 = output.size[3];
            if (d0 == 1 && d2 == 1) {
                layout.time_steps = d3;
                layout.classes = d1;
                layout.layout = 4;
                return layout;
            }
            if (d0 == 1 && d1 == 1) {
                layout.time_steps = d2;
                layout.classes = d3;
                layout.layout = 5;
                return layout;
            }
        }

        return layout;
    }

    float CtcValueAt(const cv::Mat& output, const CtcLayout& layout, int t, int c) const {
        switch (layout.layout) {
        case 0:
            return output.at<float>(t, c);
        case 1: {
            int idx[] = {0, t, c};
            return output.at<float>(idx);
        }
        case 2: {
            int idx[] = {0, c, t};
            return output.at<float>(idx);
        }
        case 3: {
            int idx[] = {t, 0, c};
            return output.at<float>(idx);
        }
        case 4: {
            int idx[] = {0, c, 0, t};
            return output.at<float>(idx);
        }
        case 5: {
            int idx[] = {0, 0, t, c};
            return output.at<float>(idx);
        }
        default:
            return 0.0f;
        }
    }

    std::pair<int, float> ArgMaxAtTime(const cv::Mat& output,
                                       const CtcLayout& layout,
                                       int t) const {
        int best_index = 0;
        float best_value = -std::numeric_limits<float>::infinity();
        float min_value = std::numeric_limits<float>::infinity();
        float sum = 0.0f;

        for (int c = 0; c < layout.classes; ++c) {
            float value = CtcValueAt(output, layout, t, c);
            if (value > best_value) {
                best_value = value;
                best_index = c;
            }
            min_value = std::min(min_value, value);
            sum += value;
        }

        bool looks_like_prob = min_value >= 0.0f && best_value <= 1.0f &&
                               std::abs(sum - 1.0f) <= 0.1f;
        if (looks_like_prob) {
            return {best_index, best_value};
        }

        float exp_sum = 0.0f;
        for (int c = 0; c < layout.classes; ++c) {
            exp_sum += std::exp(CtcValueAt(output, layout, t, c) - best_value);
        }
        float prob = exp_sum > 0.0f ? 1.0f / exp_sum : 0.0f;
        return {best_index, prob};
    }

    std::string LookupToken(int class_index, int num_classes) const {
        int dict_index = -1;
        if (ctc_dict_offset_ >= 0) {
            dict_index = class_index - ctc_dict_offset_;
        } else if (!char_dict_.empty() &&
                   num_classes == static_cast<int>(char_dict_.size()) + 1) {
            if (ctc_blank_index_ == 0) {
                dict_index = class_index - 1;
            } else if (ctc_blank_index_ == num_classes - 1) {
                dict_index = class_index;
            } else {
                dict_index = class_index > ctc_blank_index_ ? class_index - 1 : class_index;
            }
        } else {
            dict_index = class_index;
        }

        if (dict_index >= 0 && dict_index < static_cast<int>(char_dict_.size())) {
            return char_dict_[dict_index];
        }

        if (char_dict_.empty() && class_index != ctc_blank_index_) {
            return std::to_string(class_index);
        }
        return {};
    }

    TaskConfig config_;
    Options options_;
    std::unique_ptr<IEngine> det_engine_;
    std::unique_ptr<IEngine> rec_engine_;
    std::vector<std::string> char_dict_;

    bool enable_det_ = false;
    bool enable_rec_ = false;
    bool det_dilate_ = false;
    DetAlgorithm det_algorithm_ = DetAlgorithm::kDB;

    int det_input_w_ = 960;
    int det_input_h_ = 960;
    int rec_input_w_ = 320;
    int rec_input_h_ = 48;
    int rec_channels_ = 3;
    int max_results_ = -1;

    float det_binary_threshold_ = 0.3f;
    float det_box_threshold_ = 0.6f;
    float rec_score_threshold_ = 0.0f;
    float unclip_ratio_ = 1.5f;
    float min_box_size_ = 3.0f;
    float nms_threshold_ = 1.0f;
    float east_stride_ = 4.0f;

    std::vector<float> det_mean_ = {0.485f, 0.456f, 0.406f};
    std::vector<float> det_std_ = {0.229f, 0.224f, 0.225f};
    std::vector<float> rec_mean_ = {0.5f, 0.5f, 0.5f};
    std::vector<float> rec_std_ = {0.5f, 0.5f, 0.5f};

    int ctc_blank_index_ = 0;
    int ctc_dict_offset_ = -1;
    bool ctc_merge_repeated_ = true;
};

EDGEX_REGISTER_TASK(TaskType::kOCR, OCRTask);

}  // namespace edgex
