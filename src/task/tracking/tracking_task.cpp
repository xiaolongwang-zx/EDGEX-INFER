/**
 * @file tracking_task.cpp
 * @brief Tracking-by-detection task with ByteTrack, BoT-SORT, and OC-SORT styles.
 */
#include "core/task.h"
#include "core/task_registry.h"
#include "task/tracking/tracking.h"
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
#include <set>
#include <string>
#include <vector>

namespace edgex {

namespace {

struct TrackingDetection {
    cv::Rect2f box;
    float score = 0.0f;
    int class_id = -1;
    std::string label;
};

struct TrackState {
    int id = -1;
    cv::Rect2f box;
    cv::Rect2f velocity;
    float score = 0.0f;
    int class_id = -1;
    std::string label;
    int age = 0;
    int hits = 0;
    int time_since_update = 0;
};

struct Association {
    int track_idx = -1;
    int det_idx = -1;
    float score = 0.0f;
};

std::string Lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool ToInt(const std::string& value, int& out) {
    try {
        size_t pos = 0;
        int parsed = std::stoi(value, &pos);
        if (pos != value.size()) return false;
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ToFloat(const std::string& value, float& out) {
    try {
        size_t pos = 0;
        float parsed = std::stof(value, &pos);
        if (pos != value.size()) return false;
        out = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ToBool(const std::string& value, bool& out) {
    std::string v = Lower(value);
    if (v == "1" || v == "true" || v == "yes" || v == "on") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "no" || v == "off") {
        out = false;
        return true;
    }
    return false;
}

float IoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float x1 = std::max(a.x, b.x);
    float y1 = std::max(a.y, b.y);
    float x2 = std::min(a.x + a.width, b.x + b.width);
    float y2 = std::min(a.y + a.height, b.y + b.height);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area = a.width * a.height + b.width * b.height - inter;
    return area > 0.0f ? inter / area : 0.0f;
}

cv::Rect2f ClipRect(const cv::Rect2f& box, int image_w, int image_h) {
    float x1 = std::max(0.0f, std::min(box.x, static_cast<float>(image_w)));
    float y1 = std::max(0.0f, std::min(box.y, static_cast<float>(image_h)));
    float x2 = std::max(0.0f, std::min(box.x + box.width, static_cast<float>(image_w)));
    float y2 = std::max(0.0f, std::min(box.y + box.height, static_cast<float>(image_h)));
    return {x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1)};
}

}  // namespace

class TrackingTask : public TaskBase {
public:
    bool Init(const TaskConfig& config) override {
        config_ = config;
        if (config.engine.model_path.empty()) return false;

        engine_ = CreateEngine(config.engine.backend);
        if (!engine_ || !engine_->Init(config.engine)) return false;

        if (!config.labels_path.empty()) {
            labels_ = LoadLabels(config.labels_path);
        }
        if (config.input_width > 0) input_w_ = config.input_width;
        if (config.input_height > 0) input_h_ = config.input_height;
        if (config.score_threshold >= 0.0f) track_high_threshold_ = config.score_threshold;
        if (config.nms_threshold >= 0.0f) nms_threshold_ = config.nms_threshold;
        if (config.max_results > 0) max_results_ = config.max_results;

        for (const auto& opt : config.options) {
            const std::string key = Lower(opt.first);
            if (key == "algorithm" || key == "tracker") {
                algorithm_ = NormalizeAlgorithm(opt.second);
            } else if (key == "track_high_threshold") {
                ToFloat(opt.second, track_high_threshold_);
            } else if (key == "track_low_threshold") {
                ToFloat(opt.second, track_low_threshold_);
            } else if (key == "new_track_threshold") {
                ToFloat(opt.second, new_track_threshold_);
            } else if (key == "match_threshold") {
                ToFloat(opt.second, match_threshold_);
            } else if (key == "second_match_threshold") {
                ToFloat(opt.second, second_match_threshold_);
            } else if (key == "max_age" || key == "track_buffer") {
                ToInt(opt.second, max_age_);
            } else if (key == "min_hits") {
                ToInt(opt.second, min_hits_);
            } else if (key == "class_agnostic") {
                ToBool(opt.second, class_agnostic_);
            } else if (key == "fuse_score") {
                ToBool(opt.second, fuse_score_);
            }
        }

        if (algorithm_ == "botsort") {
            fuse_score_ = true;
            match_threshold_ = std::max(match_threshold_, 0.55f);
        } else if (algorithm_ == "ocsort") {
            track_low_threshold_ = std::max(track_low_threshold_, track_high_threshold_);
            second_match_threshold_ = std::min(second_match_threshold_, 0.25f);
        }
        new_track_threshold_ = std::max(new_track_threshold_, track_high_threshold_);
        return true;
    }

    TaskType Type() const override { return TaskType::kTracking; }

    bool Process(const cv::Mat& input,
                 std::shared_ptr<BaseResult>& result) override {
        if (input.empty()) return false;
        auto t0 = std::chrono::high_resolution_clock::now();

        std::vector<TrackingDetection> detections;
        if (!RunDetector(input, detections)) return false;

        if (algorithm_ == "ocsort") {
            StepOCSort(detections, input.cols, input.rows);
        } else if (algorithm_ == "botsort") {
            StepBoTSort(detections, input.cols, input.rows);
        } else {
            StepByteTrack(detections, input.cols, input.rows);
        }

        auto tracking = std::make_shared<TrackingResult>();
        tracking->frame_id = frame_id_;
        tracking->algorithm = algorithm_;
        EmitTracks(*tracking);

        auto t1 = std::chrono::high_resolution_clock::now();
        tracking->latency_ms =
            std::chrono::duration<float, std::milli>(t1 - t0).count();
        result = tracking;
        frame_id_++;
        return true;
    }

private:
    std::string NormalizeAlgorithm(const std::string& value) const {
        std::string v = Lower(value);
        if (v == "bot-sort" || v == "bot_sort") return "botsort";
        if (v == "oc-sort" || v == "oc_sort") return "ocsort";
        if (v == "byte-track" || v == "byte_track") return "bytetrack";
        if (v == "botsort" || v == "ocsort" || v == "bytetrack") return v;
        return "bytetrack";
    }

    bool RunDetector(const cv::Mat& input,
                     std::vector<TrackingDetection>& detections) {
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
        DecodeYOLOv8(output, input.cols, input.rows, lb, detections);
        return true;
    }

    void DecodeYOLOv8(const cv::Mat& output, int orig_w, int orig_h,
                      const LetterboxInfo& lb,
                      std::vector<TrackingDetection>& detections) const {
        if (output.dims != 3) return;

        bool channels_first = output.size[1] < output.size[2];
        int rows = channels_first ? output.size[2] : output.size[1];
        int cols = channels_first ? output.size[1] : output.size[2];
        int num_classes = cols - 4;
        if (num_classes <= 0) return;

        cv::Mat out_2d = output.reshape(1, {output.size[1], output.size[2]});
        cv::Mat out_rows;
        if (channels_first) {
            cv::transpose(out_2d, out_rows);
        } else {
            out_rows = out_2d;
        }

        std::vector<TrackingDetection> candidates;
        std::vector<cv::Rect2f> boxes;
        std::vector<float> scores;

        for (int i = 0; i < rows; ++i) {
            const float* row = out_rows.ptr<float>(i);
            int best_cls = 0;
            float best_score = row[4];
            for (int c = 1; c < num_classes; ++c) {
                if (row[4 + c] > best_score) {
                    best_score = row[4 + c];
                    best_cls = c;
                }
            }
            if (best_score < track_low_threshold_) continue;

            float cx = row[0], cy = row[1], w = row[2], h = row[3];
            float x1 = (cx - w / 2.0f - lb.pad_w) / lb.scale;
            float y1 = (cy - h / 2.0f - lb.pad_h) / lb.scale;
            cv::Rect2f box = ClipRect({x1, y1, w / lb.scale, h / lb.scale},
                                      orig_w, orig_h);
            if (box.width <= 1.0f || box.height <= 1.0f) continue;

            TrackingDetection det;
            det.box = box;
            det.score = best_score;
            det.class_id = best_cls;
            det.label = best_cls < static_cast<int>(labels_.size())
                            ? labels_[best_cls]
                            : std::to_string(best_cls);
            candidates.push_back(det);
            boxes.push_back(box);
            scores.push_back(best_score);
        }

        auto keep = NMS(boxes, scores, nms_threshold_);
        if (max_results_ > 0 && static_cast<int>(keep.size()) > max_results_) {
            keep.resize(max_results_);
        }
        for (int idx : keep) {
            detections.push_back(candidates[idx]);
        }
    }

    void BeginFrame(int image_w, int image_h) {
        for (auto& track : tracks_) {
            track.age++;
            track.time_since_update++;
            track.box = ClipRect(PredictBox(track), image_w, image_h);
        }
    }

    cv::Rect2f PredictBox(const TrackState& track) const {
        return {
            track.box.x + track.velocity.x,
            track.box.y + track.velocity.y,
            std::max(1.0f, track.box.width + track.velocity.width),
            std::max(1.0f, track.box.height + track.velocity.height)
        };
    }

    void UpdateTrack(TrackState& track, const TrackingDetection& det) {
        track.velocity = {
            det.box.x - track.box.x,
            det.box.y - track.box.y,
            det.box.width - track.box.width,
            det.box.height - track.box.height
        };
        track.box = det.box;
        track.score = det.score;
        track.class_id = det.class_id;
        track.label = det.label;
        track.hits++;
        track.time_since_update = 0;
    }

    int AddTrack(const TrackingDetection& det) {
        TrackState track;
        track.id = next_track_id_++;
        track.box = det.box;
        track.score = det.score;
        track.class_id = det.class_id;
        track.label = det.label;
        track.age = 1;
        track.hits = 1;
        track.time_since_update = 0;
        tracks_.push_back(track);
        return track.id;
    }

    std::vector<int> AliveTrackIndices() const {
        std::vector<int> indices;
        for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
            if (tracks_[i].time_since_update <= max_age_) {
                indices.push_back(i);
            }
        }
        return indices;
    }

    std::vector<int> DetectionIndices(const std::vector<TrackingDetection>& detections,
                                      float min_score,
                                      float max_score = std::numeric_limits<float>::infinity()) const {
        std::vector<int> indices;
        for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
            if (detections[i].score >= min_score && detections[i].score < max_score) {
                indices.push_back(i);
            }
        }
        return indices;
    }

    std::vector<Association> Associate(const std::vector<int>& track_indices,
                                       const std::vector<int>& det_indices,
                                       const std::vector<TrackingDetection>& detections,
                                       float threshold,
                                       bool score_fusion,
                                       std::vector<int>& unmatched_tracks,
                                       std::vector<int>& unmatched_dets) const {
        struct PairScore {
            int track_idx;
            int det_idx;
            float score;
        };

        std::vector<PairScore> pairs;
        for (int ti : track_indices) {
            const auto& track = tracks_[ti];
            for (int di : det_indices) {
                const auto& det = detections[di];
                if (!class_agnostic_ && track.class_id != det.class_id) continue;
                float iou = IoU(track.box, det.box);
                float score = score_fusion ? iou * (0.5f + 0.5f * det.score) : iou;
                if (score >= threshold) {
                    pairs.push_back({ti, di, score});
                }
            }
        }

        std::sort(pairs.begin(), pairs.end(), [](const PairScore& a, const PairScore& b) {
            return a.score > b.score;
        });

        std::set<int> used_tracks;
        std::set<int> used_dets;
        std::vector<Association> matches;
        for (const auto& pair : pairs) {
            if (used_tracks.count(pair.track_idx) || used_dets.count(pair.det_idx)) {
                continue;
            }
            used_tracks.insert(pair.track_idx);
            used_dets.insert(pair.det_idx);
            matches.push_back({pair.track_idx, pair.det_idx, pair.score});
        }

        unmatched_tracks.clear();
        unmatched_dets.clear();
        for (int ti : track_indices) {
            if (!used_tracks.count(ti)) unmatched_tracks.push_back(ti);
        }
        for (int di : det_indices) {
            if (!used_dets.count(di)) unmatched_dets.push_back(di);
        }
        return matches;
    }

    void StepByteTrack(const std::vector<TrackingDetection>& detections,
                       int image_w, int image_h) {
        BeginFrame(image_w, image_h);

        auto high = DetectionIndices(detections, track_high_threshold_);
        auto low = DetectionIndices(detections, track_low_threshold_, track_high_threshold_);
        auto active = AliveTrackIndices();

        std::vector<int> unmatched_tracks;
        std::vector<int> unmatched_high;
        auto first = Associate(active, high, detections, match_threshold_,
                               false, unmatched_tracks, unmatched_high);
        for (const auto& m : first) {
            UpdateTrack(tracks_[m.track_idx], detections[m.det_idx]);
        }

        std::vector<int> second_unmatched_tracks;
        std::vector<int> unmatched_low;
        auto second = Associate(unmatched_tracks, low, detections,
                                second_match_threshold_, false,
                                second_unmatched_tracks, unmatched_low);
        for (const auto& m : second) {
            UpdateTrack(tracks_[m.track_idx], detections[m.det_idx]);
        }

        for (int di : unmatched_high) {
            if (detections[di].score >= new_track_threshold_) {
                AddTrack(detections[di]);
            }
        }
        PruneTracks();
    }

    void StepOCSort(const std::vector<TrackingDetection>& detections,
                    int image_w, int image_h) {
        BeginFrame(image_w, image_h);

        auto dets = DetectionIndices(detections, track_high_threshold_);
        auto active = AliveTrackIndices();
        std::vector<int> unmatched_tracks;
        std::vector<int> unmatched_dets;
        auto first = Associate(active, dets, detections, match_threshold_,
                               false, unmatched_tracks, unmatched_dets);
        for (const auto& m : first) {
            UpdateTrack(tracks_[m.track_idx], detections[m.det_idx]);
        }

        // Observation-centric fallback: compare unmatched tracks with their last
        // observed boxes by undoing the single-frame prediction.
        for (int ti : unmatched_tracks) {
            tracks_[ti].box.x -= tracks_[ti].velocity.x;
            tracks_[ti].box.y -= tracks_[ti].velocity.y;
            tracks_[ti].box.width = std::max(1.0f, tracks_[ti].box.width - tracks_[ti].velocity.width);
            tracks_[ti].box.height = std::max(1.0f, tracks_[ti].box.height - tracks_[ti].velocity.height);
        }

        std::vector<int> still_unmatched_tracks;
        std::vector<int> still_unmatched_dets;
        auto second = Associate(unmatched_tracks, unmatched_dets, detections,
                                second_match_threshold_, false,
                                still_unmatched_tracks, still_unmatched_dets);
        for (const auto& m : second) {
            UpdateTrack(tracks_[m.track_idx], detections[m.det_idx]);
        }

        for (int di : still_unmatched_dets) {
            if (detections[di].score >= new_track_threshold_) {
                AddTrack(detections[di]);
            }
        }
        PruneTracks();
    }

    void StepBoTSort(const std::vector<TrackingDetection>& detections,
                     int image_w, int image_h) {
        BeginFrame(image_w, image_h);

        auto high = DetectionIndices(detections, track_high_threshold_);
        auto low = DetectionIndices(detections, track_low_threshold_, track_high_threshold_);
        auto active = AliveTrackIndices();

        std::vector<int> unmatched_tracks;
        std::vector<int> unmatched_high;
        auto first = Associate(active, high, detections, match_threshold_,
                               fuse_score_, unmatched_tracks, unmatched_high);
        for (const auto& m : first) {
            UpdateTrack(tracks_[m.track_idx], detections[m.det_idx]);
        }

        std::vector<int> second_unmatched_tracks;
        std::vector<int> unmatched_low;
        auto second = Associate(unmatched_tracks, low, detections,
                                second_match_threshold_, fuse_score_,
                                second_unmatched_tracks, unmatched_low);
        for (const auto& m : second) {
            UpdateTrack(tracks_[m.track_idx], detections[m.det_idx]);
        }

        for (int di : unmatched_high) {
            if (detections[di].score >= new_track_threshold_) {
                AddTrack(detections[di]);
            }
        }
        PruneTracks();
    }

    void PruneTracks() {
        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(), [&](const TrackState& track) {
                return track.time_since_update > max_age_;
            }),
            tracks_.end());
    }

    void EmitTracks(TrackingResult& result) const {
        for (const auto& track : tracks_) {
            if (track.time_since_update != 0) continue;
            if (track.hits < min_hits_) continue;
            TrackBox box;
            box.track_id = track.id;
            box.class_id = track.class_id;
            box.label = track.label;
            box.score = track.score;
            box.x1 = track.box.x;
            box.y1 = track.box.y;
            box.x2 = track.box.x + track.box.width;
            box.y2 = track.box.y + track.box.height;
            box.age = track.age;
            box.hits = track.hits;
            result.tracks.push_back(box);
        }
    }

    TaskConfig config_;
    std::unique_ptr<IEngine> engine_;
    std::vector<std::string> labels_;
    std::vector<TrackState> tracks_;
    int next_track_id_ = 1;
    int frame_id_ = 0;

    std::string algorithm_ = "bytetrack";
    int input_w_ = 640;
    int input_h_ = 640;
    int max_age_ = 30;
    int min_hits_ = 1;
    int max_results_ = -1;
    float track_high_threshold_ = 0.5f;
    float track_low_threshold_ = 0.1f;
    float new_track_threshold_ = 0.5f;
    float match_threshold_ = 0.5f;
    float second_match_threshold_ = 0.3f;
    float nms_threshold_ = 0.45f;
    bool class_agnostic_ = false;
    bool fuse_score_ = false;
};

EDGEX_REGISTER_TASK(TaskType::kTracking, TrackingTask);

}  // namespace edgex
