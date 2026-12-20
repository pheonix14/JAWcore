#pragma once

#include "core/mediapipe_decode.hpp"
#include "core/pose_types.hpp"
#include "core/tracking_stabilizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace jaw {

struct InferenceStats {
    float detect_ms = 0.0f;
    float pose_ms = 0.0f;
    float det_score = 0.0f;
    float raw_pose_conf = 0.0f;
    bool used_detector = false;
    bool used_center_fallback = false;
    TrackStatus track_status = TrackStatus::Searching;
    PoseRoi roi{};
};

class OnnxPoseEngine {
public:
    OnnxPoseEngine();
    ~OnnxPoseEngine();
    OnnxPoseEngine(const OnnxPoseEngine&) = delete;
    OnnxPoseEngine& operator=(const OnnxPoseEngine&) = delete;

    bool initialize(
        const std::string& person_model_path,
        const std::string& pose_model_path,
        bool prefer_gpu_directml = true);

    bool is_ready() const { return ready_; }
    std::string execution_provider() const { return ep_name_; }
    std::string last_error() const { return last_error_; }
    std::string describe_models() const { return model_summary_; }

    void reset_tracking();

    PoseEstimate infer(
        const uint8_t* rgb24,
        int width,
        int height,
        InferenceStats* out_stats = nullptr);

    // Executes pose estimator directly with a given ROI (used for self-tests).
    PoseEstimate probe_pose_roi(
        const uint8_t* rgb24,
        int width,
        int height,
        const PoseRoi& roi,
        float& out_ms);

private:
    struct SessionState;
    bool run_person_detector(
        const uint8_t* rgb24,
        int width,
        int height,
        PersonDetection& out_best,
        float& out_ms);

    PoseEstimate run_pose_estimator(
        const uint8_t* rgb24,
        int width,
        int height,
        const PoseRoi& roi,
        float& out_ms);

    bool ready_ = false;
    std::string ep_name_ = "Uninitialized";
    std::string last_error_;
    std::string model_summary_;

    std::vector<Vec2> anchors_;
    TrackingStabilizer stabilizer_;
    int frames_since_detect_ = 0;

    SessionState* state_ = nullptr;
};

} // namespace jaw
