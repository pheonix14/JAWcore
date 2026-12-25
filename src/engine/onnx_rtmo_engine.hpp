#pragma once

#include "core/one_euro_filter.hpp"
#include "core/pose_types.hpp"
#include "core/room_depth.hpp"
#include "core/tracking_stabilizer.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace jaw {

struct RtmoStats {
    float infer_ms = 0.0f;
    float det_score = 0.0f;
    int num_persons = 0;
    int good_keypoints = 0;
    TrackStatus track_status = TrackStatus::Searching;
};

// Single-stage real-time pose tracker using OpenMMLab RTMO-s (Apache-2.0, COCO-17).
// Eliminates two-stage crop drift, sleeve locks, and off-screen leg hallucinations.
class OnnxRtmoEngine {
public:
    OnnxRtmoEngine();
    ~OnnxRtmoEngine();

    OnnxRtmoEngine(const OnnxRtmoEngine&) = delete;
    OnnxRtmoEngine& operator=(const OnnxRtmoEngine&) = delete;

    bool initialize(const std::string& rtmo_model_path, bool prefer_gpu_directml = true);
    void shutdown();

    bool is_ready() const { return ready_; }
    const std::string& execution_provider() const { return ep_name_; }
    const std::string& last_error() const { return last_error_; }
    const std::string& model_summary() const { return model_summary_; }

    void set_depth_tracking_enabled(bool enabled) { depth_enabled_ = enabled; }
    void recalibrate_baseline();
    void apply_room_scan_baseline(float torso_px, float sh_comp_px, float frame_w, float frame_h);

    PoseEstimate infer(
        const uint8_t* rgb24,
        int width,
        int height,
        float dt_sec = 1.0f / 30.0f,
        RtmoStats* out_stats = nullptr);

private:
    struct State;
    State* state_ = nullptr;
    bool ready_ = false;
    bool depth_enabled_ = true;
    std::string ep_name_;
    std::string last_error_;
    std::string model_summary_;

    bool tracking_ = false;
    bool has_prev_center_ = false;
    float prev_cx_ = 0.0f;
    float prev_cy_ = 0.0f;
    int miss_count_ = 0;
    PoseEstimate last_good_{};
    std::array<OneEuroFilter, 17> fx_{};
    std::array<OneEuroFilter, 17> fy_{};
    std::array<bool, 17> f_active_{};

    // Baseline & filters for smooth F/B depth, body turn yaw, and stable head pose
    RoomDepthEstimator room_depth_est_{};
    float max_sh_torso_ratio_ = 0.72f;
    OneEuroFilter depth_filter_{0.8f, 0.02f, 1.0f};
    OneEuroFilter body_yaw_filter_{0.9f, 0.02f, 1.0f};
    OneEuroFilter head_yaw_filter_{0.75f, 0.015f, 1.0f};
    OneEuroFilter head_pitch_filter_{0.75f, 0.015f, 1.0f};
    float last_depth_m_ = 0.0f;
    float last_body_yaw_deg_ = 0.0f;
    float last_head_yaw_deg_ = 0.0f;
    float last_head_pitch_deg_ = 0.0f;
};

} // namespace jaw
