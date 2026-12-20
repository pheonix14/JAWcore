#pragma once

#include "core/pose_types.hpp"

#include <deque>

namespace jaw {

class GaitDetector {
public:
    void reset();
    void set_baseline_leg_span(float leg_span_m);

    GaitMetrics update(const PoseEstimate& pose, float timestamp_sec, float dt);

private:
    struct Sample {
        float t = 0.0f;
        float leg_diff_y = 0.0f;        // left_ankle.y - right_ankle.y (MP Y-down)
        float knee_diff_y = 0.0f;       // left_knee.y - right_knee.y (MP Y-down)
        float wrist_diff_z = 0.0f;      // left_wrist.z - right_wrist.z
        float hip_drop_m = 0.0f;        // baseline_leg_span - current_leg_span
        float hip_screen_y = 0.0f;      // mid-hip screen Y
        float shoulder_screen_y = 0.0f; // mid-shoulder screen Y (detects body bob vs hand waving)
        bool legs_valid = false;
        bool arms_valid = false;
    };

    std::deque<Sample> window_;
    float baseline_leg_span_ = 0.86f;
    bool has_baseline_ = false;
    ActionState current_action_ = ActionState::Idle;
    ActionState pending_action_ = ActionState::Idle;
    int pending_count_ = 0;
    float state_hold_sec_ = 0.0f;
    float smoothed_speed_ = 0.0f;
    float smoothed_cadence_ = 0.0f;
};

} // namespace jaw
