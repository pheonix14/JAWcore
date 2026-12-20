#include "core/gait_detector.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace jaw {

namespace {

constexpr float kWindowSec = 1.4f;
constexpr float kMinHoldSec = 0.18f;
constexpr float kMinCrossingGapSec = 0.15f;

float estimate_cadence_hz(const std::vector<float>& times, const std::vector<float>& signal, float deadzone) {
    std::vector<float> crossing_times;
    int last_sign = 0;
    float last_t = 0.0f;
    float last_v = 0.0f;
    for (size_t i = 0; i < signal.size(); ++i) {
        const float v = signal[i];
        int sign = 0;
        if (v > deadzone) sign = 1;
        else if (v < -deadzone) sign = -1;
        if (sign != 0) {
            if (last_sign != 0 && sign != last_sign) {
                const float denom = v - last_v;
                float cross_t = times[i];
                if (std::fabs(denom) > 1e-6f) {
                    const float frac = std::clamp(-last_v / denom, 0.0f, 1.0f);
                    cross_t = last_t + frac * (times[i] - last_t);
                }
                if (crossing_times.empty() || (cross_t - crossing_times.back()) >= kMinCrossingGapSec) {
                    crossing_times.push_back(cross_t);
                }
            }
            last_sign = sign;
            last_t = times[i];
            last_v = v;
        }
    }
    if (crossing_times.size() >= 2) {
        const float elapsed = crossing_times.back() - crossing_times.front();
        if (elapsed > 0.1f) {
            return static_cast<float>(crossing_times.size() - 1) / elapsed;
        }
    }
    return 0.0f;
}

float rms_value(const std::vector<float>& signal) {
    if (signal.empty()) return 0.0f;
    float sum_sq = 0.0f;
    for (float v : signal) {
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq / static_cast<float>(signal.size()));
}

float knee_bend_deg(const Vec3& hip, const Vec3& knee, const Vec3& ankle) {
    const Vec3 a = normalize(hip - knee);
    const Vec3 b = normalize(ankle - knee);
    if (length_sq(a) < 1e-6f || length_sq(b) < 1e-6f) return 180.0f;
    const float d = std::clamp(dot(a, b), -1.0f, 1.0f);
    return std::acos(d) * (180.0f / kPi);
}

} // namespace

void GaitDetector::reset() {
    window_.clear();
    baseline_leg_span_ = 0.86f;
    has_baseline_ = false;
    current_action_ = ActionState::Idle;
    state_hold_sec_ = 0.0f;
    smoothed_speed_ = 0.0f;
    smoothed_cadence_ = 0.0f;
}

void GaitDetector::set_baseline_leg_span(float leg_span_m) {
    if (std::isfinite(leg_span_m) && leg_span_m > 0.2f && leg_span_m < 2.0f) {
        baseline_leg_span_ = leg_span_m;
        has_baseline_ = true;
    }
}

GaitMetrics GaitDetector::update(const PoseEstimate& pose, float timestamp_sec, float dt) {
    GaitMetrics out;
    if (!pose.valid || !std::isfinite(timestamp_sec) || !std::isfinite(dt)) {
        // Decay smoothly on invalid frames instead of emitting abrupt 1-frame IDLE snaps
        smoothed_speed_ *= 0.85f;
        smoothed_cadence_ *= 0.85f;
        if (smoothed_speed_ < 0.02f) {
            smoothed_speed_ = 0.0f;
            current_action_ = ActionState::Idle;
        }
        out.action = current_action_;
        out.speed = smoothed_speed_;
        out.cadence_hz = smoothed_cadence_;
        return out;
    }

    const Vec3 mid_hip = (pose.world[LM_LEFT_HIP] + pose.world[LM_RIGHT_HIP]) * 0.5f;
    const Vec3 mid_shoulder = (pose.world[LM_LEFT_SHOULDER] + pose.world[LM_RIGHT_SHOULDER]) * 0.5f;
    const Vec3 torso_vec = mid_shoulder - mid_hip;
    if (is_finite(torso_vec)) {
        out.torso_lean_deg = std::clamp(
            std::atan2(-torso_vec.z, std::max(0.05f, -torso_vec.y)) * (180.0f / kPi),
            -60.0f, 60.0f);
    }

    const Vec3 shoulder_lr = pose.world[LM_RIGHT_SHOULDER] - pose.world[LM_LEFT_SHOULDER];
    if (is_finite(shoulder_lr)) {
        // Facing camera: right shoulder is viewer-left (-x_mp), left shoulder is viewer-right (+x_mp)
        out.facing_yaw_deg = std::clamp(
            std::atan2(shoulder_lr.z, std::max(0.05f, std::fabs(shoulder_lr.x))) * (180.0f / kPi),
            -90.0f, 90.0f);
    }

    const bool legs_visible =
        pose.screen[LM_LEFT_HIP].visibility >= 0.4f &&
        pose.screen[LM_RIGHT_HIP].visibility >= 0.4f &&
        pose.screen[LM_LEFT_KNEE].visibility >= 0.4f &&
        pose.screen[LM_RIGHT_KNEE].visibility >= 0.4f &&
        pose.screen[LM_LEFT_ANKLE].visibility >= 0.4f &&
        pose.screen[LM_RIGHT_ANKLE].visibility >= 0.4f;

    const bool arms_visible =
        pose.screen[LM_LEFT_WRIST].visibility >= 0.35f &&
        pose.screen[LM_RIGHT_WRIST].visibility >= 0.35f;

    const float left_leg_span = pose.world[LM_LEFT_ANKLE].y - pose.world[LM_LEFT_HIP].y;
    const float right_leg_span = pose.world[LM_RIGHT_ANKLE].y - pose.world[LM_RIGHT_HIP].y;
    const float avg_leg_span = 0.5f * (left_leg_span + right_leg_span);
    if (!std::isfinite(avg_leg_span)) {
        return out;
    }

    const float left_knee_deg = knee_bend_deg(
        pose.world[LM_LEFT_HIP], pose.world[LM_LEFT_KNEE], pose.world[LM_LEFT_ANKLE]);
    const float right_knee_deg = knee_bend_deg(
        pose.world[LM_RIGHT_HIP], pose.world[LM_RIGHT_KNEE], pose.world[LM_RIGHT_ANKLE]);
    const float avg_knee_deg = 0.5f * (left_knee_deg + right_knee_deg);

    // Auto-set baseline from a straight standing pose (supports shorter users >= 0.50m leg span)
    if (!has_baseline_ && legs_visible && avg_leg_span > 0.50f && avg_knee_deg > 155.0f) {
        baseline_leg_span_ = avg_leg_span;
        has_baseline_ = true;
    }

    Sample s;
    s.t = timestamp_sec;
    s.leg_diff_y = pose.world[LM_LEFT_ANKLE].y - pose.world[LM_RIGHT_ANKLE].y;
    s.knee_diff_y = pose.world[LM_LEFT_KNEE].y - pose.world[LM_RIGHT_KNEE].y;
    s.wrist_diff_z = pose.world[LM_LEFT_WRIST].z - pose.world[LM_RIGHT_WRIST].z;
    s.hip_drop_m = baseline_leg_span_ - avg_leg_span;
    s.hip_screen_y = 0.5f * (pose.screen[LM_LEFT_HIP].y + pose.screen[LM_RIGHT_HIP].y);

    if (!std::isfinite(s.leg_diff_y) || !std::isfinite(s.knee_diff_y) ||
        !std::isfinite(s.wrist_diff_z) || !std::isfinite(s.hip_drop_m) ||
        !std::isfinite(s.hip_screen_y)) {
        return out;
    }

    window_.push_back(s);
    while (!window_.empty() && (timestamp_sec - window_.front().t) > kWindowSec) {
        window_.pop_front();
    }

    float cadence_hz = 0.0f;
    float motion_rms = 0.0f;
    float avg_hip_drop = 0.0f;
    float jump_vel_norm = 0.0f;

    const float torso_px = std::max(
        40.0f,
        std::fabs(0.5f * (pose.screen[LM_LEFT_HIP].y + pose.screen[LM_RIGHT_HIP].y) -
                  0.5f * (pose.screen[LM_LEFT_SHOULDER].y + pose.screen[LM_RIGHT_SHOULDER].y)));

    if (window_.size() >= 6) {
        std::vector<float> times;
        std::vector<float> leg_sig;
        std::vector<float> arm_sig;
        times.reserve(window_.size());
        leg_sig.reserve(window_.size());
        arm_sig.reserve(window_.size());
        for (const auto& sample : window_) {
            times.push_back(sample.t);
            leg_sig.push_back(sample.leg_diff_y);
            arm_sig.push_back(sample.wrist_diff_z);
            avg_hip_drop += sample.hip_drop_m;
        }
        avg_hip_drop /= static_cast<float>(window_.size());

        const float leg_rms = rms_value(leg_sig);
        const float arm_rms = rms_value(arm_sig);
        const float leg_cad = estimate_cadence_hz(times, leg_sig, 0.05f);
        const float arm_cad = estimate_cadence_hz(times, arm_sig, 0.06f);

        if (legs_visible && leg_rms >= 0.04f) {
            cadence_hz = leg_cad;
            motion_rms = std::max(leg_rms, arm_rms * 0.85f);
        } else if (arms_visible) {
            // Laptop-webcam fallback: arms pumping drives walk/run detection
            cadence_hz = arm_cad;
            motion_rms = arm_rms;
        }

        const Sample& recent = window_.back();
        const Sample& prev = window_[window_.size() - 5];
        const float dt_jump = std::max(0.05f, recent.t - prev.t);
        const float raw_jump_vel = (prev.hip_screen_y - recent.hip_screen_y) / dt_jump;
        jump_vel_norm = raw_jump_vel / torso_px; // torso-heights per second
    }

    ActionState candidate = ActionState::Idle;
    float target_speed = 0.0f;

    const bool knees_bent_crouch = legs_visible && (avg_knee_deg < 135.0f || avg_hip_drop > 0.22f);

    if (jump_vel_norm > 1.4f && avg_hip_drop < 0.10f) {
        candidate = ActionState::Jump;
        target_speed = 0.60f;
    } else if (knees_bent_crouch && cadence_hz < 1.2f) {
        candidate = ActionState::Crouch;
        target_speed = 0.0f;
    } else if (cadence_hz >= 2.2f || (cadence_hz >= 1.85f && motion_rms >= 0.20f)) {
        candidate = ActionState::Run;
        const float norm_cad = std::clamp((cadence_hz - 1.85f) / 2.0f, 0.0f, 1.0f);
        const float norm_amp = std::clamp((motion_rms - 0.12f) / 0.22f, 0.0f, 1.0f);
        target_speed = std::clamp(0.62f + 0.38f * (0.6f * norm_cad + 0.4f * norm_amp), 0.62f, 1.0f);
    } else if (cadence_hz >= 0.6f && motion_rms >= 0.045f) {
        candidate = ActionState::Walk;
        const float norm_cad = std::clamp((cadence_hz - 0.6f) / 1.6f, 0.0f, 1.0f);
        const float norm_amp = std::clamp((motion_rms - 0.04f) / 0.16f, 0.0f, 1.0f);
        target_speed = std::clamp(0.20f + 0.36f * (0.6f * norm_cad + 0.4f * norm_amp), 0.20f, 0.56f);
    } else {
        candidate = ActionState::Idle;
        target_speed = 0.0f;
        if (legs_visible && avg_leg_span > 0.50f && avg_knee_deg > 155.0f && std::fabs(avg_hip_drop) < 0.12f) {
            baseline_leg_span_ = baseline_leg_span_ * 0.99f + avg_leg_span * 0.01f;
        }
    }

    state_hold_sec_ += std::max(0.0f, dt);
    if (candidate != current_action_ && (state_hold_sec_ >= kMinHoldSec || candidate == ActionState::Jump)) {
        current_action_ = candidate;
        state_hold_sec_ = 0.0f;
    }

    const float blend = std::clamp(dt * 8.0f, 0.05f, 0.5f);
    smoothed_speed_ += (target_speed - smoothed_speed_) * blend;
    smoothed_cadence_ += (cadence_hz - smoothed_cadence_) * blend;
    if (current_action_ == ActionState::Idle && target_speed == 0.0f && smoothed_speed_ < 0.01f) {
        smoothed_speed_ = 0.0f;
    }

    out.action = current_action_;
    out.speed = std::clamp(smoothed_speed_, 0.0f, 1.0f);
    out.cadence_hz = std::max(0.0f, smoothed_cadence_);
    return out;
}

} // namespace jaw
