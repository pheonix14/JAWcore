#include "core/gait_detector.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace jaw {

namespace {

constexpr float kWindowSec = 1.8f;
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
    pending_action_ = ActionState::Idle;
    pending_count_ = 0;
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

namespace {

bool joint_seen(const Landmark& lm, float min_vis, float min_pres) {
    return lm.visibility >= min_vis && lm.presence >= min_pres;
}

float detrended_shoulder_bob_norm(const std::deque<float>& times, const std::deque<float>& ys, float torso_px) {
    if (times.size() < 6 || torso_px < 1.0f) return 0.0f;
    const float n = static_cast<float>(times.size());
    float mean_t = 0.0f;
    float mean_y = 0.0f;
    for (size_t i = 0; i < times.size(); ++i) {
        mean_t += times[i];
        mean_y += ys[i];
    }
    mean_t /= n;
    mean_y /= n;
    float cov = 0.0f;
    float var_t = 0.0f;
    for (size_t i = 0; i < times.size(); ++i) {
        const float dt = times[i] - mean_t;
        cov += dt * (ys[i] - mean_y);
        var_t += dt * dt;
    }
    const float slope = var_t > 1e-6f ? (cov / var_t) : 0.0f;
    float res_sq = 0.0f;
    int sign_changes = 0;
    int last_sign = 0;
    const float dead = std::max(1.0f, torso_px * 0.012f);
    for (size_t i = 0; i < times.size(); ++i) {
        const float res = (ys[i] - mean_y) - slope * (times[i] - mean_t);
        res_sq += res * res;
        int sgn = 0;
        if (res > dead) sgn = 1;
        else if (res < -dead) sgn = -1;
        if (sgn != 0) {
            if (last_sign != 0 && sgn != last_sign) ++sign_changes;
            last_sign = sgn;
        }
    }
    // Real vertical running/walking bob reverses direction around the trend at least twice
    if (sign_changes < 2) return 0.0f;
    return std::sqrt(res_sq / n) / torso_px;
}

float signal_correlation(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0f;
    float dot_ab = 0.0f;
    float na = 0.0f;
    float nb = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot_ab += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const float denom = std::sqrt(na * nb);
    return denom > 1e-6f ? (dot_ab / denom) : 0.0f;
}

} // namespace

GaitMetrics GaitDetector::update(const PoseEstimate& pose, float timestamp_sec, float dt) {
    GaitMetrics out;
    if (!pose.valid || !std::isfinite(timestamp_sec) || !std::isfinite(dt)) {
        // Decay smoothly on invalid frames instead of emitting abrupt 1-frame IDLE snaps
        smoothed_speed_ *= 0.85f;
        smoothed_cadence_ *= 0.85f;
        if (smoothed_speed_ < 0.02f) {
            smoothed_speed_ = 0.0f;
            current_action_ = ActionState::Idle;
            pending_action_ = ActionState::Idle;
            pending_count_ = 0;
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

    // Gate legs on both visibility and presence so waist-up hallucinations stay rejected
    const bool legs_visible =
        joint_seen(pose.screen[LM_LEFT_HIP], 0.4f, 0.40f) &&
        joint_seen(pose.screen[LM_RIGHT_HIP], 0.4f, 0.40f) &&
        joint_seen(pose.screen[LM_LEFT_KNEE], 0.45f, 0.40f) &&
        joint_seen(pose.screen[LM_RIGHT_KNEE], 0.45f, 0.40f) &&
        joint_seen(pose.screen[LM_LEFT_ANKLE], 0.45f, 0.40f) &&
        joint_seen(pose.screen[LM_RIGHT_ANKLE], 0.45f, 0.40f);

    const bool arms_visible =
        joint_seen(pose.screen[LM_LEFT_WRIST], 0.35f, 0.35f) &&
        joint_seen(pose.screen[LM_RIGHT_WRIST], 0.35f, 0.35f);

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
    s.shoulder_screen_y = 0.5f * (pose.screen[LM_LEFT_SHOULDER].y + pose.screen[LM_RIGHT_SHOULDER].y);
    s.legs_valid = legs_visible;
    s.arms_valid = arms_visible;

    if (!std::isfinite(s.leg_diff_y) || !std::isfinite(s.knee_diff_y) ||
        !std::isfinite(s.wrist_diff_z) || !std::isfinite(s.hip_drop_m) ||
        !std::isfinite(s.hip_screen_y) || !std::isfinite(s.shoulder_screen_y)) {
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
    int valid_hip_cnt = 0;
    float max_hip_step_norm = 0.0f;

    const float torso_px = std::max(
        40.0f,
        std::fabs(0.5f * (pose.screen[LM_LEFT_HIP].y + pose.screen[LM_RIGHT_HIP].y) -
                  0.5f * (pose.screen[LM_LEFT_SHOULDER].y + pose.screen[LM_RIGHT_SHOULDER].y)));

    if (window_.size() >= 6) {
        std::vector<float> leg_times;
        std::vector<float> leg_sig;
        std::vector<float> knee_sig;
        std::vector<float> arm_times;
        std::vector<float> arm_sig;
        std::deque<float> sh_times;
        std::deque<float> sh_ys;
        leg_times.reserve(window_.size());
        leg_sig.reserve(window_.size());
        knee_sig.reserve(window_.size());
        arm_times.reserve(window_.size());
        arm_sig.reserve(window_.size());
        for (const auto& sample : window_) {
            sh_times.push_back(sample.t);
            sh_ys.push_back(sample.shoulder_screen_y);
            if (sample.legs_valid) {
                leg_times.push_back(sample.t);
                leg_sig.push_back(sample.leg_diff_y);
                knee_sig.push_back(sample.knee_diff_y);
                avg_hip_drop += sample.hip_drop_m;
                ++valid_hip_cnt;
            }
            if (sample.arms_valid) {
                arm_times.push_back(sample.t);
                arm_sig.push_back(sample.wrist_diff_z);
            }
        }
        if (valid_hip_cnt > 0) {
            avg_hip_drop /= static_cast<float>(valid_hip_cnt);
        }

        const float shoulder_bob_norm = detrended_shoulder_bob_norm(sh_times, sh_ys, torso_px);
        const float arm_rms = rms_value(arm_sig);
        const float arm_cad = (arm_times.size() >= 6) ? estimate_cadence_hz(arm_times, arm_sig, 0.06f) : 0.0f;

        if (legs_visible && leg_times.size() >= 6) {
            const float leg_span_t = leg_times.back() - leg_times.front();
            const float leg_rms = rms_value(leg_sig);
            const float knee_rms = rms_value(knee_sig);
            const float lk_corr = signal_correlation(leg_sig, knee_sig);
            // Require knee+ankle lift agreement and >= 0.35s of valid leg history
            if (leg_span_t >= 0.35f && leg_rms >= 0.065f && knee_rms >= 0.035f && lk_corr >= 0.25f) {
                cadence_hz = estimate_cadence_hz(leg_times, leg_sig, 0.055f);
                motion_rms = std::max(leg_rms, arm_rms * 0.85f);
            }
        } else if (arms_visible && arm_times.size() >= 6 && shoulder_bob_norm >= 0.020f) {
            // Laptop-webcam fallback: require oscillating detrended shoulder bob so waving/drift stays IDLE
            cadence_hz = arm_cad;
            motion_rms = arm_rms;
        }

        const Sample& recent = window_.back();
        const Sample& prev = window_[window_.size() - 5];
        const float dt_jump = std::max(0.05f, recent.t - prev.t);
        for (size_t i = window_.size() - 4; i < window_.size(); ++i) {
            const float step = std::fabs(window_[i - 1].hip_screen_y - window_[i].hip_screen_y) / torso_px;
            max_hip_step_norm = std::max(max_hip_step_norm, step);
        }
        const float raw_jump_vel = (prev.hip_screen_y - recent.hip_screen_y) / dt_jump;
        jump_vel_norm = raw_jump_vel / torso_px; // torso-heights per second
    }

    ActionState candidate = ActionState::Idle;
    float target_speed = 0.0f;

    const bool knees_bent_crouch = legs_visible && (avg_knee_deg < 130.0f || avg_hip_drop > 0.25f);

    if (legs_visible && valid_hip_cnt >= 4 && max_hip_step_norm < 0.45f &&
        jump_vel_norm > 1.75f && avg_hip_drop < 0.10f) {
        candidate = ActionState::Jump;
        target_speed = 0.60f;
    } else if (knees_bent_crouch && cadence_hz < 1.2f) {
        candidate = ActionState::Crouch;
        target_speed = 0.0f;
    } else if (cadence_hz >= 2.35f || (cadence_hz >= 2.0f && motion_rms >= 0.20f)) {
        candidate = ActionState::Run;
        const float norm_cad = std::clamp((cadence_hz - 2.0f) / 1.85f, 0.0f, 1.0f);
        const float norm_amp = std::clamp((motion_rms - 0.12f) / 0.22f, 0.0f, 1.0f);
        target_speed = std::clamp(0.62f + 0.38f * (0.6f * norm_cad + 0.4f * norm_amp), 0.62f, 1.0f);
    } else if (cadence_hz >= 0.65f && motion_rms >= 0.055f) {
        candidate = ActionState::Walk;
        const float norm_cad = std::clamp((cadence_hz - 0.65f) / 1.7f, 0.0f, 1.0f);
        const float norm_amp = std::clamp((motion_rms - 0.05f) / 0.16f, 0.0f, 1.0f);
        target_speed = std::clamp(0.20f + 0.36f * (0.6f * norm_cad + 0.4f * norm_amp), 0.20f, 0.56f);
    } else {
        candidate = ActionState::Idle;
        target_speed = 0.0f;
        if (legs_visible && avg_leg_span > 0.50f && avg_knee_deg > 155.0f && std::fabs(avg_hip_drop) < 0.12f) {
            baseline_leg_span_ = baseline_leg_span_ * 0.99f + avg_leg_span * 0.01f;
        }
    }

    state_hold_sec_ += std::max(0.0f, dt);
    if (candidate == pending_action_) {
        ++pending_count_;
    } else {
        pending_action_ = candidate;
        pending_count_ = 1;
    }

    const bool fast_exit_idle =
        candidate == ActionState::Idle &&
        (current_action_ == ActionState::Walk || current_action_ == ActionState::Run) &&
        smoothed_cadence_ < 0.50f && pending_count_ >= 2;
    const bool confirmed =
        (candidate == ActionState::Jump && pending_count_ >= 2) ||
        (candidate == ActionState::Idle && pending_count_ >= 2) ||
        (pending_count_ >= 3);

    if (candidate != current_action_ && (fast_exit_idle || (confirmed && state_hold_sec_ >= kMinHoldSec))) {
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
