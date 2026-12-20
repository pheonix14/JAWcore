#include "core/bone_solver.hpp"

namespace jaw {

BoneSolver::BoneSolver() { reset(); }

void BoneSolver::reset() {
    calibrated_ = false;
    neutral_rotations_.fill(identity_quat());
    smoothed_rotations_.fill(identity_quat());
    has_smoothed_rot_ = false;
    bone_miss_frames_.fill(0);
    last_good_ue_.fill(Vec3{});
    has_last_good_.fill(false);
    for (auto& f : world_filters_) {
        f.reset();
    }
}

void BoneSolver::calibrate_neutral(const PoseEstimate& pose) {
    if (!pose.valid) return;
    std::array<Vec3, kNumPoseLandmarks> ue_pts{};
    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        const Vec3 raw = mp_to_ue(pose.world[static_cast<size_t>(i)]);
        if (!is_finite(raw)) return;
        ue_pts[static_cast<size_t>(i)] = raw;
    }
    neutral_rotations_ = compute_raw_rotations(ue_pts);
    calibrated_ = true;
}

std::array<Quat, kNumSolvedBones> BoneSolver::compute_raw_rotations(
    const std::array<Vec3, kNumPoseLandmarks>& p) const {
    std::array<Quat, kNumSolvedBones> q{};
    q.fill(identity_quat());

    const Vec3 mid_hip = (p[LM_LEFT_HIP] + p[LM_RIGHT_HIP]) * 0.5f;
    const Vec3 mid_shoulder = (p[LM_LEFT_SHOULDER] + p[LM_RIGHT_SHOULDER]) * 0.5f;
    const Vec3 mid_ear = (p[LM_LEFT_EAR] + p[LM_RIGHT_EAR]) * 0.5f;

    // Pelvis basis in UE left-handed Z-up (X=forward, Y=right, Z=up)
    const Vec3 right = normalize(p[LM_RIGHT_HIP] - p[LM_LEFT_HIP]);
    const Vec3 up_raw = normalize(mid_shoulder - mid_hip);
    const Vec3 forward = normalize(cross(right, up_raw));
    const Vec3 up_ortho = normalize(cross(forward, right));
    q[BONE_PELVIS] = quat_from_basis(forward, right, up_ortho);

    // Spine relative to upright +Z
    q[BONE_SPINE] = quat_from_two_vectors(Vec3{0.0f, 0.0f, 1.0f}, mid_shoulder - mid_hip);

    // Head direction from shoulder midpoint to nose/ear average
    const Vec3 head_target = (p[LM_NOSE] * 0.5f + mid_ear * 0.5f) - mid_shoulder;
    q[BONE_HEAD] = quat_from_two_vectors(Vec3{0.0f, 0.0f, 1.0f}, head_target);

    // Limbs measured from default anatomical hanging direction (-Z in UE)
    const Vec3 kDown{0.0f, 0.0f, -1.0f};
    const Vec3 kForward{1.0f, 0.0f, 0.0f};

    q[BONE_UPPER_ARM_L] = quat_from_two_vectors(kDown, p[LM_LEFT_ELBOW] - p[LM_LEFT_SHOULDER]);
    q[BONE_LOWER_ARM_L] = quat_from_two_vectors(kDown, p[LM_LEFT_WRIST] - p[LM_LEFT_ELBOW]);
    q[BONE_HAND_L] = quat_from_two_vectors(kDown, p[LM_LEFT_INDEX] - p[LM_LEFT_WRIST]);

    q[BONE_UPPER_ARM_R] = quat_from_two_vectors(kDown, p[LM_RIGHT_ELBOW] - p[LM_RIGHT_SHOULDER]);
    q[BONE_LOWER_ARM_R] = quat_from_two_vectors(kDown, p[LM_RIGHT_WRIST] - p[LM_RIGHT_ELBOW]);
    q[BONE_HAND_R] = quat_from_two_vectors(kDown, p[LM_RIGHT_INDEX] - p[LM_RIGHT_WRIST]);

    q[BONE_THIGH_L] = quat_from_two_vectors(kDown, p[LM_LEFT_KNEE] - p[LM_LEFT_HIP]);
    q[BONE_CALF_L] = quat_from_two_vectors(kDown, p[LM_LEFT_ANKLE] - p[LM_LEFT_KNEE]);
    q[BONE_FOOT_L] = quat_from_two_vectors(kForward, p[LM_LEFT_FOOT_INDEX] - p[LM_LEFT_HEEL]);

    q[BONE_THIGH_R] = quat_from_two_vectors(kDown, p[LM_RIGHT_KNEE] - p[LM_RIGHT_HIP]);
    q[BONE_CALF_R] = quat_from_two_vectors(kDown, p[LM_RIGHT_ANKLE] - p[LM_RIGHT_KNEE]);
    q[BONE_FOOT_R] = quat_from_two_vectors(kForward, p[LM_RIGHT_FOOT_INDEX] - p[LM_RIGHT_HEEL]);

    return q;
}

SolvedPose BoneSolver::solve(const PoseEstimate& pose, float dt) {
    SolvedPose out;
    out.calibrated = calibrated_;
    out.confidence = pose.confidence;
    out.bone_rotations.fill(identity_quat());

    if (!pose.valid) {
        return out;
    }

    auto lm_seen = [&](int idx, float min_vis, float min_pres) -> bool {
        const auto& lm = pose.screen[static_cast<size_t>(idx)];
        return std::isfinite(lm.visibility) && std::isfinite(lm.presence) &&
               lm.visibility >= min_vis && lm.presence >= min_pres;
    };

    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Vec3 raw_ue = mp_to_ue(pose.world[idx]);
        const bool usable = is_finite(raw_ue) && lm_seen(i, visibility_threshold_, 0.45f);

        if (usable) {
            const Vec3 filtered = world_filters_[idx].update(raw_ue, dt);
            last_good_ue_[idx] = is_finite(filtered) ? filtered : raw_ue;
            has_last_good_[idx] = true;
        }
        out.world_ue[idx] = has_last_good_[idx] ? last_good_ue_[idx] : Vec3{};
    }

    const auto raw_rot = compute_raw_rotations(out.world_ue);
    std::array<Quat, kNumSolvedBones> target_rot{};
    std::array<bool, kNumSolvedBones> bone_active{};
    bone_active.fill(true);

    for (int b = 0; b < kNumSolvedBones; ++b) {
        const size_t bi = static_cast<size_t>(b);
        Quat q = calibrated_ ? mul(conjugate(neutral_rotations_[bi]), raw_rot[bi]) : raw_rot[bi];
        target_rot[bi] = normalize(q);
    }

    // Track per-bone visibility with short hold frames so 1-frame dips never flicker
    constexpr int kBoneHoldFrames = 6;
    auto update_active = [&](BoneId id, bool visible) {
        const size_t bi = static_cast<size_t>(id);
        if (visible) {
            bone_miss_frames_[bi] = 0;
            bone_active[bi] = true;
        } else {
            bone_miss_frames_[bi] = std::min(bone_miss_frames_[bi] + 1, 1000);
            bone_active[bi] = false;
            if (bone_miss_frames_[bi] <= kBoneHoldFrames && has_smoothed_rot_) {
                target_rot[bi] = smoothed_rotations_[bi];
            } else {
                target_rot[bi] = identity_quat();
            }
        }
    };

    const bool head_ok = lm_seen(LM_NOSE, 0.35f, 0.35f) ||
                         lm_seen(LM_LEFT_EAR, 0.35f, 0.35f) ||
                         lm_seen(LM_RIGHT_EAR, 0.35f, 0.35f);
    const bool l_elbow_ok = lm_seen(LM_LEFT_ELBOW, 0.45f, 0.45f);
    const bool l_wrist_ok = l_elbow_ok && lm_seen(LM_LEFT_WRIST, 0.45f, 0.45f);
    const bool r_elbow_ok = lm_seen(LM_RIGHT_ELBOW, 0.45f, 0.45f);
    const bool r_wrist_ok = r_elbow_ok && lm_seen(LM_RIGHT_WRIST, 0.45f, 0.45f);
    const bool l_knee_ok = lm_seen(LM_LEFT_KNEE, 0.50f, 0.50f);
    const bool l_ankle_ok = l_knee_ok && lm_seen(LM_LEFT_ANKLE, 0.50f, 0.50f);
    const bool r_knee_ok = lm_seen(LM_RIGHT_KNEE, 0.50f, 0.50f);
    const bool r_ankle_ok = r_knee_ok && lm_seen(LM_RIGHT_ANKLE, 0.50f, 0.50f);

    update_active(BONE_HEAD, head_ok);
    update_active(BONE_UPPER_ARM_L, l_elbow_ok);
    update_active(BONE_LOWER_ARM_L, l_wrist_ok);
    update_active(BONE_HAND_L, l_wrist_ok);
    update_active(BONE_UPPER_ARM_R, r_elbow_ok);
    update_active(BONE_LOWER_ARM_R, r_wrist_ok);
    update_active(BONE_HAND_R, r_wrist_ok);
    update_active(BONE_THIGH_L, l_knee_ok);
    update_active(BONE_CALF_L, l_ankle_ok);
    update_active(BONE_FOOT_L, l_ankle_ok);
    update_active(BONE_THIGH_R, r_knee_ok);
    update_active(BONE_CALF_R, r_ankle_ok);
    update_active(BONE_FOOT_R, r_ankle_ok);

    // Smooth quaternion transitions (nlerp) between tracked poses and neutral idle
    const float safe_dt = std::isfinite(dt) ? std::clamp(dt, 0.001f, 0.10f) : (1.0f / 30.0f);
    for (int b = 0; b < kNumSolvedBones; ++b) {
        const size_t bi = static_cast<size_t>(b);
        if (!has_smoothed_rot_) {
            smoothed_rotations_[bi] = bone_active[bi] ? target_rot[bi] : identity_quat();
        } else {
            const float rate = bone_active[bi] ? 15.0f : 5.5f;
            const float alpha = 1.0f - std::exp(-rate * safe_dt);
            smoothed_rotations_[bi] = quat_nlerp(smoothed_rotations_[bi], target_rot[bi], alpha);
        }
        out.bone_rotations[bi] = smoothed_rotations_[bi];
    }
    has_smoothed_rot_ = true;

    out.hip_center_screen = {
        0.5f * (pose.screen[LM_LEFT_HIP].x + pose.screen[LM_RIGHT_HIP].x),
        0.5f * (pose.screen[LM_LEFT_HIP].y + pose.screen[LM_RIGHT_HIP].y),
        0.0f
    };
    out.depth_offset_m = pose.depth_offset_m;
    out.body_yaw_deg = pose.body_yaw_deg;
    out.head_yaw_deg = pose.head_yaw_deg;
    out.head_pitch_deg = pose.head_pitch_deg;

    // Apply smooth body turning (yaw) to pelvis + spine & stable head yaw/pitch
    const float body_yaw_rad = pose.body_yaw_deg * (kPi / 180.0f);
    if (std::fabs(body_yaw_rad) > 0.005f) {
        const Quat q_yaw = quat_from_axis_angle(Vec3{0.0f, 0.0f, 1.0f}, body_yaw_rad);
        out.bone_rotations[BONE_PELVIS] = normalize(mul(q_yaw, out.bone_rotations[BONE_PELVIS]));
        out.bone_rotations[BONE_SPINE] = normalize(mul(q_yaw, out.bone_rotations[BONE_SPINE]));
    }
    const float head_yaw_rad = pose.head_yaw_deg * (kPi / 180.0f);
    const float head_pitch_rad = pose.head_pitch_deg * (kPi / 180.0f);
    if (std::fabs(head_yaw_rad) > 0.005f || std::fabs(head_pitch_rad) > 0.005f) {
        const Quat q_hy = quat_from_axis_angle(Vec3{0.0f, 0.0f, 1.0f}, head_yaw_rad);
        const Quat q_hp = quat_from_axis_angle(Vec3{0.0f, 1.0f, 0.0f}, head_pitch_rad);
        out.bone_rotations[BONE_HEAD] = normalize(mul(q_hy, mul(q_hp, out.bone_rotations[BONE_HEAD])));
    }

    // Shift exported UE world points forward/back when Depth F/B is active
    if (std::fabs(pose.depth_offset_m) > 1e-4f) {
        for (int i = 0; i < kNumPoseLandmarks; ++i) {
            out.world_ue[static_cast<size_t>(i)].x += pose.depth_offset_m;
        }
    }
    out.valid = true;
    return out;
}

} // namespace jaw
