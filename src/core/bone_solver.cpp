#include "core/bone_solver.hpp"

namespace jaw {

BoneSolver::BoneSolver() { reset(); }

void BoneSolver::reset() {
    calibrated_ = false;
    neutral_rotations_.fill(identity_quat());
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

    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Vec3 raw_ue = mp_to_ue(pose.world[idx]);
        const float vis = pose.screen[idx].visibility;
        const bool usable = is_finite(raw_ue) && std::isfinite(vis) && vis >= visibility_threshold_;

        if (usable) {
            const Vec3 filtered = world_filters_[idx].update(raw_ue, dt);
            last_good_ue_[idx] = is_finite(filtered) ? filtered : raw_ue;
            has_last_good_[idx] = true;
        } else if (!has_last_good_[idx] && is_finite(raw_ue)) {
            last_good_ue_[idx] = raw_ue;
            has_last_good_[idx] = true;
        }
        out.world_ue[idx] = last_good_ue_[idx];
    }

    const auto raw_rot = compute_raw_rotations(out.world_ue);
    for (int b = 0; b < kNumSolvedBones; ++b) {
        const size_t bi = static_cast<size_t>(b);
        Quat q = calibrated_ ? mul(conjugate(neutral_rotations_[bi]), raw_rot[bi]) : raw_rot[bi];
        out.bone_rotations[bi] = normalize(q);
    }

    out.hip_center_screen = {
        0.5f * (pose.screen[LM_LEFT_HIP].x + pose.screen[LM_RIGHT_HIP].x),
        0.5f * (pose.screen[LM_LEFT_HIP].y + pose.screen[LM_RIGHT_HIP].y),
        0.0f
    };
    out.valid = true;
    return out;
}

} // namespace jaw
