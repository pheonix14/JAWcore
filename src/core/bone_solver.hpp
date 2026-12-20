#pragma once

#include "core/math_types.hpp"
#include "core/one_euro_filter.hpp"
#include "core/pose_types.hpp"

#include <array>

namespace jaw {

class BoneSolver {
public:
    BoneSolver();

    void reset();
    void calibrate_neutral(const PoseEstimate& pose);
    bool is_calibrated() const { return calibrated_; }

    SolvedPose solve(const PoseEstimate& pose, float dt);

private:
    std::array<Quat, kNumSolvedBones> compute_raw_rotations(
        const std::array<Vec3, kNumPoseLandmarks>& ue_pts) const;

    bool calibrated_ = false;
    std::array<Quat, kNumSolvedBones> neutral_rotations_{};
    std::array<Quat, kNumSolvedBones> smoothed_rotations_{};
    bool has_smoothed_rot_ = false;
    std::array<int, kNumSolvedBones> bone_miss_frames_{};
    std::array<OneEuroFilter3D, kNumPoseLandmarks> world_filters_{};
    std::array<Vec3, kNumPoseLandmarks> last_good_ue_{};
    std::array<bool, kNumPoseLandmarks> has_last_good_{};
    float visibility_threshold_ = 0.45f;
};

} // namespace jaw
