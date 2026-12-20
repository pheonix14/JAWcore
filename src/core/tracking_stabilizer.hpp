#pragma once

#include "core/mediapipe_decode.hpp"
#include "core/pose_types.hpp"

namespace jaw {

struct StabilizerConfig {
    float acquire_conf = 0.50f;
    float maintain_conf = 0.28f;
    int max_grace_frames = 8;
    int max_roi_miss_frames = 12;
    float roi_expand_per_miss = 1.07f;
};

enum class TrackStatus : uint8_t {
    Searching = 0,
    Acquired = 1,
    Tracking = 2,
    GraceHold = 3,
    Lost = 4
};

class TrackingStabilizer {
public:
    explicit TrackingStabilizer(const StabilizerConfig& cfg = {});

    void reset();

    bool is_tracking() const { return tracking_; }
    bool has_roi() const { return has_roi_; }
    PoseRoi current_roi() const { return roi_; }
    int consecutive_misses() const { return miss_count_; }
    float active_conf_threshold() const { return tracking_ ? cfg_.maintain_conf : cfg_.acquire_conf; }

    void seed_roi(const PoseRoi& roi, int img_w, int img_h);

    // Processes a raw pose inference result; returns stabilized pose (may hold last-good during grace).
    PoseEstimate update(
        const PoseEstimate& raw,
        int img_w,
        int img_h,
        TrackStatus* out_status = nullptr);

private:
    StabilizerConfig cfg_;
    bool tracking_ = false;
    bool has_roi_ = false;
    PoseRoi roi_{};
    PoseEstimate last_good_{};
    int miss_count_ = 0;
};

} // namespace jaw
