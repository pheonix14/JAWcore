#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace jaw {

struct RoomDepthInput {
    float frame_w = 640.0f;
    float frame_h = 480.0f;
    float bbox_w = 0.0f;
    float bbox_h = 0.0f;
    float shoulder_w_px = 0.0f;
    float torso_px = 0.0f;
    float body_yaw_deg = 0.0f;
    bool shoulders_valid = false;
    bool hips_on_screen = false;
};

struct RoomDepthResult {
    float depth_m = 0.0f;
    bool is_close_override = false;
    uint8_t zone = 0; // 0=SAFE(green), 1=WALK(cyan), 2=RUN(orange), 3=EDGE(red)
};

// Pure depth-zone classifier:
// Close or normal distance (is_close_override or depth >= -0.18m) -> SAFE(0) IMMEDIATELY
// Stepping far back (-0.42 < d < -0.18) -> WALK(1)
// Far from camera (-0.72 < d <= -0.42) -> RUN(2)
// Very far boundary (d <= -0.72) -> EDGE(3)
inline uint8_t classify_room_zone(float depth_m, bool is_close_override, uint8_t prev_zone, float ring_scale = 1.0f) {
    const float sc = std::clamp(ring_scale, 0.40f, 2.50f);
    const float walk_m = -0.18f * sc;
    const float run_m  = -0.42f * sc;
    const float edge_m = -0.72f * sc;
    const float rel_idle = walk_m + 0.04f;
    const float rel_walk = run_m  + 0.06f;
    const float rel_run  = edge_m + 0.06f;
    if (is_close_override || depth_m >= std::min(-0.08f, rel_idle + 0.02f)) {
        return 0u;
    }
    if (prev_zone == 0u) {
        if (depth_m <= edge_m) return 3u;
        if (depth_m <= run_m)  return 2u;
        if (depth_m <= walk_m) return 1u;
        return 0u;
    }
    if (prev_zone == 1u) {
        if (depth_m <= edge_m) return 3u;
        if (depth_m <= run_m)  return 2u;
        if (depth_m > rel_idle) return 0u;
        return 1u;
    }
    if (prev_zone == 2u) {
        if (depth_m <= edge_m) return 3u;
        if (depth_m > rel_idle) return 0u;
        if (depth_m > rel_walk) return 1u;
        return 2u;
    }
    if (depth_m > rel_idle) return 0u;
    if (depth_m > rel_walk) return 1u;
    if (depth_m > rel_run)  return 2u;
    return 3u;
}

// Tracks separate torso and foreshortening-compensated shoulder baselines so cropping hips
// or leaning close on frame 1 can never invert depth into false RUN/EDGE rings.
class RoomDepthEstimator {
public:
    void reset() {
        has_torso_base_ = false;
        has_sh_base_ = false;
        base_torso_px_ = 0.0f;
        base_sh_px_ = 0.0f;
    }

    void apply_scanned_baseline(float torso_px, float sh_comp_px, float frame_w, float frame_h) {
        if (torso_px > 28.0f) {
            base_torso_px_ = std::min(torso_px, 0.36f * std::max(1.0f, frame_h));
            has_torso_base_ = true;
        }
        if (sh_comp_px > 28.0f) {
            base_sh_px_ = std::min(sh_comp_px, 0.24f * std::max(1.0f, frame_w));
            has_sh_base_ = true;
        }
    }

    RoomDepthResult update(const RoomDepthInput& in) {
        const float fw = std::max(1.0f, in.frame_w);
        const float fh = std::max(1.0f, in.frame_h);

        // Compensate shoulder foreshortening when turned sideways (never confuse yaw with stepping back).
        float yaw_abs = std::fabs(in.body_yaw_deg);
        if (yaw_abs > 90.0f) yaw_abs = 180.0f - yaw_abs;
        const float cos_y = std::max(0.55f, std::cos(yaw_abs * 0.0174532925f));
        const float sh_comp = in.shoulders_valid ? (in.shoulder_w_px / cos_y) : 0.0f;

        // Absolute close-range physical guard: filling the camera means CLOSE = SAFE GREEN!
        const bool close_sh = in.shoulders_valid && (in.shoulder_w_px >= 0.27f * fw);
        const bool close_bw = (in.bbox_w >= 0.48f * fw);
        const bool close_bh = (!in.hips_on_screen && in.bbox_h >= 0.68f * fh);
        const bool close_torso = (in.hips_on_screen && in.torso_px >= 0.40f * fh);
        const bool is_close = close_sh || close_bw || close_bh || close_torso;

        // Cap learned baselines so leaning super close on startup never freezes a huge baseline.
        const float max_normal_torso = 0.36f * fh;
        const float max_normal_sh = 0.24f * fw;

        if (in.hips_on_screen && in.torso_px > 28.0f) {
            if (!has_torso_base_) {
                base_torso_px_ = std::min(in.torso_px, max_normal_torso);
                has_torso_base_ = true;
            }
        }
        if (in.shoulders_valid && sh_comp > 28.0f) {
            if (!has_sh_base_) {
                base_sh_px_ = std::min(sh_comp, max_normal_sh);
                has_sh_base_ = true;
            }
        }

        float raw_depth = 0.0f;
        if (in.hips_on_screen && has_torso_base_ && in.torso_px > 24.0f) {
            raw_depth = 1.25f * (1.0f - base_torso_px_ / in.torso_px);
        } else if (in.shoulders_valid && has_sh_base_ && sh_comp > 24.0f) {
            raw_depth = 1.25f * (1.0f - base_sh_px_ / sh_comp);
        }

        if (is_close) {
            // Physically close to the lens: always positive (+close) so orange/red rings cannot trigger.
            raw_depth = std::max(raw_depth, 0.25f);
        }
        raw_depth = std::clamp(raw_depth, -0.85f, 0.80f);
        return RoomDepthResult{raw_depth, is_close, 0u};
    }

private:
    bool has_torso_base_ = false;
    bool has_sh_base_ = false;
    float base_torso_px_ = 0.0f;
    float base_sh_px_ = 0.0f;
};

} // namespace jaw
