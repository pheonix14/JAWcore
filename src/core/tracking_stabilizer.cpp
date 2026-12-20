#include "core/tracking_stabilizer.hpp"

#include <algorithm>
#include <cmath>

namespace jaw {

namespace {

PoseRoi clamp_roi(PoseRoi r, int img_w, int img_h) {
    const float max_dim = static_cast<float>(std::max({img_w, img_h, 256}));
    const float min_size = 160.0f;
    r.size_px = std::clamp(std::isfinite(r.size_px) ? r.size_px : max_dim, min_size, max_dim * 1.8f);
    if (!std::isfinite(r.cx)) r.cx = static_cast<float>(img_w) * 0.5f;
    if (!std::isfinite(r.cy)) r.cy = static_cast<float>(img_h) * 0.5f;
    if (!std::isfinite(r.angle_rad)) r.angle_rad = 0.0f;
    r.cx = std::clamp(r.cx, -static_cast<float>(img_w) * 0.25f, static_cast<float>(img_w) * 1.25f);
    r.cy = std::clamp(r.cy, -static_cast<float>(img_h) * 0.25f, static_cast<float>(img_h) * 1.25f);
    return r;
}

float angle_lerp(float a, float b, float t) {
    float diff = b - a;
    while (diff > kPi) diff -= 2.0f * kPi;
    while (diff < -kPi) diff += 2.0f * kPi;
    return a + diff * t;
}

PoseRoi smooth_roi(const PoseRoi& prev, const PoseRoi& next) {
    const float dist = std::hypot(next.cx - prev.cx, next.cy - prev.cy);
    const float alpha = dist > 20.0f ? 0.38f : 0.22f;
    PoseRoi out;
    out.cx = prev.cx + (next.cx - prev.cx) * alpha;
    out.cy = prev.cy + (next.cy - prev.cy) * alpha;
    out.size_px = prev.size_px + (next.size_px - prev.size_px) * alpha;
    out.angle_rad = angle_lerp(prev.angle_rad, next.angle_rad, 0.20f);
    return out;
}

} // namespace

TrackingStabilizer::TrackingStabilizer(const StabilizerConfig& cfg) : cfg_(cfg) {}

void TrackingStabilizer::reset() {
    tracking_ = false;
    has_roi_ = false;
    roi_ = {};
    last_good_ = {};
    miss_count_ = 0;
}

void TrackingStabilizer::seed_roi(const PoseRoi& roi, int img_w, int img_h) {
    roi_ = clamp_roi(roi, img_w, img_h);
    has_roi_ = true;
}

PoseEstimate TrackingStabilizer::update(
    const PoseEstimate& raw,
    int img_w,
    int img_h,
    TrackStatus* out_status) {
    const float thresh = active_conf_threshold();
    const bool usable = raw.valid && std::isfinite(raw.confidence) && raw.confidence >= thresh;

    if (usable) {
        const bool was_tracking = tracking_;
        tracking_ = true;
        miss_count_ = 0;
        last_good_ = raw;

        const PoseRoi next_roi = clamp_roi(roi_from_landmarks(raw, 1.30f), img_w, img_h);
        roi_ = has_roi_ ? clamp_roi(smooth_roi(roi_, next_roi), img_w, img_h) : next_roi;
        has_roi_ = true;

        if (out_status) {
            *out_status = was_tracking ? TrackStatus::Tracking : TrackStatus::Acquired;
        }
        return raw;
    }

    if (tracking_) {
        ++miss_count_;
        // Gently widen ROI during transient motion blur / fast running
        if (has_roi_) {
            PoseRoi widened = roi_;
            widened.size_px *= cfg_.roi_expand_per_miss;
            roi_ = clamp_roi(widened, img_w, img_h);
        }

        if (miss_count_ <= cfg_.max_grace_frames) {
            PoseEstimate held = last_good_;
            held.confidence = std::max(0.15f, held.confidence * std::pow(0.92f, static_cast<float>(miss_count_)));
            if (out_status) *out_status = TrackStatus::GraceHold;
            return held;
        }

        if (miss_count_ > cfg_.max_roi_miss_frames) {
            tracking_ = false;
            has_roi_ = false;
            last_good_ = {};
            if (out_status) *out_status = TrackStatus::Lost;
            return {};
        }

        tracking_ = false;
        last_good_ = {};
        if (out_status) *out_status = TrackStatus::Lost;
        return {};
    }

    // Not currently tracking
    if (has_roi_) {
        ++miss_count_;
        if (miss_count_ > cfg_.max_roi_miss_frames) {
            has_roi_ = false;
            miss_count_ = 0;
        }
    }
    if (out_status) *out_status = TrackStatus::Searching;
    return {};
}

} // namespace jaw
