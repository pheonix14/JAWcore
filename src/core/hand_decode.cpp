#include "core/hand_decode.hpp"

#include <algorithm>
#include <cmath>

namespace jaw {

namespace {

constexpr float kPalmInputSize = 192.0f;
constexpr float kHandInputSize = 224.0f;

float wrap_angle_pi(float rad) {
    if (!std::isfinite(rad)) return 0.0f;
    return rad - 2.0f * kPi * std::floor((rad + kPi) / (2.0f * kPi));
}

float palm_iou(const PalmDetection& a, const PalmDetection& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float denom = area_a + area_b - inter;
    return denom > 1e-6f ? (inter / denom) : 0.0f;
}

} // namespace

std::vector<Vec2> generate_palm_anchors() {
    std::vector<Vec2> anchors;
    anchors.reserve(2016);

    auto emit_grid = [&anchors](int grid, int per_cell) {
        for (int y = 0; y < grid; ++y) {
            const float cy = (static_cast<float>(y) + 0.5f) / static_cast<float>(grid);
            for (int x = 0; x < grid; ++x) {
                const float cx = (static_cast<float>(x) + 0.5f) / static_cast<float>(grid);
                for (int k = 0; k < per_cell; ++k) {
                    anchors.push_back({cx, cy});
                }
            }
        }
    };

    emit_grid(24, 2); // 1152
    emit_grid(12, 6); // 864 -> 2016
    return anchors;
}

std::vector<PalmDetection> decode_palm_detections(
    const float* regressors,
    const float* scores,
    int num_anchors,
    int src_w,
    int src_h,
    float pad_x,
    float pad_y,
    float score_thresh,
    float nms_thresh,
    const std::vector<Vec2>& anchors) {
    std::vector<PalmDetection> candidates;
    if (!regressors || !scores || num_anchors <= 0 || src_w <= 0 || src_h <= 0 ||
        static_cast<int>(anchors.size()) < num_anchors) {
        return candidates;
    }

    const float scale = static_cast<float>(std::max(src_w, src_h));
    for (int i = 0; i < num_anchors; ++i) {
        const float score = safe_sigmoid(scores[i]);
        if (score < score_thresh) continue;

        const float* r = regressors + static_cast<size_t>(i) * 18;
        bool finite = true;
        for (int j = 0; j < 18; ++j) {
            if (!std::isfinite(r[j])) {
                finite = false;
                break;
            }
        }
        if (!finite) continue;

        const Vec2 a = anchors[static_cast<size_t>(i)];
        const float cx = r[0] / kPalmInputSize;
        const float cy = r[1] / kPalmInputSize;
        const float w = r[2] / kPalmInputSize;
        const float h = r[3] / kPalmInputSize;

        PalmDetection det;
        det.x1 = (cx - w * 0.5f + a.x) * scale - pad_x;
        det.y1 = (cy - h * 0.5f + a.y) * scale - pad_y;
        det.x2 = (cx + w * 0.5f + a.x) * scale - pad_x;
        det.y2 = (cy + h * 0.5f + a.y) * scale - pad_y;
        det.score = score;

        for (int k = 0; k < 7; ++k) {
            det.kp[k].x = (r[4 + k * 2 + 0] / kPalmInputSize + a.x) * scale - pad_x;
            det.kp[k].y = (r[4 + k * 2 + 1] / kPalmInputSize + a.y) * scale - pad_y;
        }
        candidates.push_back(det);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const PalmDetection& a, const PalmDetection& b) { return a.score > b.score; });

    std::vector<PalmDetection> keep;
    keep.reserve(std::min<size_t>(candidates.size(), 4));
    for (const auto& c : candidates) {
        bool suppressed = false;
        for (const auto& k : keep) {
            if (palm_iou(c, k) > nms_thresh) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            keep.push_back(c);
            if (keep.size() >= 2) break;
        }
    }
    return keep;
}

PoseRoi hand_roi_from_palm(const PalmDetection& det, float enlarge) {
    const Vec2 p1 = det.kp[0]; // wrist
    const Vec2 p2 = det.kp[2]; // middle finger MCP
    const float radians = kPi * 0.5f - std::atan2(-(p2.y - p1.y), p2.x - p1.x);
    const float angle = wrap_angle_pi(radians);

    const float bw = std::max(16.0f, det.x2 - det.x1);
    const float bh = std::max(16.0f, det.y2 - det.y1);
    const float cx = 0.5f * (det.x1 + det.x2);
    const float cy = 0.5f * (det.y1 + det.y2);

    // Shift ROI toward fingers along rotated "up" (-Y in rotated image coords)
    const float shift = -0.35f * std::max(bw, bh);
    const float scx = cx - std::sin(angle) * shift;
    const float scy = cy + std::cos(angle) * shift;
    return {scx, scy, std::max(bw, bh) * enlarge, angle};
}

PoseRoi hand_roi_from_landmarks(const HandPoseEstimate& prev, float enlarge) {
    float min_x = prev.screen[0].x;
    float max_x = prev.screen[0].x;
    float min_y = prev.screen[0].y;
    float max_y = prev.screen[0].y;
    for (int i = 1; i < kNumHandLandmarks; ++i) {
        min_x = std::min(min_x, prev.screen[static_cast<size_t>(i)].x);
        max_x = std::max(max_x, prev.screen[static_cast<size_t>(i)].x);
        min_y = std::min(min_y, prev.screen[static_cast<size_t>(i)].y);
        max_y = std::max(max_y, prev.screen[static_cast<size_t>(i)].y);
    }
    const Vec2 p1{prev.screen[HLM_WRIST].x, prev.screen[HLM_WRIST].y};
    const Vec2 p2{prev.screen[HLM_MIDDLE_MCP].x, prev.screen[HLM_MIDDLE_MCP].y};
    const float radians = kPi * 0.5f - std::atan2(-(p2.y - p1.y), p2.x - p1.x);
    return {
        0.5f * (min_x + max_x),
        0.5f * (min_y + max_y),
        std::max({max_x - min_x, max_y - min_y, 64.0f}) * enlarge,
        wrap_angle_pi(radians)
    };
}

HandPoseEstimate decode_hand_landmarks(
    const float* raw_landmarks_63,
    float raw_conf,
    float raw_handedness,
    const float* raw_world_63,
    const PoseRoi& roi,
    float conf_thresh) {
    HandPoseEstimate out;
    if (!raw_landmarks_63 || !raw_world_63 || !std::isfinite(raw_conf) ||
        raw_conf < conf_thresh || !std::isfinite(roi.size_px) || roi.size_px <= 1e-3f) {
        return out;
    }

    const float scale = roi.size_px / kHandInputSize;
    const float cos_a = std::cos(roi.angle_rad);
    const float sin_a = std::sin(roi.angle_rad);

    for (int i = 0; i < kNumHandLandmarks; ++i) {
        const float* l = raw_landmarks_63 + static_cast<size_t>(i) * 3;
        const float* w = raw_world_63 + static_cast<size_t>(i) * 3;
        if (!std::isfinite(l[0]) || !std::isfinite(l[1]) || !std::isfinite(l[2]) ||
            !std::isfinite(w[0]) || !std::isfinite(w[1]) || !std::isfinite(w[2])) {
            return {};
        }

        const float ux = (l[0] - kHandInputSize * 0.5f) * scale;
        const float uy = (l[1] - kHandInputSize * 0.5f) * scale;
        out.screen[static_cast<size_t>(i)] = {
            roi.cx + (cos_a * ux - sin_a * uy),
            roi.cy + (sin_a * ux + cos_a * uy),
            l[2] * scale
        };
        out.world[static_cast<size_t>(i)] = {
            cos_a * w[0] - sin_a * w[1],
            sin_a * w[0] + cos_a * w[1],
            w[2]
        };
    }

    out.valid = true;
    out.confidence = std::clamp(raw_conf, 0.0f, 1.0f);
    out.is_right = std::isfinite(raw_handedness) ? (raw_handedness >= 0.5f) : true;
    return out;
}

void GrabDetector::reset() {
    grabbing_ = false;
    strength_ = 0.0f;
    enter_frames_ = 0;
    missed_frames_ = 0;
}

void GrabDetector::update(HandPoseEstimate& hand) {
    if (!hand.valid) {
        ++missed_frames_;
        enter_frames_ = 0;
        if (missed_frames_ > 2) {
            grabbing_ = false;
            strength_ *= 0.65f;
            if (strength_ < 0.02f) strength_ = 0.0f;
        }
        hand.is_grabbing = grabbing_;
        hand.grab_strength = grabbing_ ? std::clamp(strength_, 0.0f, 1.0f) : 0.0f;
        hand.pinch_ratio = 1.0f;
        return;
    }
    missed_frames_ = 0;

    // Meta Quest-style scale-invariant pinch metric:
    // Use max(palm_length, palm_width) when palm knuckles are populated so tilting the hand
    // toward/away from the headset camera does not collapse the denominator and fake a pinch.
    const Vec3 wrist = hand.world[HLM_WRIST];
    float palm_3d = length(hand.world[HLM_MIDDLE_MCP] - wrist);
    const float span_3d = length(hand.world[HLM_INDEX_MCP] - hand.world[HLM_PINKY_MCP]);
    if (span_3d > 0.015f) {
        palm_3d = std::max(palm_3d, span_3d * 1.15f);
    }
    palm_3d = std::max(0.02f, palm_3d);
    const float pinch_3d = length(hand.world[HLM_THUMB_TIP] - hand.world[HLM_INDEX_TIP]) / palm_3d;

    const float dx_p = hand.screen[HLM_MIDDLE_MCP].x - hand.screen[HLM_WRIST].x;
    const float dy_p = hand.screen[HLM_MIDDLE_MCP].y - hand.screen[HLM_WRIST].y;
    float palm_2d = std::sqrt(dx_p * dx_p + dy_p * dy_p);
    const float dx_s = hand.screen[HLM_INDEX_MCP].x - hand.screen[HLM_PINKY_MCP].x;
    const float dy_s = hand.screen[HLM_INDEX_MCP].y - hand.screen[HLM_PINKY_MCP].y;
    const float span_2d = std::sqrt(dx_s * dx_s + dy_s * dy_s);
    if (span_2d > 10.0f) {
        palm_2d = std::max(palm_2d, span_2d * 1.15f);
    }

    float pinch_idx = pinch_3d;
    if (palm_2d > 14.0f) {
        const float dx_t = hand.screen[HLM_THUMB_TIP].x - hand.screen[HLM_INDEX_TIP].x;
        const float dy_t = hand.screen[HLM_THUMB_TIP].y - hand.screen[HLM_INDEX_TIP].y;
        const float pinch_2d = std::sqrt(dx_t * dx_t + dy_t * dy_t) / palm_2d;
        // Blend dorsal/side-angle 2D proximity with 3D metric (favor the tighter signal for
        // headset POV where monocular world.z stretches apart).
        pinch_idx = std::min(pinch_3d, pinch_2d);
    }

    // Continuous analog ramp [0..1] drives Meta Quest-style shrinking PinchRing before snap.
    const float raw_strength = std::clamp((0.92f - pinch_idx) / (0.92f - 0.30f), 0.0f, 1.0f);
    // Asymmetric smoothing: responsive closing (0.58 new), calm opening (0.42 new).
    const float alpha = (raw_strength > strength_) ? 0.58f : 0.42f;
    strength_ = strength_ * (1.0f - alpha) + raw_strength * alpha;

    // Schmitt-trigger hysteresis + crisp confirm (immediate on deep pinch < 0.36, 2-frame debounce
    // only on borderline 0.36..0.48 so grazing noise does not strobe).
    if (!grabbing_) {
        if (pinch_idx < 0.36f) {
            grabbing_ = true;
            enter_frames_ = 0;
        } else if (pinch_idx < 0.48f) {
            ++enter_frames_;
            if (enter_frames_ >= 2) {
                grabbing_ = true;
                enter_frames_ = 0;
            }
        } else {
            enter_frames_ = 0;
        }
    } else {
        enter_frames_ = 0;
        if (pinch_idx > 0.66f) {
            grabbing_ = false;
        }
    }

    hand.pinch_ratio = std::clamp(pinch_idx, 0.0f, 4.0f);
    hand.is_grabbing = grabbing_;
    hand.grab_strength = std::clamp(strength_, 0.0f, 1.0f);
}

} // namespace jaw
