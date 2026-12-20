#include "core/mediapipe_decode.hpp"

#include <algorithm>
#include <cmath>

namespace jaw {

namespace {

constexpr float kDetInputSize = 224.0f;
constexpr float kPoseInputSize = 256.0f;

float wrap_angle_pi(float rad) {
    if (!std::isfinite(rad)) return 0.0f;
    return rad - 2.0f * kPi * std::floor((rad + kPi) / (2.0f * kPi));
}

float box_iou(const PersonDetection& a, const PersonDetection& b) {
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

float safe_sigmoid(float x) {
    if (!std::isfinite(x)) return 0.0f;
    const float clamped = std::clamp(x, -88.0f, 88.0f);
    return 1.0f / (1.0f + std::exp(-clamped));
}

std::vector<Vec2> generate_blazepose_anchors() {
    std::vector<Vec2> anchors;
    anchors.reserve(2254);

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

    emit_grid(28, 2); // 1568
    emit_grid(14, 2); // 392  -> 1960
    emit_grid(7, 6);  // 294  -> 2254
    return anchors;
}

std::vector<PersonDetection> decode_person_detections(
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
    std::vector<PersonDetection> candidates;
    if (!regressors || !scores || num_anchors <= 0 || src_w <= 0 || src_h <= 0 ||
        static_cast<int>(anchors.size()) < num_anchors) {
        return candidates;
    }

    const float scale = static_cast<float>(std::max(src_w, src_h));
    for (int i = 0; i < num_anchors; ++i) {
        const float score = safe_sigmoid(scores[i]);
        if (score < score_thresh) continue;

        const float* r = regressors + static_cast<size_t>(i) * 12;
        bool finite = true;
        for (int j = 0; j < 12; ++j) {
            if (!std::isfinite(r[j])) {
                finite = false;
                break;
            }
        }
        if (!finite) continue;

        const Vec2 a = anchors[static_cast<size_t>(i)];
        const float cx = r[0] / kDetInputSize;
        const float cy = r[1] / kDetInputSize;
        const float w = r[2] / kDetInputSize;
        const float h = r[3] / kDetInputSize;

        PersonDetection det;
        det.x1 = (cx - w * 0.5f + a.x) * scale - pad_x;
        det.y1 = (cy - h * 0.5f + a.y) * scale - pad_y;
        det.x2 = (cx + w * 0.5f + a.x) * scale - pad_x;
        det.y2 = (cy + h * 0.5f + a.y) * scale - pad_y;
        det.score = score;

        for (int k = 0; k < 4; ++k) {
            det.kp[k].x = (r[4 + k * 2 + 0] / kDetInputSize + a.x) * scale - pad_x;
            det.kp[k].y = (r[4 + k * 2 + 1] / kDetInputSize + a.y) * scale - pad_y;
        }
        candidates.push_back(det);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const PersonDetection& a, const PersonDetection& b) { return a.score > b.score; });

    std::vector<PersonDetection> keep;
    keep.reserve(std::min<size_t>(candidates.size(), 16));
    for (const auto& c : candidates) {
        bool suppressed = false;
        for (const auto& k : keep) {
            if (box_iou(c, k) > nms_thresh) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            keep.push_back(c);
            if (keep.size() >= 16) break;
        }
    }
    return keep;
}

PoseRoi roi_from_person(const PersonDetection& det, float enlarge) {
    const Vec2 mid_hip = det.kp[0];
    const Vec2 full_body = det.kp[1];
    const float full_dist = std::max(16.0f, length(full_body - mid_hip));
    const float radians = kPi * 0.5f - std::atan2(-(full_body.y - mid_hip.y), full_body.x - mid_hip.x);
    return {
        mid_hip.x,
        mid_hip.y,
        2.0f * full_dist * enlarge,
        wrap_angle_pi(radians)
    };
}

PoseRoi roi_from_landmarks(const PoseEstimate& prev, float enlarge) {
    const Vec2 mid_hip{
        0.5f * (prev.screen[LM_LEFT_HIP].x + prev.screen[LM_RIGHT_HIP].x),
        0.5f * (prev.screen[LM_LEFT_HIP].y + prev.screen[LM_RIGHT_HIP].y)
    };
    const Vec2 mid_shoulder{
        0.5f * (prev.screen[LM_LEFT_SHOULDER].x + prev.screen[LM_RIGHT_SHOULDER].x),
        0.5f * (prev.screen[LM_LEFT_SHOULDER].y + prev.screen[LM_RIGHT_SHOULDER].y)
    };

    float min_x = 1e9f;
    float max_x = -1e9f;
    float min_y = 1e9f;
    float max_y = -1e9f;
    int used = 0;
    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        const auto& lm = prev.screen[static_cast<size_t>(i)];
        if (lm.visibility < 0.35f || !std::isfinite(lm.x) || !std::isfinite(lm.y)) continue;
        min_x = std::min(min_x, lm.x);
        max_x = std::max(max_x, lm.x);
        min_y = std::min(min_y, lm.y);
        max_y = std::max(max_y, lm.y);
        ++used;
    }

    if (used < 3) {
        const float torso = std::max(40.0f, length(mid_shoulder - mid_hip));
        return {mid_hip.x, mid_hip.y, torso * 3.0f * enlarge, 0.0f};
    }

    const float span_x = max_x - min_x;
    const float span_y = max_y - min_y;
    const float torso_len = length(mid_shoulder - mid_hip);
    // Use generous torso multiple (4.2x) so raised/outstretched arms and hands stay inside the ROI
    const float size_px = std::max({span_x, span_y, torso_len * 4.2f, 128.0f}) * enlarge;
    // Only tilt ROI slightly when torso is well-separated; avoid spinning on noisy close-ups
    float angle = 0.0f;
    if (torso_len > 30.0f) {
        const float radians = kPi * 0.5f - std::atan2(-(mid_shoulder.y - mid_hip.y), mid_shoulder.x - mid_hip.x);
        angle = std::clamp(wrap_angle_pi(radians), -0.65f, 0.65f);
    }
    return {
        0.5f * (min_x + max_x),
        0.5f * (min_y + max_y),
        size_px,
        angle
    };
}

PoseEstimate decode_pose_landmarks(
    const float* raw_landmarks_195,
    float raw_conf,
    const float* raw_world_117,
    const PoseRoi& roi,
    int img_w,
    int img_h,
    float conf_thresh) {
    PoseEstimate out;
    if (!raw_landmarks_195 || !raw_world_117 || !std::isfinite(raw_conf) ||
        raw_conf < conf_thresh || !std::isfinite(roi.size_px) || roi.size_px <= 1e-3f) {
        return out;
    }

    const float scale = roi.size_px / kPoseInputSize;
    const float cos_a = std::cos(roi.angle_rad);
    const float sin_a = std::sin(roi.angle_rad);

    float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;

    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        const float* l = raw_landmarks_195 + static_cast<size_t>(i) * 5;
        const float* w = raw_world_117 + static_cast<size_t>(i) * 3;
        if (!std::isfinite(l[0]) || !std::isfinite(l[1]) || !std::isfinite(l[2]) ||
            !std::isfinite(w[0]) || !std::isfinite(w[1]) || !std::isfinite(w[2])) {
            return {};
        }

        const float ux = (l[0] - kPoseInputSize * 0.5f) * scale;
        const float uy = (l[1] - kPoseInputSize * 0.5f) * scale;
        const float sx = roi.cx + (cos_a * ux - sin_a * uy);
        const float sy = roi.cy + (sin_a * ux + cos_a * uy);
        const float sz = l[2] * scale;

        float vis = safe_sigmoid(l[3]);
        float pres = safe_sigmoid(l[4]);
        // Suppress BlazePose hallucinated confidence on off-screen or bottom-cropped lower-body landmarks
        if (img_w > 0 && img_h > 0) {
            const bool out_of_frame =
                sx < 0.0f || sx > static_cast<float>(img_w) ||
                sy < 0.0f || sy > static_cast<float>(img_h);
            const bool lower_edge_pinned =
                i >= LM_LEFT_KNEE && sy >= static_cast<float>(img_h) - 8.0f;
            if (out_of_frame || lower_edge_pinned) {
                vis = std::min(vis, 0.10f);
                pres = std::min(pres, 0.10f);
            }
        }

        out.screen[static_cast<size_t>(i)] = {
            sx, sy, sz, vis, pres
        };

        out.world[static_cast<size_t>(i)] = {
            cos_a * w[0] - sin_a * w[1],
            sin_a * w[0] + cos_a * w[1],
            w[2]
        };

        min_x = std::min(min_x, sx);
        min_y = std::min(min_y, sy);
        max_x = std::max(max_x, sx);
        max_y = std::max(max_y, sy);
    }

    const float pad_w = (max_x - min_x) * 0.12f;
    const float pad_h = (max_y - min_y) * 0.12f;
    out.bbox_x1 = std::clamp(min_x - pad_w, 0.0f, static_cast<float>(img_w));
    out.bbox_y1 = std::clamp(min_y - pad_h, 0.0f, static_cast<float>(img_h));
    out.bbox_x2 = std::clamp(max_x + pad_w, 0.0f, static_cast<float>(img_w));
    out.bbox_y2 = std::clamp(max_y + pad_h, 0.0f, static_cast<float>(img_h));

    // Reject degenerate skinny vertical sleeve/doorframe false locks when head is absent
    const float span_w = max_x - min_x;
    const float span_h = max_y - min_y;
    const bool head_seen =
        out.screen[LM_NOSE].visibility >= 0.45f ||
        out.screen[LM_LEFT_EAR].visibility >= 0.45f ||
        out.screen[LM_RIGHT_EAR].visibility >= 0.45f;
    if (span_h > 80.0f && span_w < span_h * 0.14f && !head_seen) {
        return {};
    }

    out.confidence = std::clamp(raw_conf, 0.0f, 1.0f);
    out.valid = true;
    return out;
}

} // namespace jaw
