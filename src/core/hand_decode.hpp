#pragma once

#include "core/math_types.hpp"
#include "core/mediapipe_decode.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace jaw {

constexpr int kNumHandLandmarks = 21;

enum HandLandmark : int {
    HLM_WRIST = 0,
    HLM_THUMB_CMC = 1,
    HLM_THUMB_MCP = 2,
    HLM_THUMB_IP = 3,
    HLM_THUMB_TIP = 4,
    HLM_INDEX_MCP = 5,
    HLM_INDEX_PIP = 6,
    HLM_INDEX_DIP = 7,
    HLM_INDEX_TIP = 8,
    HLM_MIDDLE_MCP = 9,
    HLM_MIDDLE_PIP = 10,
    HLM_MIDDLE_DIP = 11,
    HLM_MIDDLE_TIP = 12,
    HLM_RING_MCP = 13,
    HLM_RING_PIP = 14,
    HLM_RING_DIP = 15,
    HLM_RING_TIP = 16,
    HLM_PINKY_MCP = 17,
    HLM_PINKY_PIP = 18,
    HLM_PINKY_DIP = 19,
    HLM_PINKY_TIP = 20
};

inline constexpr std::array<std::pair<int, int>, 21> kHandEdges = {{
    {0, 1}, {1, 2}, {2, 3}, {3, 4},
    {0, 5}, {5, 6}, {6, 7}, {7, 8},
    {0, 9}, {9, 10}, {10, 11}, {11, 12},
    {0, 13}, {13, 14}, {14, 15}, {15, 16},
    {0, 17}, {17, 18}, {18, 19}, {19, 20},
    {5, 9}
}};

struct PalmDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    Vec2 kp[7]{}; // [0]=wrist, [1]=index_mcp, [2]=middle_mcp, [3]=ring_mcp, [4]=pinky_mcp, [5..6]=thumb
    float score = 0.0f;
};

struct HandPoseEstimate {
    bool valid = false;
    bool is_right = true;
    float confidence = 0.0f;
    bool is_grabbing = false;
    float grab_strength = 0.0f; // [0.0, 1.0] smooth analog pinch strength (Meta Quest PinchStrength style)
    float pinch_ratio = 1.0f;   // thumb-index distance / palm size (normalized, scale-invariant)
    std::array<Vec3, kNumHandLandmarks> screen{};
    std::array<Vec3, kNumHandLandmarks> world{};
};

// Generates exact 2016 BlazePalm SSD anchors: 24x24 (2/cell) + 12x12 (6/cell).
std::vector<Vec2> generate_palm_anchors();

// Decodes palm detector outputs ([1, num_anchors, 18] regressors, [1, num_anchors, 1] scores).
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
    const std::vector<Vec2>& anchors);

PoseRoi hand_roi_from_palm(const PalmDetection& det, float enlarge = 2.6f);
PoseRoi hand_roi_from_landmarks(const HandPoseEstimate& prev, float enlarge = 1.85f);

HandPoseEstimate decode_hand_landmarks(
    const float* raw_landmarks_63,
    float raw_conf,
    float raw_handedness,
    const float* raw_world_63,
    const PoseRoi& roi,
    float conf_thresh);

// Hysteresis pinch + analog strength detector modeled on Meta Quest Interaction SDK.
class GrabDetector {
public:
    void reset();
    void update(HandPoseEstimate& hand);

private:
    bool grabbing_ = false;
    float strength_ = 0.0f;
    int enter_frames_ = 0;
    int missed_frames_ = 0;
};

} // namespace jaw
