#pragma once

#include "core/math_types.hpp"
#include "core/pose_types.hpp"

#include <vector>

namespace jaw {

struct PersonDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    Vec2 kp[4]{}; // [0]=mid_hip, [1]=full_body, [2]=mid_shoulder, [3]=upper_body
    float score = 0.0f;
};

struct PoseRoi {
    float cx = 0.0f;
    float cy = 0.0f;
    float size_px = 256.0f;
    float angle_rad = 0.0f;
};

float safe_sigmoid(float x);

// Generates the 2254 BlazePose person-detection SSD anchors:
// 28x28 (2/cell) + 14x14 (2/cell) + 7x7 (6/cell).
std::vector<Vec2> generate_blazepose_anchors();

// Decodes person detector outputs ([1, num_anchors, 12] regressors, [1, num_anchors, 1] scores)
// and applies greedy NMS. pad_x/pad_y are in source-image pixel units.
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
    const std::vector<Vec2>& anchors);

PoseRoi roi_from_person(const PersonDetection& det, float enlarge = 1.0f);
PoseRoi roi_from_landmarks(const PoseEstimate& prev, float enlarge = 1.25f);

// Decodes BlazePose pose outputs:
// raw_landmarks_195: [1, 195] -> 39 x (x, y, z, vis_logit, pres_logit)
// raw_conf: scalar pose presence confidence
// raw_world_117: [1, 117] -> 39 x (x, y, z) metric world coords
PoseEstimate decode_pose_landmarks(
    const float* raw_landmarks_195,
    float raw_conf,
    const float* raw_world_117,
    const PoseRoi& roi,
    int img_w,
    int img_h,
    float conf_thresh);

} // namespace jaw
