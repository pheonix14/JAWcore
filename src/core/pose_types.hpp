#pragma once

#include "core/math_types.hpp"

#include <array>
#include <cstdint>
#include <utility>

namespace jaw {

constexpr int kNumPoseLandmarks = 33;
constexpr int kNumSolvedBones = 15;

// MediaPipe BlazePose 33-landmark indices
enum PoseLandmark : int {
    LM_NOSE = 0,
    LM_LEFT_EYE_INNER = 1,
    LM_LEFT_EYE = 2,
    LM_LEFT_EYE_OUTER = 3,
    LM_RIGHT_EYE_INNER = 4,
    LM_RIGHT_EYE = 5,
    LM_RIGHT_EYE_OUTER = 6,
    LM_LEFT_EAR = 7,
    LM_RIGHT_EAR = 8,
    LM_MOUTH_LEFT = 9,
    LM_MOUTH_RIGHT = 10,
    LM_LEFT_SHOULDER = 11,
    LM_RIGHT_SHOULDER = 12,
    LM_LEFT_ELBOW = 13,
    LM_RIGHT_ELBOW = 14,
    LM_LEFT_WRIST = 15,
    LM_RIGHT_WRIST = 16,
    LM_LEFT_PINKY = 17,
    LM_RIGHT_PINKY = 18,
    LM_LEFT_INDEX = 19,
    LM_RIGHT_INDEX = 20,
    LM_LEFT_THUMB = 21,
    LM_RIGHT_THUMB = 22,
    LM_LEFT_HIP = 23,
    LM_RIGHT_HIP = 24,
    LM_LEFT_KNEE = 25,
    LM_RIGHT_KNEE = 26,
    LM_LEFT_ANKLE = 27,
    LM_RIGHT_ANKLE = 28,
    LM_LEFT_HEEL = 29,
    LM_RIGHT_HEEL = 30,
    LM_LEFT_FOOT_INDEX = 31,
    LM_RIGHT_FOOT_INDEX = 32
};

// Core bones exported for Unreal Engine 5 Mannequin (Manny/Quinn) Phase 2 mapping
enum BoneId : int {
    BONE_PELVIS = 0,
    BONE_SPINE = 1,
    BONE_HEAD = 2,
    BONE_UPPER_ARM_L = 3,
    BONE_LOWER_ARM_L = 4,
    BONE_HAND_L = 5,
    BONE_UPPER_ARM_R = 6,
    BONE_LOWER_ARM_R = 7,
    BONE_HAND_R = 8,
    BONE_THIGH_L = 9,
    BONE_CALF_L = 10,
    BONE_FOOT_L = 11,
    BONE_THIGH_R = 12,
    BONE_CALF_R = 13,
    BONE_FOOT_R = 14
};

inline const char* bone_name(BoneId id) {
    static constexpr const char* kNames[kNumSolvedBones] = {
        "pelvis", "spine_02", "head",
        "upperarm_l", "lowerarm_l", "hand_l",
        "upperarm_r", "lowerarm_r", "hand_r",
        "thigh_l", "calf_l", "foot_l",
        "thigh_r", "calf_r", "foot_r"
    };
    const int idx = static_cast<int>(id);
    if (idx < 0 || idx >= kNumSolvedBones) return "unknown";
    return kNames[idx];
}

enum class ActionState : uint8_t {
    Idle = 0,
    Walk = 1,
    Run = 2,
    Crouch = 3,
    Jump = 4
};

inline const char* action_name(ActionState s) {
    switch (s) {
        case ActionState::Idle: return "IDLE";
        case ActionState::Walk: return "WALK";
        case ActionState::Run: return "RUN";
        case ActionState::Crouch: return "CROUCH";
        case ActionState::Jump: return "JUMP";
    }
    return "UNKNOWN";
}

struct Landmark {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float visibility = 0.0f;
    float presence = 0.0f;
};

struct GaitMetrics {
    ActionState action = ActionState::Idle;
    float speed = 0.0f;          // Normalized [0.0, 1.0]
    float cadence_hz = 0.0f;     // Estimated steps per second
    float torso_lean_deg = 0.0f; // Forward/back lean
    float facing_yaw_deg = 0.0f; // Shoulder line yaw relative to camera
};

struct PoseEstimate {
    bool valid = false;
    float confidence = 0.0f;
    float bbox_x1 = 0.0f;
    float bbox_y1 = 0.0f;
    float bbox_x2 = 0.0f;
    float bbox_y2 = 0.0f;
    float depth_offset_m = 0.0f; // +forward (toward camera), -backward (away)
    float body_yaw_deg = 0.0f;   // smooth torso turn angle (-75..+75 deg)
    float head_yaw_deg = 0.0f;   // smooth head turn angle relative to shoulders
    float head_pitch_deg = 0.0f; // smooth head tilt up/down
    std::array<Landmark, kNumPoseLandmarks> screen{};
    std::array<Vec3, kNumPoseLandmarks> world{};
};

struct SolvedPose {
    bool valid = false;
    bool calibrated = false;
    float confidence = 0.0f;
    float depth_offset_m = 0.0f;
    float body_yaw_deg = 0.0f;
    float head_yaw_deg = 0.0f;
    float head_pitch_deg = 0.0f;
    std::array<Quat, kNumSolvedBones> bone_rotations{};
    std::array<Vec3, kNumPoseLandmarks> world_ue{};
    Vec3 hip_center_screen{};
    GaitMetrics gait{};
};

// Skeleton edges for 2D overlay visualization (body + limbs + hands only; no eye/mouth tracking)
inline bool is_face_detail_landmark(int idx) {
    return (idx >= LM_LEFT_EYE_INNER && idx <= LM_RIGHT_EYE_OUTER) ||
           idx == LM_MOUTH_LEFT || idx == LM_MOUTH_RIGHT;
}

inline constexpr std::array<std::pair<int, int>, 18> kSkeletonEdges = {{
    {LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER},
    {LM_LEFT_SHOULDER, LM_LEFT_HIP},
    {LM_RIGHT_SHOULDER, LM_RIGHT_HIP},
    {LM_LEFT_HIP, LM_RIGHT_HIP},
    {LM_LEFT_SHOULDER, LM_LEFT_ELBOW},
    {LM_LEFT_ELBOW, LM_LEFT_WRIST},
    {LM_LEFT_WRIST, LM_LEFT_INDEX},
    {LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW},
    {LM_RIGHT_ELBOW, LM_RIGHT_WRIST},
    {LM_RIGHT_WRIST, LM_RIGHT_INDEX},
    {LM_LEFT_HIP, LM_LEFT_KNEE},
    {LM_LEFT_KNEE, LM_LEFT_ANKLE},
    {LM_LEFT_ANKLE, LM_LEFT_HEEL},
    {LM_LEFT_ANKLE, LM_LEFT_FOOT_INDEX},
    {LM_RIGHT_HIP, LM_RIGHT_KNEE},
    {LM_RIGHT_KNEE, LM_RIGHT_ANKLE},
    {LM_RIGHT_ANKLE, LM_RIGHT_HEEL},
    {LM_RIGHT_ANKLE, LM_RIGHT_FOOT_INDEX}
}};

} // namespace jaw
