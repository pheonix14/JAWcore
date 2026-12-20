#pragma once

#include "core/hand_decode.hpp"
#include "core/pose_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace jaw {

constexpr uint32_t kJawPacketMagic = 0x4A415731u;   // "JAW1" (v1 body)
constexpr uint16_t kJawPacketVersion = 1u;
constexpr uint32_t kJawPacketV2Magic = 0x4A415732u; // "JAW2" (v2 body + mic + grab summary)
constexpr uint16_t kJawPacketV2Version = 2u;
constexpr uint32_t kJawHandMagic = 0x4A415748u;     // "JAWH" (21-landmark hand stream)
constexpr uint16_t kJawHandVersion = 1u;
constexpr uint16_t kDefaultUdpPort = 11236u;
constexpr uint16_t kFlagValid = 1u << 0;
constexpr uint16_t kFlagCalibrated = 1u << 1;

#pragma pack(push, 1)
struct JawPosePacketV1 {
    uint32_t magic = kJawPacketMagic;
    uint16_t version = kJawPacketVersion;
    uint16_t flags = 0;
    uint32_t seq = 0;
    uint64_t timestamp_us = 0;
    float confidence = 0.0f;
    uint8_t action = 0;
    uint8_t reserved[3]{};
    float speed = 0.0f;
    float cadence_hz = 0.0f;
    float torso_lean_deg = 0.0f;
    float facing_yaw_deg = 0.0f;
    // Component-space bone segment orientations (w, x, y, z) in UE left-handed Z-up.
    // NOT parent-relative locals; Phase 2 Live Link maps these directly without double-rotating children.
    float bone_quats[kNumSolvedBones][4]{};
    float world_ue[kNumPoseLandmarks][3]{}; // x, y, z (meters, UE left-handed Z-up)
    uint32_t crc32 = 0;
};

struct JawPosePacketV2 {
    uint32_t magic = kJawPacketV2Magic;
    uint16_t version = kJawPacketV2Version;
    uint16_t flags = 0;
    uint32_t seq = 0;
    uint64_t timestamp_us = 0;
    float confidence = 0.0f;
    uint8_t action = 0;
    uint8_t hand_valid[2]{};      // [0]=left, [1]=right
    uint8_t hand_grabbing[2]{};   // [0]=left, [1]=right
    uint8_t reserved[3]{};
    float speed = 0.0f;
    float cadence_hz = 0.0f;
    float torso_lean_deg = 0.0f;
    float facing_yaw_deg = 0.0f;
    float speaking_level = 0.0f;  // [0.0, 1.0] mic RMS speaking envelope for mouth animation
    float hand_grab_strength[2]{};
    float hand_pinch_ratio[2]{};
    float hand_wrist_ue[2][3]{};
    // Component-space bone segment orientations (w, x, y, z) in UE left-handed Z-up.
    float bone_quats[kNumSolvedBones][4]{};
    float world_ue[kNumPoseLandmarks][3]{};
    uint32_t crc32 = 0;
};

struct JawHandPacketV1 {
    uint32_t magic = kJawHandMagic;
    uint16_t version = kJawHandVersion;
    uint8_t hand_index = 0;       // 0=left, 1=right
    uint8_t is_grabbing = 0;
    uint32_t seq = 0;
    uint64_t timestamp_us = 0;
    float confidence = 0.0f;
    float grab_strength = 0.0f;
    float pinch_ratio = 1.0f;
    float landmarks_ue[kNumHandLandmarks][3]{};
    uint32_t crc32 = 0;
};
#pragma pack(pop)

static_assert(sizeof(JawPosePacketV1) < 1200, "UDP v1 packet must stay under safe MTU");
static_assert(sizeof(JawPosePacketV2) < 1200, "UDP v2 packet must stay under safe MTU");
static_assert(sizeof(JawHandPacketV1) < 1200, "UDP hand packet must stay under safe MTU");

uint32_t compute_crc32(const uint8_t* data, size_t len);

JawPosePacketV1 build_packet(const SolvedPose& pose, uint32_t seq, uint64_t timestamp_us);
std::vector<uint8_t> encode_packet(const JawPosePacketV1& pkt);
bool decode_packet(const uint8_t* data, size_t len, JawPosePacketV1& out_pkt);
std::string format_packet_json(const JawPosePacketV1& pkt);

JawPosePacketV2 build_packet_v2(
    const SolvedPose& pose,
    const std::array<HandPoseEstimate, 2>& hands,
    float speaking_level,
    uint32_t seq,
    uint64_t timestamp_us);
std::vector<uint8_t> encode_packet_v2(const JawPosePacketV2& pkt);
bool decode_packet_v2(const uint8_t* data, size_t len, JawPosePacketV2& out_pkt);
std::string format_packet_v2_json(const JawPosePacketV2& pkt);

JawHandPacketV1 build_hand_packet(
    const HandPoseEstimate& hand,
    uint8_t hand_index,
    uint32_t seq,
    uint64_t timestamp_us);
std::vector<uint8_t> encode_hand_packet(const JawHandPacketV1& pkt);
bool decode_hand_packet(const uint8_t* data, size_t len, JawHandPacketV1& out_pkt);

} // namespace jaw
