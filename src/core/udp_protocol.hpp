#pragma once

#include "core/pose_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace jaw {

constexpr uint32_t kJawPacketMagic = 0x4A415731u; // "JAW1"
constexpr uint16_t kJawPacketVersion = 1u;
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
#pragma pack(pop)

static_assert(sizeof(JawPosePacketV1) < 1200, "UDP packet must stay under safe MTU");

uint32_t compute_crc32(const uint8_t* data, size_t len);

JawPosePacketV1 build_packet(const SolvedPose& pose, uint32_t seq, uint64_t timestamp_us);
std::vector<uint8_t> encode_packet(const JawPosePacketV1& pkt);
bool decode_packet(const uint8_t* data, size_t len, JawPosePacketV1& out_pkt);
std::string format_packet_json(const JawPosePacketV1& pkt);

} // namespace jaw
