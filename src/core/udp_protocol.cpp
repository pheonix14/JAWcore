#include "core/udp_protocol.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace jaw {

namespace {

inline float clean_float(float v, float fallback = 0.0f) {
    return std::isfinite(v) ? v : fallback;
}

bool packet_floats_finite(const JawPosePacketV1& p) {
    if (!std::isfinite(p.confidence) || !std::isfinite(p.speed) ||
        !std::isfinite(p.cadence_hz) || !std::isfinite(p.torso_lean_deg) ||
        !std::isfinite(p.facing_yaw_deg)) {
        return false;
    }
    for (int b = 0; b < kNumSolvedBones; ++b) {
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(p.bone_quats[b][c])) return false;
        }
    }
    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(p.world_ue[i][c])) return false;
        }
    }
    return true;
}

} // namespace

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    if (!data && len > 0) return 0;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = (crc & 1u) ? 0xFFFFFFFFu : 0u;
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

JawPosePacketV1 build_packet(const SolvedPose& pose, uint32_t seq, uint64_t timestamp_us) {
    JawPosePacketV1 pkt{};
    pkt.magic = kJawPacketMagic;
    pkt.version = kJawPacketVersion;
    pkt.flags = 0;
    if (pose.valid) pkt.flags |= kFlagValid;
    if (pose.calibrated) pkt.flags |= kFlagCalibrated;
    pkt.seq = seq;
    pkt.timestamp_us = timestamp_us;
    pkt.confidence = clean_float(pose.confidence, 0.0f);
    pkt.action = static_cast<uint8_t>(pose.gait.action);
    pkt.speed = clean_float(pose.gait.speed, 0.0f);
    pkt.cadence_hz = clean_float(pose.gait.cadence_hz, 0.0f);
    pkt.torso_lean_deg = clean_float(pose.gait.torso_lean_deg, 0.0f);
    pkt.facing_yaw_deg = clean_float(pose.gait.facing_yaw_deg, 0.0f);

    for (int b = 0; b < kNumSolvedBones; ++b) {
        const Quat q = is_finite(pose.bone_rotations[static_cast<size_t>(b)])
                           ? normalize(pose.bone_rotations[static_cast<size_t>(b)])
                           : identity_quat();
        pkt.bone_quats[b][0] = q.w;
        pkt.bone_quats[b][1] = q.x;
        pkt.bone_quats[b][2] = q.y;
        pkt.bone_quats[b][3] = q.z;
    }

    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        const Vec3 v = pose.world_ue[static_cast<size_t>(i)];
        pkt.world_ue[i][0] = clean_float(v.x, 0.0f);
        pkt.world_ue[i][1] = clean_float(v.y, 0.0f);
        pkt.world_ue[i][2] = clean_float(v.z, 0.0f);
    }

    const size_t crc_len = sizeof(JawPosePacketV1) - sizeof(uint32_t);
    pkt.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(&pkt), crc_len);
    return pkt;
}

std::vector<uint8_t> encode_packet(const JawPosePacketV1& pkt) {
    JawPosePacketV1 copy = pkt;
    copy.magic = kJawPacketMagic;
    copy.version = kJawPacketVersion;
    copy.confidence = clean_float(copy.confidence, 0.0f);
    copy.speed = clean_float(copy.speed, 0.0f);
    copy.cadence_hz = clean_float(copy.cadence_hz, 0.0f);
    copy.torso_lean_deg = clean_float(copy.torso_lean_deg, 0.0f);
    copy.facing_yaw_deg = clean_float(copy.facing_yaw_deg, 0.0f);
    for (int b = 0; b < kNumSolvedBones; ++b) {
        if (!std::isfinite(copy.bone_quats[b][0]) || !std::isfinite(copy.bone_quats[b][1]) ||
            !std::isfinite(copy.bone_quats[b][2]) || !std::isfinite(copy.bone_quats[b][3])) {
            copy.bone_quats[b][0] = 1.0f;
            copy.bone_quats[b][1] = 0.0f;
            copy.bone_quats[b][2] = 0.0f;
            copy.bone_quats[b][3] = 0.0f;
        }
    }
    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        copy.world_ue[i][0] = clean_float(copy.world_ue[i][0], 0.0f);
        copy.world_ue[i][1] = clean_float(copy.world_ue[i][1], 0.0f);
        copy.world_ue[i][2] = clean_float(copy.world_ue[i][2], 0.0f);
    }
    const size_t crc_len = sizeof(JawPosePacketV1) - sizeof(uint32_t);
    copy.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(&copy), crc_len);

    std::vector<uint8_t> bytes(sizeof(JawPosePacketV1));
    std::memcpy(bytes.data(), &copy, sizeof(JawPosePacketV1));
    return bytes;
}

bool decode_packet(const uint8_t* data, size_t len, JawPosePacketV1& out_pkt) {
    if (!data || len != sizeof(JawPosePacketV1)) {
        return false;
    }
    JawPosePacketV1 tmp{};
    std::memcpy(&tmp, data, sizeof(JawPosePacketV1));
    if (tmp.magic != kJawPacketMagic || tmp.version != kJawPacketVersion) {
        return false;
    }
    if (tmp.action > static_cast<uint8_t>(ActionState::Jump)) {
        return false;
    }
    const size_t crc_len = sizeof(JawPosePacketV1) - sizeof(uint32_t);
    const uint32_t expected_crc = compute_crc32(data, crc_len);
    if (tmp.crc32 != expected_crc) {
        return false;
    }
    if (!packet_floats_finite(tmp)) {
        return false;
    }
    out_pkt = tmp;
    return true;
}

std::string format_packet_json(const JawPosePacketV1& pkt) {
    char buf[512];
    const ActionState act = pkt.action <= static_cast<uint8_t>(ActionState::Jump)
                                ? static_cast<ActionState>(pkt.action)
                                : ActionState::Idle;
    std::snprintf(
        buf,
        sizeof(buf),
        "{\"seq\":%u,\"ts_us\":%llu,\"valid\":%d,\"cal\":%d,\"conf\":%.3f,"
        "\"action\":\"%s\",\"speed\":%.3f,\"cadence_hz\":%.2f,"
        "\"lean_deg\":%.1f,\"yaw_deg\":%.1f}",
        pkt.seq,
        static_cast<unsigned long long>(pkt.timestamp_us),
        (pkt.flags & kFlagValid) ? 1 : 0,
        (pkt.flags & kFlagCalibrated) ? 1 : 0,
        pkt.confidence,
        action_name(act),
        pkt.speed,
        pkt.cadence_hz,
        pkt.torso_lean_deg,
        pkt.facing_yaw_deg);
    return std::string(buf);
}

} // namespace jaw
