#include "core/udp_protocol.hpp"

#include <algorithm>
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

bool packet_v2_floats_finite(const JawPosePacketV2& p) {
    if (!std::isfinite(p.confidence) || !std::isfinite(p.speed) ||
        !std::isfinite(p.cadence_hz) || !std::isfinite(p.torso_lean_deg) ||
        !std::isfinite(p.facing_yaw_deg) || !std::isfinite(p.speaking_level)) {
        return false;
    }
    for (int h = 0; h < 2; ++h) {
        if (!std::isfinite(p.hand_grab_strength[h]) || !std::isfinite(p.hand_pinch_ratio[h])) {
            return false;
        }
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(p.hand_wrist_ue[h][c])) return false;
        }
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

bool hand_packet_floats_finite(const JawHandPacketV1& p) {
    if (!std::isfinite(p.confidence) || !std::isfinite(p.grab_strength) ||
        !std::isfinite(p.pinch_ratio)) {
        return false;
    }
    for (int i = 0; i < kNumHandLandmarks; ++i) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(p.landmarks_ue[i][c])) return false;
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
    if (!data || len != sizeof(JawPosePacketV1)) return false;
    JawPosePacketV1 tmp{};
    std::memcpy(&tmp, data, sizeof(JawPosePacketV1));
    if (tmp.magic != kJawPacketMagic || tmp.version != kJawPacketVersion) return false;
    if (tmp.action > static_cast<uint8_t>(ActionState::Jump)) return false;
    const size_t crc_len = sizeof(JawPosePacketV1) - sizeof(uint32_t);
    if (tmp.crc32 != compute_crc32(data, crc_len)) return false;
    if (!packet_floats_finite(tmp)) return false;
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

JawPosePacketV2 build_packet_v2(
    const SolvedPose& pose,
    const std::array<HandPoseEstimate, 2>& hands,
    float speaking_level,
    uint32_t seq,
    uint64_t timestamp_us) {
    JawPosePacketV2 pkt{};
    pkt.magic = kJawPacketV2Magic;
    pkt.version = kJawPacketV2Version;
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
    pkt.speaking_level = std::clamp(clean_float(speaking_level, 0.0f), 0.0f, 1.0f);

    for (size_t h = 0; h < 2; ++h) {
        pkt.hand_valid[h] = hands[h].valid ? 1u : 0u;
        pkt.hand_grabbing[h] = (hands[h].valid && hands[h].is_grabbing) ? 1u : 0u;
        pkt.hand_grab_strength[h] = hands[h].valid ? std::clamp(clean_float(hands[h].grab_strength), 0.0f, 1.0f) : 0.0f;
        pkt.hand_pinch_ratio[h] = hands[h].valid ? std::clamp(clean_float(hands[h].pinch_ratio, 1.0f), 0.0f, 4.0f) : 1.0f;
        if (hands[h].valid) {
            const Vec3 w_ue = mp_to_ue(hands[h].world[HLM_WRIST]);
            pkt.hand_wrist_ue[h][0] = clean_float(w_ue.x);
            pkt.hand_wrist_ue[h][1] = clean_float(w_ue.y);
            pkt.hand_wrist_ue[h][2] = clean_float(w_ue.z);
        }
    }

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

    const size_t crc_len = sizeof(JawPosePacketV2) - sizeof(uint32_t);
    pkt.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(&pkt), crc_len);
    return pkt;
}

std::vector<uint8_t> encode_packet_v2(const JawPosePacketV2& pkt) {
    JawPosePacketV2 copy = pkt;
    copy.magic = kJawPacketV2Magic;
    copy.version = kJawPacketV2Version;
    copy.confidence = clean_float(copy.confidence);
    copy.speed = clean_float(copy.speed);
    copy.cadence_hz = clean_float(copy.cadence_hz);
    copy.torso_lean_deg = clean_float(copy.torso_lean_deg);
    copy.facing_yaw_deg = clean_float(copy.facing_yaw_deg);
    copy.speaking_level = std::clamp(clean_float(copy.speaking_level), 0.0f, 1.0f);
    for (int h = 0; h < 2; ++h) {
        copy.hand_grab_strength[h] = clean_float(copy.hand_grab_strength[h]);
        copy.hand_pinch_ratio[h] = clean_float(copy.hand_pinch_ratio[h], 1.0f);
        for (int c = 0; c < 3; ++c) copy.hand_wrist_ue[h][c] = clean_float(copy.hand_wrist_ue[h][c]);
    }
    for (int b = 0; b < kNumSolvedBones; ++b) {
        if (!std::isfinite(copy.bone_quats[b][0]) || !std::isfinite(copy.bone_quats[b][1]) ||
            !std::isfinite(copy.bone_quats[b][2]) || !std::isfinite(copy.bone_quats[b][3])) {
            copy.bone_quats[b][0] = 1.0f;
            copy.bone_quats[b][1] = copy.bone_quats[b][2] = copy.bone_quats[b][3] = 0.0f;
        }
    }
    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        for (int c = 0; c < 3; ++c) copy.world_ue[i][c] = clean_float(copy.world_ue[i][c]);
    }
    const size_t crc_len = sizeof(JawPosePacketV2) - sizeof(uint32_t);
    copy.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(&copy), crc_len);

    std::vector<uint8_t> bytes(sizeof(JawPosePacketV2));
    std::memcpy(bytes.data(), &copy, sizeof(JawPosePacketV2));
    return bytes;
}

bool decode_packet_v2(const uint8_t* data, size_t len, JawPosePacketV2& out_pkt) {
    if (!data || len != sizeof(JawPosePacketV2)) return false;
    JawPosePacketV2 tmp{};
    std::memcpy(&tmp, data, sizeof(JawPosePacketV2));
    if (tmp.magic != kJawPacketV2Magic || tmp.version != kJawPacketV2Version) return false;
    if (tmp.action > static_cast<uint8_t>(ActionState::Jump)) return false;
    const size_t crc_len = sizeof(JawPosePacketV2) - sizeof(uint32_t);
    if (tmp.crc32 != compute_crc32(data, crc_len)) return false;
    if (!packet_v2_floats_finite(tmp)) return false;
    out_pkt = tmp;
    return true;
}

std::string format_packet_v2_json(const JawPosePacketV2& pkt) {
    char buf[512];
    const ActionState act = pkt.action <= static_cast<uint8_t>(ActionState::Jump)
                                ? static_cast<ActionState>(pkt.action)
                                : ActionState::Idle;
    std::snprintf(
        buf,
        sizeof(buf),
        "{\"v\":2,\"seq\":%u,\"valid\":%d,\"cal\":%d,\"conf\":%.2f,\"action\":\"%s\","
        "\"spd\":%.2f,\"cad\":%.1f,\"speak\":%.2f,"
        "\"handL\":\"%s(%.2f)\",\"handR\":\"%s(%.2f)\"}",
        pkt.seq,
        (pkt.flags & kFlagValid) ? 1 : 0,
        (pkt.flags & kFlagCalibrated) ? 1 : 0,
        pkt.confidence,
        action_name(act),
        pkt.speed,
        pkt.cadence_hz,
        pkt.speaking_level,
        pkt.hand_valid[0] ? (pkt.hand_grabbing[0] ? "GRAB" : "OPEN") : "NONE",
        pkt.hand_grab_strength[0],
        pkt.hand_valid[1] ? (pkt.hand_grabbing[1] ? "GRAB" : "OPEN") : "NONE",
        pkt.hand_grab_strength[1]);
    return std::string(buf);
}

JawHandPacketV1 build_hand_packet(
    const HandPoseEstimate& hand,
    uint8_t hand_index,
    uint32_t seq,
    uint64_t timestamp_us) {
    JawHandPacketV1 pkt{};
    pkt.magic = kJawHandMagic;
    pkt.version = kJawHandVersion;
    pkt.hand_index = hand_index > 1u ? 1u : hand_index;
    pkt.is_grabbing = (hand.valid && hand.is_grabbing) ? 1u : 0u;
    pkt.seq = seq;
    pkt.timestamp_us = timestamp_us;
    pkt.confidence = hand.valid ? clean_float(hand.confidence) : 0.0f;
    pkt.grab_strength = hand.valid ? std::clamp(clean_float(hand.grab_strength), 0.0f, 1.0f) : 0.0f;
    pkt.pinch_ratio = hand.valid ? std::clamp(clean_float(hand.pinch_ratio, 1.0f), 0.0f, 4.0f) : 1.0f;
    if (hand.valid) {
        for (int i = 0; i < kNumHandLandmarks; ++i) {
            const Vec3 u = mp_to_ue(hand.world[static_cast<size_t>(i)]);
            pkt.landmarks_ue[i][0] = clean_float(u.x);
            pkt.landmarks_ue[i][1] = clean_float(u.y);
            pkt.landmarks_ue[i][2] = clean_float(u.z);
        }
    }
    const size_t crc_len = sizeof(JawHandPacketV1) - sizeof(uint32_t);
    pkt.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(&pkt), crc_len);
    return pkt;
}

std::vector<uint8_t> encode_hand_packet(const JawHandPacketV1& pkt) {
    JawHandPacketV1 copy = pkt;
    copy.magic = kJawHandMagic;
    copy.version = kJawHandVersion;
    copy.confidence = clean_float(copy.confidence);
    copy.grab_strength = clean_float(copy.grab_strength);
    copy.pinch_ratio = clean_float(copy.pinch_ratio, 1.0f);
    for (int i = 0; i < kNumHandLandmarks; ++i) {
        for (int c = 0; c < 3; ++c) copy.landmarks_ue[i][c] = clean_float(copy.landmarks_ue[i][c]);
    }
    const size_t crc_len = sizeof(JawHandPacketV1) - sizeof(uint32_t);
    copy.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(&copy), crc_len);

    std::vector<uint8_t> bytes(sizeof(JawHandPacketV1));
    std::memcpy(bytes.data(), &copy, sizeof(JawHandPacketV1));
    return bytes;
}

bool decode_hand_packet(const uint8_t* data, size_t len, JawHandPacketV1& out_pkt) {
    if (!data || len != sizeof(JawHandPacketV1)) return false;
    JawHandPacketV1 tmp{};
    std::memcpy(&tmp, data, sizeof(JawHandPacketV1));
    if (tmp.magic != kJawHandMagic || tmp.version != kJawHandVersion) return false;
    if (tmp.hand_index > 1u) return false;
    const size_t crc_len = sizeof(JawHandPacketV1) - sizeof(uint32_t);
    if (tmp.crc32 != compute_crc32(data, crc_len)) return false;
    if (!hand_packet_floats_finite(tmp)) return false;
    out_pkt = tmp;
    return true;
}

} // namespace jaw
