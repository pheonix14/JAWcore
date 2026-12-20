#include "core/signal_sender.hpp"
#include "core/udp_protocol.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    uint16_t port = jaw::kDefaultUdpPort;
    int max_packets = 0;
    if (argc >= 2) {
        const int p = std::atoi(argv[1]);
        if (p <= 0 || p > 65535) {
            std::fprintf(stderr, "Invalid port '%s' (expected 1..65535)\n", argv[1]);
            return 1;
        }
        port = static_cast<uint16_t>(p);
    }
    if (argc >= 3) {
        max_packets = std::atoi(argv[2]);
    }

    jaw::UdpReceiver rx;
    if (!rx.bind_port("127.0.0.1", port)) {
        std::fprintf(stderr, "Failed to bind UDP receiver on 127.0.0.1:%u\n", port);
        return 1;
    }

    std::printf("JAWcore monitor listening on 127.0.0.1:%u (JAW1=%zuB JAW2=%zuB JAWH=%zuB)\n",
                rx.bound_port(),
                sizeof(jaw::JawPosePacketV1),
                sizeof(jaw::JawPosePacketV2),
                sizeof(jaw::JawHandPacketV1));

    int received = 0;
    int invalid = 0;
    std::vector<uint8_t> buf;
    while (max_packets <= 0 || received < max_packets) {
        if (!rx.receive(buf, 500)) {
            continue;
        }
        jaw::JawPosePacketV2 v2{};
        jaw::JawPosePacketV1 v1{};
        jaw::JawHandPacketV1 hp{};
        if (jaw::decode_packet_v2(buf.data(), buf.size(), v2)) {
            ++received;
            std::printf("%s | RArmQ=(%.2f,%.2f,%.2f,%.2f)\n",
                        jaw::format_packet_v2_json(v2).c_str(),
                        v2.bone_quats[jaw::BONE_UPPER_ARM_R][0],
                        v2.bone_quats[jaw::BONE_UPPER_ARM_R][1],
                        v2.bone_quats[jaw::BONE_UPPER_ARM_R][2],
                        v2.bone_quats[jaw::BONE_UPPER_ARM_R][3]);
        } else if (jaw::decode_packet(buf.data(), buf.size(), v1)) {
            ++received;
            std::printf("%s\n", jaw::format_packet_json(v1).c_str());
        } else if (jaw::decode_hand_packet(buf.data(), buf.size(), hp)) {
            ++received;
            std::printf("[HAND %s] seq=%u conf=%.2f grab=%d strength=%.2f pinch=%.2f\n",
                        hp.hand_index == 0 ? "L" : "R",
                        hp.seq, hp.confidence, hp.is_grabbing, hp.grab_strength, hp.pinch_ratio);
        } else {
            ++invalid;
            std::printf("[WARN] Dropped invalid packet (%zu bytes, invalid=%d)\n",
                        buf.size(), invalid);
        }
        std::fflush(stdout);
    }
    return 0;
}
