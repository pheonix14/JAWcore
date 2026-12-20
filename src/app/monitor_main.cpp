#include "core/signal_sender.hpp"
#include "core/udp_protocol.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    uint16_t port = jaw::kDefaultUdpPort;
    int max_packets = 0; // 0 = unlimited
    if (argc >= 2) {
        const int p = std::atoi(argv[1]);
        if (p > 0 && p <= 65535) port = static_cast<uint16_t>(p);
    }
    if (argc >= 3) {
        max_packets = std::atoi(argv[2]);
    }

    jaw::UdpReceiver rx;
    if (!rx.bind_port("127.0.0.1", port)) {
        std::fprintf(stderr, "Failed to bind UDP receiver on 127.0.0.1:%u\n", port);
        return 1;
    }

    std::printf("JAW monitor listening on 127.0.0.1:%u (packet size=%zu bytes)\n",
                rx.bound_port(), sizeof(jaw::JawPosePacketV1));

    int received = 0;
    int invalid = 0;
    std::vector<uint8_t> buf;
    while (max_packets <= 0 || received < max_packets) {
        if (!rx.receive(buf, 500)) {
            continue;
        }
        jaw::JawPosePacketV1 pkt{};
        if (!jaw::decode_packet(buf.data(), buf.size(), pkt)) {
            ++invalid;
            std::printf("[WARN] Dropped invalid packet (%zu bytes, invalid=%d)\n",
                        buf.size(), invalid);
            continue;
        }
        ++received;
        const std::string json = jaw::format_packet_json(pkt);
        std::printf("%s | RArmQ=(%.2f,%.2f,%.2f,%.2f)\n",
                    json.c_str(),
                    pkt.bone_quats[jaw::BONE_UPPER_ARM_R][0],
                    pkt.bone_quats[jaw::BONE_UPPER_ARM_R][1],
                    pkt.bone_quats[jaw::BONE_UPPER_ARM_R][2],
                    pkt.bone_quats[jaw::BONE_UPPER_ARM_R][3]);
        std::fflush(stdout);
    }
    return 0;
}
