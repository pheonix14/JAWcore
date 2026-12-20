#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace jaw {

class UdpSender {
public:
    UdpSender();
    ~UdpSender();
    UdpSender(const UdpSender&) = delete;
    UdpSender& operator=(const UdpSender&) = delete;

    bool configure(const std::string& ipv4_host, uint16_t port);
    bool is_ready() const { return ready_; }
    bool send(const uint8_t* data, size_t len);
    std::string host() const { return host_; }
    uint16_t port() const { return port_; }
    uint64_t packets_sent() const { return packets_sent_; }
    uint64_t send_errors() const { return send_errors_; }

private:
    uintptr_t socket_handle_ = ~static_cast<uintptr_t>(0);
    bool ready_ = false;
    std::string host_ = "127.0.0.1";
    uint16_t port_ = 11236;
    uint8_t addr_storage_[64]{};
    int addr_len_ = 0;
    uint64_t packets_sent_ = 0;
    uint64_t send_errors_ = 0;
};

class UdpReceiver {
public:
    UdpReceiver();
    ~UdpReceiver();
    UdpReceiver(const UdpReceiver&) = delete;
    UdpReceiver& operator=(const UdpReceiver&) = delete;

    bool bind_port(const std::string& ipv4_host, uint16_t port);
    uint16_t bound_port() const { return bound_port_; }
    bool receive(std::vector<uint8_t>& out_buf, int timeout_ms);
    void close_socket();

private:
    uintptr_t socket_handle_ = ~static_cast<uintptr_t>(0);
    uint16_t bound_port_ = 0;
};

} // namespace jaw
