#include "core/signal_sender.hpp"

#include <cstring>
#include <mutex>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace jaw {

namespace {

#ifdef _WIN32
std::mutex g_wsa_mutex;
int g_wsa_refs = 0;

bool ensure_wsa() {
    std::lock_guard<std::mutex> lock(g_wsa_mutex);
    if (g_wsa_refs == 0) {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            return false;
        }
    }
    ++g_wsa_refs;
    return true;
}

void release_wsa() {
    std::lock_guard<std::mutex> lock(g_wsa_mutex);
    if (g_wsa_refs > 0) {
        --g_wsa_refs;
        if (g_wsa_refs == 0) {
            WSACleanup();
        }
    }
}
#endif

} // namespace

UdpSender::UdpSender() {
#ifdef _WIN32
    ensure_wsa();
#endif
}

UdpSender::~UdpSender() {
#ifdef _WIN32
    const SOCKET s = static_cast<SOCKET>(socket_handle_);
    if (s != INVALID_SOCKET) {
        closesocket(s);
        socket_handle_ = static_cast<uintptr_t>(INVALID_SOCKET);
    }
    release_wsa();
#endif
}

bool UdpSender::configure(const std::string& ipv4_host, uint16_t port) {
#ifdef _WIN32
    if (port == 0 || ipv4_host.empty()) {
        ready_ = false;
        return false;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, ipv4_host.c_str(), &addr.sin_addr) != 1) {
        ready_ = false;
        return false;
    }

    SOCKET s = static_cast<SOCKET>(socket_handle_);
    if (s == INVALID_SOCKET) {
        s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (s == INVALID_SOCKET) {
            ready_ = false;
            return false;
        }
        u_long nonblock = 1;
        ioctlsocket(s, FIONBIO, &nonblock);
        socket_handle_ = static_cast<uintptr_t>(s);
    }

    std::memset(addr_storage_, 0, sizeof(addr_storage_));
    std::memcpy(addr_storage_, &addr, sizeof(addr));
    addr_len_ = static_cast<int>(sizeof(addr));
    host_ = ipv4_host;
    port_ = port;
    ready_ = true;
    return true;
#else
    (void)ipv4_host;
    (void)port;
    return false;
#endif
}

bool UdpSender::send(const uint8_t* data, size_t len) {
#ifdef _WIN32
    if (!ready_ || !data || len == 0) {
        return false;
    }
    const SOCKET s = static_cast<SOCKET>(socket_handle_);
    const auto* addr = reinterpret_cast<const sockaddr*>(addr_storage_);
    const int sent = sendto(s, reinterpret_cast<const char*>(data), static_cast<int>(len), 0, addr, addr_len_);
    if (sent == static_cast<int>(len)) {
        ++packets_sent_;
        return true;
    }
    ++send_errors_;
    return false;
#else
    (void)data;
    (void)len;
    return false;
#endif
}

UdpReceiver::UdpReceiver() {
#ifdef _WIN32
    ensure_wsa();
#endif
}

UdpReceiver::~UdpReceiver() {
    close_socket();
#ifdef _WIN32
    release_wsa();
#endif
}

void UdpReceiver::close_socket() {
#ifdef _WIN32
    const SOCKET s = static_cast<SOCKET>(socket_handle_);
    if (s != INVALID_SOCKET) {
        closesocket(s);
        socket_handle_ = static_cast<uintptr_t>(INVALID_SOCKET);
    }
    bound_port_ = 0;
#endif
}

bool UdpReceiver::bind_port(const std::string& ipv4_host, uint16_t port) {
#ifdef _WIN32
    close_socket();
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, ipv4_host.c_str(), &addr.sin_addr) != 1) {
        return false;
    }

    const SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) {
        return false;
    }
    int reuse = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    if (bind(s, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        closesocket(s);
        return false;
    }

    sockaddr_in actual{};
    int actual_len = sizeof(actual);
    if (getsockname(s, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    } else {
        bound_port_ = port;
    }

    u_long nonblock = 1;
    ioctlsocket(s, FIONBIO, &nonblock);
    socket_handle_ = static_cast<uintptr_t>(s);
    return true;
#else
    (void)ipv4_host;
    (void)port;
    return false;
#endif
}

bool UdpReceiver::receive(std::vector<uint8_t>& out_buf, int timeout_ms) {
#ifdef _WIN32
    const SOCKET s = static_cast<SOCKET>(socket_handle_);
    if (s == INVALID_SOCKET) {
        return false;
    }

    fd_set readfds;
    FD_ZERO(&readfds);
    FD_SET(s, &readfds);

    timeval tv{};
    const int clamped_ms = timeout_ms < 0 ? 0 : timeout_ms;
    tv.tv_sec = clamped_ms / 1000;
    tv.tv_usec = (clamped_ms % 1000) * 1000;

    const int ready = select(0, &readfds, nullptr, nullptr, &tv);
    if (ready <= 0) {
        return false;
    }

    out_buf.resize(2048);
    sockaddr_in from{};
    int from_len = sizeof(from);
    const int n = recvfrom(
        s,
        reinterpret_cast<char*>(out_buf.data()),
        static_cast<int>(out_buf.size()),
        0,
        reinterpret_cast<sockaddr*>(&from),
        &from_len);
    if (n <= 0) {
        out_buf.clear();
        return false;
    }
    out_buf.resize(static_cast<size_t>(n));
    return true;
#else
    (void)out_buf;
    (void)timeout_ms;
    return false;
#endif
}

} // namespace jaw
