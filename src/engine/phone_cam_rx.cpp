#include "engine/phone_cam_rx.hpp"

#include "core/logger.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <wincodec.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace jaw {

namespace {

constexpr uint32_t kMaxJpegBytes = 4u * 1024u * 1024u;

bool recv_all(SOCKET s, uint8_t* dst, size_t n, std::atomic<bool>& running) {
    size_t got = 0;
    while (got < n && running.load()) {
        const int r = recv(s, reinterpret_cast<char*>(dst + got), static_cast<int>(n - got), 0);
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r == 0) {
            return false;
        } else {
            const int err = WSAGetLastError();
            if (err == WSAEWOULDBLOCK || err == WSAEINTR) {
                Sleep(2);
                continue;
            }
            return false;
        }
    }
    return got == n;
}

bool decode_jpeg_wic_rgb24(const uint8_t* jpeg, size_t len, CameraFrame& out) {
    IWICImagingFactory* factory = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) return false;

    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    bool ok = false;

    if (SUCCEEDED(factory->CreateStream(&stream)) &&
        SUCCEEDED(stream->InitializeFromMemory(const_cast<BYTE*>(jpeg), static_cast<DWORD>(len))) &&
        SUCCEEDED(factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder)) &&
        SUCCEEDED(decoder->GetFrame(0, &frame)) &&
        SUCCEEDED(factory->CreateFormatConverter(&conv)) &&
        SUCCEEDED(conv->Initialize(frame, GUID_WICPixelFormat24bppRGB,
                                   WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
        UINT w = 0, h = 0;
        if (SUCCEEDED(conv->GetSize(&w, &h)) && w > 0 && h > 0 && w <= 4096 && h <= 4096) {
            const UINT stride = w * 3u;
            out.width = static_cast<int>(w);
            out.height = static_cast<int>(h);
            out.rgb24.resize(static_cast<size_t>(stride) * static_cast<size_t>(h));
            if (SUCCEEDED(conv->CopyPixels(nullptr, stride,
                                           static_cast<UINT>(out.rgb24.size()), out.rgb24.data()))) {
                ok = true;
            }
        }
    }

    if (conv) conv->Release();
    if (frame) frame->Release();
    if (decoder) decoder->Release();
    if (stream) stream->Release();
    factory->Release();
    return ok;
}

} // namespace

PhoneCamRx::PhoneCamRx() = default;

PhoneCamRx::~PhoneCamRx() { stop(); }

bool PhoneCamRx::start(uint16_t port) {
    stop();
    running_.store(true);
    thread_ = std::thread(&PhoneCamRx::server_loop, this, port);
    return true;
}

void PhoneCamRx::stop() {
    running_.store(false);
    connected_.store(false);
    if (thread_.joinable()) {
        thread_.join();
    }
}

bool PhoneCamRx::get_latest_frame(CameraFrame& out_frame, uint64_t& last_seen_id) {
    std::lock_guard<std::mutex> lock(frame_mutex_);
    if (frame_id_ == 0 || frame_id_ == last_seen_id) {
        return false;
    }
    out_frame = latest_;
    last_seen_id = frame_id_;
    return !out_frame.rgb24.empty();
}

void PhoneCamRx::send_feedback(bool left_pinch, bool right_pinch, float strength, float depth_m, float yaw_deg,
                               bool l_valid, bool r_valid,
                               float l_idx_x, float l_idx_y, float l_thm_x, float l_thm_y,
                               float r_idx_x, float r_idx_y, float r_thm_x, float r_thm_y) {
    auto q255 = [](float v) -> uint8_t {
        return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
    };
    uint8_t pkt[24]{};
    pkt[0] = 'J'; pkt[1] = 'A'; pkt[2] = 'W'; pkt[3] = 'Q';
    pkt[4] = left_pinch ? 1u : 0u;
    pkt[5] = right_pinch ? 1u : 0u;
    const uint16_t sq = static_cast<uint16_t>(std::clamp(strength, 0.0f, 1.0f) * 1000.0f);
    const int16_t dcm = static_cast<int16_t>(std::clamp(depth_m * 100.0f, -500.0f, 500.0f));
    const int16_t ydeg = static_cast<int16_t>(std::clamp(yaw_deg, -180.0f, 180.0f));
    std::memcpy(pkt + 6, &sq, 2);
    std::memcpy(pkt + 8, &dcm, 2);
    std::memcpy(pkt + 10, &ydeg, 2);
    pkt[12] = static_cast<uint8_t>((l_valid ? 1u : 0u) | (r_valid ? 2u : 0u));
    pkt[13] = q255(l_idx_x);
    pkt[14] = q255(l_idx_y);
    pkt[15] = q255(l_thm_x);
    pkt[16] = q255(l_thm_y);
    pkt[17] = q255(r_idx_x);
    pkt[18] = q255(r_idx_y);
    pkt[19] = q255(r_thm_x);
    pkt[20] = q255(r_thm_y);
    pkt[21] = 0u; pkt[22] = 0u; pkt[23] = 0u;
    std::lock_guard<std::mutex> lock(fb_mutex_);
    std::memcpy(fb_pkt_, pkt, sizeof(pkt));
    fb_dirty_ = true;
}

void PhoneCamRx::server_loop(uint16_t port) {
    const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool com_ok = SUCCEEDED(hr_com);

    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        Logger::instance().error("PHONE", "WSAStartup failed");
        running_.store(false);
        if (com_ok) CoUninitialize();
        return;
    }

    SOCKET listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == INVALID_SOCKET) {
        WSACleanup();
        running_.store(false);
        if (com_ok) CoUninitialize();
        return;
    }

    int reuse = 1;
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR ||
        listen(listen_sock, 1) == SOCKET_ERROR) {
        Logger::instance().error("PHONE", "Failed to listen on TCP port " + std::to_string(port));
        closesocket(listen_sock);
        WSACleanup();
        running_.store(false);
        if (com_ok) CoUninitialize();
        return;
    }

    u_long nonblock = 1;
    ioctlsocket(listen_sock, FIONBIO, &nonblock);
    Logger::instance().info("PHONE", "Thin-client phone camera receiver listening on TCP :" + std::to_string(port));

    std::vector<uint8_t> jpeg_buf;
    while (running_.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_sock, &rfds);
        timeval tv{0, 200000};
        if (select(0, &rfds, nullptr, nullptr, &tv) <= 0) {
            continue;
        }

        sockaddr_in cli{};
        int cli_len = sizeof(cli);
        SOCKET client = accept(listen_sock, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (client == INVALID_SOCKET) {
            continue;
        }
        ioctlsocket(client, FIONBIO, &nonblock);
        connected_.store(true);
        Logger::instance().info("PHONE", "Phone camera client connected");

        uint8_t hdr[8]{};
        while (running_.load()) {
            if (!recv_all(client, hdr, sizeof(hdr), running_)) {
                break;
            }
            uint32_t len = 0;
            std::memcpy(&len, hdr + 4, 4);
            const bool magic_ok = (hdr[0] == 'J' && hdr[1] == 'C' && hdr[2] == 'M' && hdr[3] == 'P');
            if (!magic_ok || len == 0 || len > kMaxJpegBytes) {
                Logger::instance().warn("PHONE", "Invalid JCMP frame header; disconnecting client");
                break;
            }
            jpeg_buf.resize(len);
            if (!recv_all(client, jpeg_buf.data(), len, running_)) {
                break;
            }
            CameraFrame decoded;
            if (decode_jpeg_wic_rgb24(jpeg_buf.data(), jpeg_buf.size(), decoded)) {
                {
                    std::lock_guard<std::mutex> lock(frame_mutex_);
                    latest_ = std::move(decoded);
                    ++frame_id_;
                }
                frames_rx_.fetch_add(1);
            }
            // Send latest 24-byte JAWQ pinch + 2-dot coordinates back over the same TCP socket
            uint8_t out_fb[24]{};
            bool has_fb = false;
            {
                std::lock_guard<std::mutex> lock(fb_mutex_);
                if (fb_dirty_) {
                    std::memcpy(out_fb, fb_pkt_, sizeof(out_fb));
                    fb_dirty_ = false;
                    has_fb = true;
                }
            }
            if (has_fb) {
                (void)send(client, reinterpret_cast<const char*>(out_fb), sizeof(out_fb), 0);
            }
        }

        connected_.store(false);
        closesocket(client);
        Logger::instance().info("PHONE", "Phone camera client disconnected");
    }

    closesocket(listen_sock);
    WSACleanup();
    if (com_ok) CoUninitialize();
}

} // namespace jaw
