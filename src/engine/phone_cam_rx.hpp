#pragma once

#include "engine/camera_mf.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace jaw {

// Thin-client phone camera receiver over TCP (default port 11237, LAN or USB adb forward).
// Wire frame format (little-endian):
//   uint8_t  magic[4] = {'J', 'C', 'M', 'P'} (0x504D434Au little-endian)
//   uint32_t jpeg_size (1 .. 4*1024*1024 bytes)
//   uint8_t  jpeg_bytes[jpeg_size]
// Decoded natively via Windows Imaging Component (WIC) into RGB24. Zero ML runs on the phone.
class PhoneCamRx {
public:
    static constexpr uint32_t kFrameMagic = 0x504D434Au; // 'J','C','M','P' bytes on LE host
    static constexpr uint16_t kDefaultPort = 11237u;

    PhoneCamRx();
    ~PhoneCamRx();
    PhoneCamRx(const PhoneCamRx&) = delete;
    PhoneCamRx& operator=(const PhoneCamRx&) = delete;

    bool start(uint16_t port = kDefaultPort);
    void stop();
    bool is_running() const { return running_.load(); }
    bool is_connected() const { return connected_.load(); }
    uint64_t frames_received() const { return frames_rx_.load(); }

    bool get_latest_frame(CameraFrame& out_frame, uint64_t& last_seen_id);
    // Queue lightweight 24-byte JAWQ feedback packet (pinch + 2-dot pointer/pinch coords per hand).
    void send_feedback(bool left_pinch, bool right_pinch, float strength, float depth_m, float yaw_deg,
                       bool l_valid = false, bool r_valid = false,
                       float l_idx_x = 0.5f, float l_idx_y = 0.5f,
                       float l_thm_x = 0.5f, float l_thm_y = 0.5f,
                       float r_idx_x = 0.5f, float r_idx_y = 0.5f,
                       float r_thm_x = 0.5f, float r_thm_y = 0.5f);

private:
    void server_loop(uint16_t port);

    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{false};
    std::atomic<uint64_t> frames_rx_{0};
    std::thread thread_;

    std::mutex fb_mutex_;
    uint8_t fb_pkt_[24]{};
    bool fb_dirty_ = false;

    std::mutex frame_mutex_;
    CameraFrame latest_;
    uint64_t frame_id_ = 0;
};

} // namespace jaw
