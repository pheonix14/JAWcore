#pragma once

#include "core/bone_solver.hpp"
#include "core/gait_detector.hpp"
#include "core/hand_decode.hpp"
#include "core/pose_types.hpp"
#include "core/signal_sender.hpp"
#include "core/tracking_stabilizer.hpp"
#include "core/udp_protocol.hpp"
#include "engine/camera_mf.hpp"
#include "engine/onnx_pose_engine.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace jaw {

enum class HandInputMode : uint8_t {
    Off = 0,
    PhoneCam = 1,
    LaptopWebcam = 2
};

struct PipelineConfig {
    int camera_index = 0;
    std::string rtmo_model_path;
    std::string person_model_path;
    std::string pose_model_path;
    std::string palm_model_path;
    std::string hand_model_path;
    std::string udp_host = "127.0.0.1";
    uint16_t udp_port = kDefaultUdpPort;
    uint16_t phone_port = 11237u;
    bool prefer_gpu_directml = true;
    bool enable_mic = true;
    bool enable_depth_fb = true;
    HandInputMode hand_mode = HandInputMode::PhoneCam;
};

struct UiSnapshot {
    uint64_t frame_id = 0;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb24;
    PoseEstimate raw_pose{};
    SolvedPose solved{};
    std::array<HandPoseEstimate, 2> hands{};
    bool hands_from_webcam = false;
    PoseRoi roi{};
    TrackStatus track_status = TrackStatus::Searching;
    float raw_pose_conf = 0.0f;
    float speaking_level = 0.0f;
    bool mic_active = false;
    bool phone_connected = false;
    uint64_t phone_frames_rx = 0;
    float room_lat_m = 0.0f;
    float room_depth_m = 0.0f;
    uint8_t room_zone = 0; // 0=IDLE, 1=WALK, 2=RUN, 3=EDGE
    float ring_scale = 1.0f;
    uint8_t room_scan_pct = 0;
    bool room_scanned = false;
    bool used_detector = false;
    float fps = 0.0f;
    float infer_ms = 0.0f;
    uint64_t packets_sent = 0;
    uint64_t send_errors = 0;
    bool running = false;
    bool calibrated = false;
    std::string ep_name;
    std::string status_text = "Idle";
    std::string last_json;
};

class TrackingPipeline {
public:
    TrackingPipeline();
    ~TrackingPipeline();
    TrackingPipeline(const TrackingPipeline&) = delete;
    TrackingPipeline& operator=(const TrackingPipeline&) = delete;

    bool start(const PipelineConfig& cfg);
    void stop();
    bool is_running() const { return running_.load(); }

    void request_calibrate();
    void request_room_scan();
    void set_ring_scale(float scale) { ring_scale_.store(scale < 0.40f ? 0.40f : (scale > 2.50f ? 2.50f : scale)); }
    float get_ring_scale() const { return ring_scale_.load(); }
    void set_mirror(bool enabled) { mirror_.store(enabled); }
    void set_debug_json(bool enabled) { debug_json_.store(enabled); }
    void set_hand_mode(HandInputMode mode) { hand_mode_.store(static_cast<int>(mode)); }
    void set_mic_enabled(bool enabled) { mic_enabled_.store(enabled); }
    void set_depth_fb_enabled(bool enabled) { depth_fb_enabled_.store(enabled); }
    void set_run_enter_enabled(bool enabled) { run_enter_enabled_.store(enabled); }
    void update_udp_target(const std::string& host, uint16_t port);

    UiSnapshot snapshot() const;

private:
    void worker_loop(PipelineConfig cfg);

    std::atomic<bool> running_{false};
    std::atomic<bool> calibrate_requested_{false};
    std::atomic<bool> room_scan_requested_{false};
    std::atomic<float> ring_scale_{1.0f};
    std::atomic<bool> mirror_{true};
    std::atomic<bool> debug_json_{false};
    std::atomic<int> hand_mode_{static_cast<int>(HandInputMode::PhoneCam)};
    std::atomic<bool> mic_enabled_{true};
    std::atomic<bool> depth_fb_enabled_{true};
    std::atomic<bool> run_enter_enabled_{true};

    mutable std::mutex cfg_mutex_;
    std::string pending_host_ = "127.0.0.1";
    uint16_t pending_port_ = kDefaultUdpPort;
    std::atomic<bool> udp_dirty_{false};

    mutable std::mutex snap_mutex_;
    UiSnapshot snap_;

    std::thread worker_;
};

} // namespace jaw
