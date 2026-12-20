#pragma once

#include "core/bone_solver.hpp"
#include "core/gait_detector.hpp"
#include "core/pose_types.hpp"
#include "core/signal_sender.hpp"
#include "core/tracking_stabilizer.hpp"
#include "core/udp_protocol.hpp"
#include "engine/camera_mf.hpp"
#include "engine/onnx_pose_engine.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace jaw {

struct PipelineConfig {
    int camera_index = 0;
    std::string person_model_path;
    std::string pose_model_path;
    std::string udp_host = "127.0.0.1";
    uint16_t udp_port = kDefaultUdpPort;
    bool prefer_gpu_directml = true;
};

struct UiSnapshot {
    uint64_t frame_id = 0;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb24;
    PoseEstimate raw_pose{};
    SolvedPose solved{};
    PoseRoi roi{};
    TrackStatus track_status = TrackStatus::Searching;
    float raw_pose_conf = 0.0f;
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
    void set_mirror(bool enabled) { mirror_.store(enabled); }
    void set_debug_json(bool enabled) { debug_json_.store(enabled); }
    void update_udp_target(const std::string& host, uint16_t port);

    UiSnapshot snapshot() const;

private:
    void worker_loop(PipelineConfig cfg);

    std::atomic<bool> running_{false};
    std::atomic<bool> calibrate_requested_{false};
    std::atomic<bool> mirror_{true};
    std::atomic<bool> debug_json_{false};

    mutable std::mutex cfg_mutex_;
    std::string pending_host_ = "127.0.0.1";
    uint16_t pending_port_ = kDefaultUdpPort;
    std::atomic<bool> udp_dirty_{false};

    mutable std::mutex snap_mutex_;
    UiSnapshot snap_;

    std::thread worker_;
};

} // namespace jaw
