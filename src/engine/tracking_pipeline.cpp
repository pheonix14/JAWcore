#include "engine/tracking_pipeline.hpp"

#include <algorithm>
#include <chrono>

namespace jaw {

TrackingPipeline::TrackingPipeline() = default;

TrackingPipeline::~TrackingPipeline() { stop(); }

bool TrackingPipeline::start(const PipelineConfig& cfg) {
    stop();
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        pending_host_ = cfg.udp_host;
        pending_port_ = cfg.udp_port;
        udp_dirty_.store(false);
    }
    {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.status_text = "Starting engine...";
        snap_.running = true;
    }
    running_.store(true);
    worker_ = std::thread(&TrackingPipeline::worker_loop, this, cfg);
    return true;
}

void TrackingPipeline::stop() {
    running_.store(false);
    if (worker_.joinable()) {
        worker_.join();
    }
    std::lock_guard<std::mutex> lock(snap_mutex_);
    snap_.running = false;
    if (snap_.status_text == "Tracking" || snap_.status_text == "Starting engine...") {
        snap_.status_text = "Stopped";
    }
}

void TrackingPipeline::request_calibrate() {
    calibrate_requested_.store(true);
}

void TrackingPipeline::update_udp_target(const std::string& host, uint16_t port) {
    std::lock_guard<std::mutex> lock(cfg_mutex_);
    pending_host_ = host;
    pending_port_ = port;
    udp_dirty_.store(true);
}

UiSnapshot TrackingPipeline::snapshot() const {
    std::lock_guard<std::mutex> lock(snap_mutex_);
    return snap_;
}

void TrackingPipeline::worker_loop(PipelineConfig cfg) {
    auto set_status = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.status_text = msg;
    };

    OnnxPoseEngine engine;
    if (!engine.initialize(cfg.person_model_path, cfg.pose_model_path, cfg.prefer_gpu_directml)) {
        set_status(engine.last_error());
        running_.store(false);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.ep_name = engine.execution_provider();
        snap_.status_text = "Opening camera...";
    }

    CameraMF camera;
    if (!camera.open(cfg.camera_index, 640, 480)) {
        set_status("Camera error: " + camera.last_error());
        running_.store(false);
        return;
    }

    UdpSender sender;
    if (!sender.configure(cfg.udp_host, cfg.udp_port)) {
        set_status("Invalid UDP target: " + cfg.udp_host + ":" + std::to_string(cfg.udp_port));
        running_.store(false);
        return;
    }

    BoneSolver bone_solver;
    GaitDetector gait_detector;
    CameraFrame frame;

    const auto start_tp = std::chrono::steady_clock::now();
    auto last_tp = start_tp;
    uint32_t seq = 0;
    uint64_t frame_id = 0;
    float fps_ema = 0.0f;

    set_status("Tracking");

    while (running_.load()) {
        if (udp_dirty_.exchange(false)) {
            std::string h;
            uint16_t p = kDefaultUdpPort;
            {
                std::lock_guard<std::mutex> lock(cfg_mutex_);
                h = pending_host_;
                p = pending_port_;
            }
            sender.configure(h, p);
        }

        if (!camera.read_frame(frame, mirror_.load())) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        const auto now = std::chrono::steady_clock::now();
        const float dt = std::clamp(std::chrono::duration<float>(now - last_tp).count(), 0.001f, 0.25f);
        const float elapsed = std::chrono::duration<float>(now - start_tp).count();
        last_tp = now;

        const float inst_fps = 1.0f / dt;
        fps_ema = (fps_ema <= 0.1f) ? inst_fps : (fps_ema * 0.85f + inst_fps * 0.15f);

        InferenceStats stats{};
        PoseEstimate pose = engine.infer(frame.rgb24.data(), frame.width, frame.height, &stats);

        if (calibrate_requested_.exchange(false) && pose.valid) {
            bone_solver.calibrate_neutral(pose);
            const float l_span = pose.world[LM_LEFT_ANKLE].y - pose.world[LM_LEFT_HIP].y;
            const float r_span = pose.world[LM_RIGHT_ANKLE].y - pose.world[LM_RIGHT_HIP].y;
            gait_detector.set_baseline_leg_span(0.5f * (l_span + r_span));
        }

        SolvedPose solved = bone_solver.solve(pose, dt);
        if (pose.valid) {
            solved.gait = gait_detector.update(pose, elapsed, dt);
        }

        const uint64_t ts_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count());
        const JawPosePacketV1 pkt = build_packet(solved, ++seq, ts_us);
        const std::vector<uint8_t> bytes = encode_packet(pkt);
        sender.send(bytes.data(), bytes.size());

        std::string json_line;
        if (debug_json_.load()) {
            json_line = format_packet_json(pkt);
        }

        {
            std::lock_guard<std::mutex> lock(snap_mutex_);
            snap_.frame_id = ++frame_id;
            snap_.width = frame.width;
            snap_.height = frame.height;
            snap_.rgb24 = frame.rgb24;
            snap_.raw_pose = pose;
            snap_.solved = solved;
            snap_.roi = stats.roi;
            snap_.used_detector = stats.used_detector;
            snap_.fps = fps_ema;
            snap_.infer_ms = stats.detect_ms + stats.pose_ms;
            snap_.packets_sent = sender.packets_sent();
            snap_.send_errors = sender.send_errors();
            snap_.calibrated = bone_solver.is_calibrated();
            snap_.ep_name = engine.execution_provider();
            snap_.status_text = pose.valid ? "Tracking" : "Searching for person...";
            if (!json_line.empty()) {
                snap_.last_json = std::move(json_line);
            }
        }
    }

    camera.close();
    running_.store(false);
}

} // namespace jaw
