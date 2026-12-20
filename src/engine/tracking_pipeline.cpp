#include "engine/tracking_pipeline.hpp"

#include "core/logger.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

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
    snap_.status_text = "Stopped";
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

    auto fail_exit = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.status_text = msg;
        snap_.running = false;
        running_.store(false);
    };

    OnnxPoseEngine engine;
    if (!engine.initialize(cfg.person_model_path, cfg.pose_model_path, cfg.prefer_gpu_directml)) {
        Logger::instance().error("ENGINE", engine.last_error());
        fail_exit(engine.last_error());
        return;
    }
    Logger::instance().info("ENGINE", "Initialized: " + engine.execution_provider());

    {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.ep_name = engine.execution_provider();
        snap_.status_text = "Opening camera...";
    }

    CameraMF camera;
    if (!camera.open(cfg.camera_index, 640, 480)) {
        Logger::instance().error("CAMERA", camera.last_error());
        fail_exit("Camera error: " + camera.last_error());
        return;
    }
    Logger::instance().info("CAMERA", "Opened [" + std::to_string(cfg.camera_index) + "] " +
                                          camera.device_name() + " " + std::to_string(camera.width()) +
                                          "x" + std::to_string(camera.height()));

    UdpSender sender;
    if (!sender.configure(cfg.udp_host, cfg.udp_port)) {
        Logger::instance().error("UDP", "Invalid target " + cfg.udp_host + ":" + std::to_string(cfg.udp_port));
        fail_exit("Invalid UDP target: " + cfg.udp_host + ":" + std::to_string(cfg.udp_port));
        return;
    }
    Logger::instance().info("UDP", "Streaming JAW1 v1 to " + cfg.udp_host + ":" + std::to_string(cfg.udp_port));

    BoneSolver bone_solver;
    GaitDetector gait_detector;
    CameraFrame frame;
    std::string udp_error_banner;
    bool calib_pending = false;
    int calib_frames = 0;
    std::array<Vec3, kNumPoseLandmarks> calib_sum{};
    int calib_wait_frames = 0;

    const auto start_tp = std::chrono::steady_clock::now();
    auto last_tp = start_tp;
    auto last_log_tp = start_tp;
    uint32_t seq = 0;
    uint64_t frame_id = 0;
    float fps_ema = 0.0f;
    TrackStatus prev_track_status = TrackStatus::Searching;
    ActionState prev_action = ActionState::Idle;

    auto track_status_name = [](TrackStatus s) -> const char* {
        switch (s) {
            case TrackStatus::Searching: return "SEARCHING";
            case TrackStatus::Acquired: return "ACQUIRED";
            case TrackStatus::Tracking: return "TRACKING";
            case TrackStatus::GraceHold: return "GRACE_HOLD";
            case TrackStatus::Lost: return "LOST";
        }
        return "UNKNOWN";
    };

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
            if (sender.configure(h, p)) {
                udp_error_banner.clear();
                Logger::instance().info("UDP", "Target updated to " + h + ":" + std::to_string(p));
            } else {
                udp_error_banner = "Invalid UDP target: " + h + ":" + std::to_string(p);
                Logger::instance().warn("UDP", udp_error_banner);
            }
        }

        if (!camera.read_frame(frame, mirror_.load())) {
            if (!camera.last_error().empty()) {
                Logger::instance().error("CAMERA", camera.last_error());
                fail_exit("Camera error: " + camera.last_error());
                break;
            }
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

        if (stats.track_status != prev_track_status) {
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "%s -> %s (raw_conf=%.2f det=%.2f roi=%.0fx%.0f size=%.0f fallback=%d)",
                          track_status_name(prev_track_status),
                          track_status_name(stats.track_status),
                          stats.raw_pose_conf,
                          stats.det_score,
                          stats.roi.cx,
                          stats.roi.cy,
                          stats.roi.size_px,
                          stats.used_center_fallback ? 1 : 0);
            if (stats.track_status == TrackStatus::Lost || stats.track_status == TrackStatus::GraceHold) {
                Logger::instance().warn("TRACK", msg);
            } else {
                Logger::instance().info("TRACK", msg);
            }
            prev_track_status = stats.track_status;
        }
        (void)set_status;

        if (calibrate_requested_.exchange(false)) {
            calib_pending = true;
            calib_frames = 0;
            calib_wait_frames = 0;
            calib_sum.fill(Vec3{});
            Logger::instance().info("CALIB", "Hold neutral standing pose (averaging 15 frames)...");
        }
        if (calib_pending) {
            if (pose.valid && pose.confidence >= 0.50f) {
                for (int i = 0; i < kNumPoseLandmarks; ++i) {
                    const size_t idx = static_cast<size_t>(i);
                    calib_sum[idx] = calib_sum[idx] + pose.world[idx];
                }
                ++calib_frames;
                if (calib_frames >= 15) {
                    PoseEstimate avg = pose;
                    const float inv = 1.0f / static_cast<float>(calib_frames);
                    for (int i = 0; i < kNumPoseLandmarks; ++i) {
                        const size_t idx = static_cast<size_t>(i);
                        avg.world[idx] = calib_sum[idx] * inv;
                    }
                    bone_solver.calibrate_neutral(avg);
                    const float l_span = avg.world[LM_LEFT_ANKLE].y - avg.world[LM_LEFT_HIP].y;
                    const float r_span = avg.world[LM_RIGHT_ANKLE].y - avg.world[LM_RIGHT_HIP].y;
                    gait_detector.set_baseline_leg_span(0.5f * (l_span + r_span));
                    Logger::instance().info("CALIB", "Calibrated from 15 frames (leg_span=" +
                                                         std::to_string(0.5f * (l_span + r_span)) + "m)");
                    calib_pending = false;
                }
            } else if (++calib_wait_frames > 90) {
                Logger::instance().warn("CALIB", "Calibration timed out: no steady pose found");
                calib_pending = false;
            }
        }

        SolvedPose solved = bone_solver.solve(pose, dt);
        if (pose.valid) {
            solved.gait = gait_detector.update(pose, elapsed, dt);
            if (solved.gait.action != prev_action) {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "%s -> %s (speed=%.2f cadence=%.1fHz)",
                              action_name(prev_action), action_name(solved.gait.action),
                              solved.gait.speed, solved.gait.cadence_hz);
                Logger::instance().info("GAIT", msg);
                prev_action = solved.gait.action;
            }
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

        if (std::chrono::duration<float>(now - last_log_tp).count() >= 2.0f) {
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "fps=%.1f infer=%.1fms state=%s conf=%.2f action=%s spd=%.2f udp=%llu err=%llu",
                          fps_ema, stats.detect_ms + stats.pose_ms,
                          track_status_name(stats.track_status),
                          stats.raw_pose_conf,
                          action_name(solved.gait.action),
                          solved.gait.speed,
                          static_cast<unsigned long long>(sender.packets_sent()),
                          static_cast<unsigned long long>(sender.send_errors()));
            Logger::instance().info("STATS", msg);
            last_log_tp = now;
        }

        std::string ui_status = "Searching for person...";
        if (!udp_error_banner.empty()) {
            ui_status = udp_error_banner;
        } else if (calib_pending) {
            ui_status = "Calibrating (" + std::to_string(calib_frames) + "/15)...";
        } else if (stats.track_status == TrackStatus::GraceHold) {
            ui_status = "Holding track (blur/dip)...";
        } else if (pose.valid) {
            ui_status = "Tracking";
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
            snap_.track_status = stats.track_status;
            snap_.raw_pose_conf = stats.raw_pose_conf;
            snap_.used_detector = stats.used_detector;
            snap_.fps = fps_ema;
            snap_.infer_ms = stats.detect_ms + stats.pose_ms;
            snap_.packets_sent = sender.packets_sent();
            snap_.send_errors = sender.send_errors();
            snap_.calibrated = bone_solver.is_calibrated();
            snap_.ep_name = engine.execution_provider();
            snap_.status_text = ui_status;
            if (debug_json_.load()) {
                snap_.last_json = std::move(json_line);
            } else {
                snap_.last_json.clear();
            }
        }
    }

    camera.close();
    Logger::instance().info("PIPELINE", "Stopped tracking cleanly");
    running_.store(false);
}

} // namespace jaw
