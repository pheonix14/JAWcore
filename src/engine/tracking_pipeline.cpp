#include "engine/tracking_pipeline.hpp"

#include "core/logger.hpp"
#include "engine/mic_winmm.hpp"
#include "engine/onnx_hand_engine.hpp"
#include "engine/onnx_rtmo_engine.hpp"
#include "engine/phone_cam_rx.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace jaw {

TrackingPipeline::TrackingPipeline() = default;

TrackingPipeline::~TrackingPipeline() { stop(); }

bool TrackingPipeline::start(const PipelineConfig& cfg) {
    stop();
    hand_mode_.store(static_cast<int>(cfg.hand_mode));
    mic_enabled_.store(cfg.enable_mic);
    depth_fb_enabled_.store(cfg.enable_depth_fb);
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
    auto fail_exit = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.status_text = msg;
        snap_.running = false;
        running_.store(false);
    };

    OnnxRtmoEngine rtmo_engine;
    OnnxPoseEngine engine;
    bool use_rtmo = false;
    if (!cfg.rtmo_model_path.empty() && rtmo_engine.initialize(cfg.rtmo_model_path, cfg.prefer_gpu_directml)) {
        use_rtmo = true;
        Logger::instance().info("ENGINE", "RTMO-s single-stage body tracker ready: " + rtmo_engine.execution_provider());
    } else if (engine.initialize(cfg.person_model_path, cfg.pose_model_path, cfg.prefer_gpu_directml)) {
        Logger::instance().info("ENGINE", "BlazePose fallback ready: " + engine.execution_provider());
    } else {
        const std::string err = use_rtmo ? rtmo_engine.last_error() : (rtmo_engine.last_error() + " | " + engine.last_error());
        Logger::instance().error("ENGINE", err);
        fail_exit(err);
        return;
    }
    const std::string ep_label = use_rtmo ? rtmo_engine.execution_provider() : engine.execution_provider();

    OnnxHandEngine hand_engine;
    const bool hand_ready = !cfg.palm_model_path.empty() && !cfg.hand_model_path.empty() &&
                            hand_engine.initialize(cfg.palm_model_path, cfg.hand_model_path, cfg.prefer_gpu_directml);
    if (hand_ready) {
        Logger::instance().info("HAND", "Hand/grab engine ready: " + hand_engine.execution_provider());
    } else {
        Logger::instance().warn("HAND", "Hand models unavailable: " + hand_engine.last_error());
    }

    PhoneCamRx phone_rx;
    if (hand_ready) {
        phone_rx.start(cfg.phone_port);
    }

    MicWinMM mic;
    if (cfg.enable_mic) {
        if (mic.start()) {
            Logger::instance().info("MIC", "Microphone speaking envelope active");
        } else {
            Logger::instance().warn("MIC", "Microphone unavailable; speaking_level stays 0.0");
        }
    }

    {
        std::lock_guard<std::mutex> lock(snap_mutex_);
        snap_.ep_name = ep_label;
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
    Logger::instance().info("UDP", "Streaming JAW2 + JAWH to " + cfg.udp_host + ":" + std::to_string(cfg.udp_port));

    BoneSolver bone_solver;
    CameraFrame frame;
    CameraFrame phone_frame;
    uint64_t last_phone_frame_id = 0;
    std::string udp_error_banner;
    bool calib_pending = false;
    int calib_frames = 0;
    int calib_wait_frames = 0;
    std::array<Vec3, kNumPoseLandmarks> calib_sum{};

    const auto start_tp = std::chrono::steady_clock::now();
    auto last_tp = start_tp;
    auto last_log_tp = start_tp;
    uint32_t seq = 0;
    uint64_t frame_id = 0;
    float fps_ema = 0.0f;
    TrackStatus prev_track_status = TrackStatus::Searching;
    bool prev_grab[2]{false, false};
    std::array<HandPoseEstimate, 2> active_hands{};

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

        const bool want_mic = mic_enabled_.load();
        if (want_mic && !mic.is_active()) {
            (void)mic.start();
        } else if (!want_mic && mic.is_active()) {
            mic.stop();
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
        last_tp = now;

        const float inst_fps = 1.0f / dt;
        fps_ema = (fps_ema <= 0.1f) ? inst_fps : (fps_ema * 0.85f + inst_fps * 0.15f);

        InferenceStats stats{};
        PoseEstimate pose{};
        if (use_rtmo) {
            rtmo_engine.set_depth_tracking_enabled(depth_fb_enabled_.load());
            RtmoStats rstats{};
            pose = rtmo_engine.infer(frame.rgb24.data(), frame.width, frame.height, dt, &rstats);
            stats.pose_ms = rstats.infer_ms;
            stats.det_score = rstats.det_score;
            stats.raw_pose_conf = pose.confidence;
            stats.track_status = rstats.track_status;
            stats.roi = {};
        } else {
            pose = engine.infer(frame.rgb24.data(), frame.width, frame.height, &stats);
        }

        // Hand & grab tracking (runs on laptop GPU using phone camera stream or laptop webcam)
        HandInferStats hstats{};
        const HandInputMode hmode = static_cast<HandInputMode>(hand_mode_.load());
        bool hands_on_webcam = false;
        if (hand_ready && hmode == HandInputMode::PhoneCam) {
            if (phone_rx.get_latest_frame(phone_frame, last_phone_frame_id)) {
                active_hands = hand_engine.infer(phone_frame.rgb24.data(), phone_frame.width, phone_frame.height, &hstats);
            } else if (!phone_rx.is_connected()) {
                active_hands = {};
            }
        } else if (hand_ready && hmode == HandInputMode::LaptopWebcam) {
            active_hands = hand_engine.infer(frame.rgb24.data(), frame.width, frame.height, &hstats);
            hands_on_webcam = true;
        } else {
            active_hands = {};
        }

        for (size_t hi = 0; hi < 2; ++hi) {
            const bool gnow = active_hands[hi].valid && active_hands[hi].is_grabbing;
            if (gnow != prev_grab[hi]) {
                prev_grab[hi] = gnow;
                Logger::instance().info("GRAB", std::string(hi == 0 ? "LEFT" : "RIGHT") +
                                                    (gnow ? " -> GRAB" : " -> OPEN"));
            }
        }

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
                    if (use_rtmo) {
                        rtmo_engine.recalibrate_baseline();
                    }
                    Logger::instance().info("CALIB", "Calibrated neutral pose + depth baseline from 15 frames");
                    calib_pending = false;
                }
            } else if (++calib_wait_frames > 90) {
                Logger::instance().warn("CALIB", "Calibration timed out: no steady pose found");
                calib_pending = false;
            }
        }

        SolvedPose solved = bone_solver.solve(pose, dt);
        // Gait/action classifier disabled for pure skeleton/bone + hand/grab tracking.
        solved.gait = {};
        solved.gait.facing_yaw_deg = pose.body_yaw_deg;

        // Run -> Enter assist: when Run->Enter is checked and Enter is pressed/armed, keep pressing Enter
        // while vertical shoulder/wrist running bounce motion is active (releases immediately on stop).
        static bool s_enter_armed = false;
        static bool s_prev_enter_key = false;
        static bool s_has_prev_y = false;
        static float s_prev_sh_y = 0.0f;
        static float s_prev_lw_y = 0.0f;
        static float s_prev_rw_y = 0.0f;
        static float s_run_energy = 0.0f;
        static bool s_synthesized = false;
        static auto s_last_tap = now;

        const bool run_opt = run_enter_enabled_.load();
        if (run_opt) {
            const bool enter_down = !s_synthesized && ((GetAsyncKeyState(VK_RETURN) & 0x8000) != 0);
            if (enter_down && !s_prev_enter_key) {
                s_enter_armed = !s_enter_armed;
                Logger::instance().info("RUN", s_enter_armed ? "Enter-hold ARMED (run to press Enter)" : "Enter-hold DISARMED");
            }
            s_prev_enter_key = enter_down;

            if (pose.valid && pose.screen[LM_LEFT_SHOULDER].visibility > 0.45f &&
                pose.screen[LM_RIGHT_SHOULDER].visibility > 0.45f) {
                const float sh_y = 0.5f * (pose.screen[LM_LEFT_SHOULDER].y + pose.screen[LM_RIGHT_SHOULDER].y);
                const float lw_y = pose.screen[LM_LEFT_WRIST].y;
                const float rw_y = pose.screen[LM_RIGHT_WRIST].y;
                if (s_has_prev_y) {
                    const float inv_h = 1.0f / static_cast<float>(std::max(1, frame.height));
                    const float d_sh = std::abs(sh_y - s_prev_sh_y) * inv_h / std::max(0.01f, dt);
                    const float d_wr = 0.5f * (std::abs(lw_y - s_prev_lw_y) + std::abs(rw_y - s_prev_rw_y)) * inv_h / std::max(0.01f, dt);
                    const float inst = d_sh * 1.4f + d_wr * 0.6f;
                    s_run_energy = s_run_energy * 0.78f + inst * 0.22f;
                }
                s_prev_sh_y = sh_y; s_prev_lw_y = lw_y; s_prev_rw_y = rw_y;
                s_has_prev_y = true;
            } else {
                s_run_energy *= 0.6f;
            }

            const bool is_running_motion = s_enter_armed && pose.valid && (s_run_energy > 0.28f);
            if (is_running_motion && std::chrono::duration<float>(now - s_last_tap).count() >= 0.095f) {
                INPUT in[2]{};
                in[0].type = INPUT_KEYBOARD; in[0].ki.wVk = VK_RETURN;
                in[1].type = INPUT_KEYBOARD; in[1].ki.wVk = VK_RETURN; in[1].ki.dwFlags = KEYEVENTF_KEYUP;
                s_synthesized = true;
                SendInput(2, in, sizeof(INPUT));
                s_synthesized = false;
                s_last_tap = now;
            }
        } else {
            s_enter_armed = false;
            s_has_prev_y = false;
            s_run_energy = 0.0f;
        }

        if (hand_ready && phone_rx.is_connected()) {
            const bool lv = active_hands[0].valid;
            const bool rv = active_hands[1].valid;
            const bool lp = lv && active_hands[0].is_grabbing;
            const bool rp = rv && active_hands[1].is_grabbing;
            const float str = std::max(lv ? active_hands[0].grab_strength : 0.0f,
                                       rv ? active_hands[1].grab_strength : 0.0f);
            const float ph_w = static_cast<float>(std::max(1, phone_frame.width));
            const float ph_h = static_cast<float>(std::max(1, phone_frame.height));
            const float l_ix = lv ? (active_hands[0].screen[HLM_INDEX_TIP].x / ph_w) : 0.5f;
            const float l_iy = lv ? (active_hands[0].screen[HLM_INDEX_TIP].y / ph_h) : 0.5f;
            const float l_tx = lv ? (active_hands[0].screen[HLM_THUMB_TIP].x / ph_w) : 0.5f;
            const float l_ty = lv ? (active_hands[0].screen[HLM_THUMB_TIP].y / ph_h) : 0.5f;
            const float r_ix = rv ? (active_hands[1].screen[HLM_INDEX_TIP].x / ph_w) : 0.5f;
            const float r_iy = rv ? (active_hands[1].screen[HLM_INDEX_TIP].y / ph_h) : 0.5f;
            const float r_tx = rv ? (active_hands[1].screen[HLM_THUMB_TIP].x / ph_w) : 0.5f;
            const float r_ty = rv ? (active_hands[1].screen[HLM_THUMB_TIP].y / ph_h) : 0.5f;
            phone_rx.send_feedback(lp, rp, str, solved.depth_offset_m, solved.body_yaw_deg,
                                   lv, rv, l_ix, l_iy, l_tx, l_ty, r_ix, r_iy, r_tx, r_ty);
        }

        const float speak = want_mic ? mic.speaking_level() : 0.0f;
        const uint64_t ts_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count());
        const uint32_t cur_seq = ++seq;

        const JawPosePacketV2 pkt_v2 = build_packet_v2(solved, active_hands, speak, cur_seq, ts_us);
        const std::vector<uint8_t> bytes_v2 = encode_packet_v2(pkt_v2);
        sender.send(bytes_v2.data(), bytes_v2.size());

        for (uint8_t hi = 0; hi < 2; ++hi) {
            if (active_hands[hi].valid) {
                const JawHandPacketV1 hp = build_hand_packet(active_hands[hi], hi, cur_seq, ts_us);
                const std::vector<uint8_t> hbytes = encode_hand_packet(hp);
                sender.send(hbytes.data(), hbytes.size());
            }
        }

        std::string json_line;
        if (debug_json_.load()) {
            json_line = format_packet_v2_json(pkt_v2);
        }

        const float total_infer_ms = stats.detect_ms + stats.pose_ms + hstats.detect_ms + hstats.hand_ms;
        if (std::chrono::duration<float>(now - last_log_tp).count() >= 2.0f) {
            char msg[220];
            std::snprintf(msg, sizeof(msg),
                          "fps=%.1f infer=%.1fms state=%s conf=%.2f speak=%.2f h=%d/%d udp=%llu",
                          fps_ema, total_infer_ms,
                          track_status_name(stats.track_status),
                          stats.raw_pose_conf,
                          speak,
                          active_hands[0].valid ? 1 : 0,
                          active_hands[1].valid ? 1 : 0,
                          static_cast<unsigned long long>(sender.packets_sent()));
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
            snap_.hands = active_hands;
            snap_.hands_from_webcam = hands_on_webcam;
            snap_.roi = stats.roi;
            snap_.track_status = stats.track_status;
            snap_.raw_pose_conf = stats.raw_pose_conf;
            snap_.speaking_level = speak;
            snap_.mic_active = mic.is_active();
            snap_.phone_connected = phone_rx.is_connected();
            snap_.phone_frames_rx = phone_rx.frames_received();
            snap_.used_detector = stats.used_detector;
            snap_.fps = fps_ema;
            snap_.infer_ms = total_infer_ms;
            snap_.packets_sent = sender.packets_sent();
            snap_.send_errors = sender.send_errors();
            snap_.calibrated = bone_solver.is_calibrated();
            snap_.ep_name = ep_label;
            snap_.status_text = ui_status;
            if (debug_json_.load()) {
                snap_.last_json = std::move(json_line);
            } else {
                snap_.last_json.clear();
            }
        }
    }

    mic.stop();
    phone_rx.stop();
    camera.close();
    Logger::instance().info("PIPELINE", "Stopped tracking cleanly");
    running_.store(false);
}

} // namespace jaw
