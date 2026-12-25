#include "engine/tracking_pipeline.hpp"

#include "core/logger.hpp"
#include "core/room_depth.hpp"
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
#include <fstream>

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

void TrackingPipeline::request_room_scan() {
    room_scan_requested_.store(true);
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

    UdpSender oregion_sender;
    const bool oregion_ok = oregion_sender.configure("127.0.0.1", 11243);
    if (oregion_ok) {
        Logger::instance().info("OREGION", "Streaming JBDY room-body fusion to JAWS OREGION 127.0.0.1:11243");
    }

    BoneSolver bone_solver;
    bool has_room_base = false;
    float room_lat_base = 0.5f;
    float room_hip_y_base = 0.55f;
    bool has_prev_step_y = false;
    float prev_hip_yn = 0.5f;
    float prev_knee_yn = 0.7f;
    float prev_sh_yn = 0.35f;
    float step_energy_ema = 0.0f;
    float room_lat_ema = 0.0f;
    float room_h_ema = 0.0f;
    uint8_t room_zone_state = 0; // 0=IDLE(green close/normal), 1=WALK, 2=RUN, 3=EDGE
    int body_hold_frames = 0;
    bool prev_body_gate = false;
    CameraFrame frame;
    CameraFrame phone_frame;
    uint64_t last_phone_frame_id = 0;
    std::string udp_error_banner;
    bool calib_pending = false;
    int calib_frames = 0;
    int calib_wait_frames = 0;
    std::array<Vec3, kNumPoseLandmarks> calib_sum{};

    // Real-time 36-frame median Room Scan state (scans your standing distance once properly!)
    bool scan_pending = false;
    int scan_wait_frames = 0;
    bool room_scanned = false;
    uint8_t room_scan_pct = 0;
    std::vector<float> scan_torso_px, scan_sh_comp, scan_hip_x, scan_hip_y;
    auto median_of = [](std::vector<float>& v) -> float {
        if (v.empty()) return 0.0f;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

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

        // Body-first gate: ONLY run hand detection when a human body is actually detected (with 6-frame hold)!
        if (pose.valid && pose.confidence >= 0.40f) {
            body_hold_frames = 6;
        } else if (body_hold_frames > 0) {
            --body_hold_frames;
        }
        const bool body_gate_ok = (body_hold_frames > 0);
        if (body_gate_ok != prev_body_gate) {
            prev_body_gate = body_gate_ok;
            Logger::instance().info("HAND", body_gate_ok
                ? "Body locked -> hand detection ENABLED"
                : "No body -> hand detection PAUSED (prevents background ghosts)");
        }

        // Smart real-time hand tracking:
        // - If PhoneCam mode is selected AND phone is streaming, use phone cam.
        // - If phone is disconnected, automatically fall back to laptop webcam so hands ALWAYS work!
        // - When no body is locked yet, still run webcam hand inference and accept confident close hands (>=0.70).
        HandInferStats hstats{};
        const HandInputMode hmode = static_cast<HandInputMode>(hand_mode_.load());
        bool hands_on_webcam = false;
        const bool try_phone = (hmode == HandInputMode::PhoneCam) && phone_rx.is_connected();
        if (hand_ready && try_phone) {
            if (body_gate_ok && phone_rx.get_latest_frame(phone_frame, last_phone_frame_id)) {
                active_hands = hand_engine.infer(phone_frame.rgb24.data(), phone_frame.width, phone_frame.height, &hstats);
            }
        } else if (hand_ready && (hmode == HandInputMode::LaptopWebcam || hmode == HandInputMode::PhoneCam)) {
            active_hands = hand_engine.infer(frame.rgb24.data(), frame.width, frame.height, &hstats);
            if (!body_gate_ok) {
                for (auto& hh : active_hands) {
                    if (hh.confidence < 0.70f) hh = {};
                }
            }
            hands_on_webcam = true;
        } else {
            active_hands = {};
        }

        // Export latest mirrored real-world camera frame (~10 fps atomic BMP) so UE 5.8 OREGION 2
        // renders live MR passthrough & analyzes room lighting with zero camera lock conflict!
        static uint64_t s_exp_cnt = 0;
        if ((++s_exp_cnt % 2) == 0 && frame.width > 0 && frame.height > 0 &&
            frame.rgb24.size() == static_cast<size_t>(frame.width * frame.height * 3)) {
            const char* tmp_bmp = "F:\\JAWP\\oregion2\\Saved\\live_cam.bmp.tmp";
            const char* dst_bmp = "F:\\JAWP\\oregion2\\Saved\\live_cam.bmp";
            CreateDirectoryA("F:\\JAWP\\oregion2\\Saved", nullptr);
            const int ew = frame.width;
            const int eh = frame.height;
            const int row_bytes = ((ew * 3 + 3) / 4) * 4;
            const uint32_t img_bytes = static_cast<uint32_t>(row_bytes * eh);
            const uint32_t file_bytes = 54u + img_bytes;
            std::ofstream ofs(tmp_bmp, std::ios::binary | std::ios::trunc);
            if (ofs) {
                uint8_t hdr[54]{};
                hdr[0] = 'B'; hdr[1] = 'M';
                std::memcpy(hdr + 2, &file_bytes, 4);
                uint32_t off = 54u; std::memcpy(hdr + 10, &off, 4);
                uint32_t ih = 40u; std::memcpy(hdr + 14, &ih, 4);
                std::memcpy(hdr + 18, &ew, 4);
                int32_t neg_h = -eh; std::memcpy(hdr + 22, &neg_h, 4); // top-down BGR
                uint16_t pl = 1u, bpp = 24u;
                std::memcpy(hdr + 26, &pl, 2);
                std::memcpy(hdr + 28, &bpp, 2);
                std::memcpy(hdr + 34, &img_bytes, 4);
                ofs.write(reinterpret_cast<const char*>(hdr), 54);
                std::vector<uint8_t> row(static_cast<size_t>(row_bytes), 0);
                for (int y = 0; y < eh; ++y) {
                    const uint8_t* src = frame.rgb24.data() + static_cast<size_t>(y * ew * 3);
                    for (int x = 0; x < ew; ++x) {
                        row[static_cast<size_t>(x) * 3 + 0] = src[x * 3 + 2];
                        row[static_cast<size_t>(x) * 3 + 1] = src[x * 3 + 1];
                        row[static_cast<size_t>(x) * 3 + 2] = src[x * 3 + 0];
                    }
                    ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
                }
                ofs.close();
                MoveFileExA(tmp_bmp, dst_bmp, MOVEFILE_REPLACE_EXISTING);
            }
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
                    has_room_base = false;
                    Logger::instance().info("CALIB", "Calibrated neutral pose + depth + JAWS OREGION room baseline from 15 frames");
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

        if (room_scan_requested_.exchange(false)) {
            scan_pending = true;
            scan_wait_frames = 0;
            room_scan_pct = 0;
            scan_torso_px.clear();
            scan_sh_comp.clear();
            scan_hip_x.clear();
            scan_hip_y.clear();
            Logger::instance().info("ROOM", "Room Scan started - stand naturally inside your SAFE spot (36 frames)...");
        }
        if (scan_pending) {
            const auto& slsh = pose.screen[LM_LEFT_SHOULDER];
            const auto& srsh = pose.screen[LM_RIGHT_SHOULDER];
            const auto& slhip = pose.screen[LM_LEFT_HIP];
            const auto& srhip = pose.screen[LM_RIGHT_HIP];
            const bool s_sh = pose.valid && slsh.visibility >= 0.45f && srsh.visibility >= 0.45f;
            const bool s_hip = pose.valid && slhip.visibility >= 0.45f && srhip.visibility >= 0.45f &&
                               slhip.y < static_cast<float>(frame.height) * 0.94f &&
                               srhip.y < static_cast<float>(frame.height) * 0.94f;
            if (s_sh) {
                const float fw_s = static_cast<float>(std::max(1, frame.width));
                const float fh_s = static_cast<float>(std::max(1, frame.height));
                const float sh_raw = std::hypot(slsh.x - srsh.x, slsh.y - srsh.y);
                float y_abs = std::fabs(pose.body_yaw_deg);
                if (y_abs > 90.0f) y_abs = 180.0f - y_abs;
                const float cos_y = std::max(0.55f, std::cos(y_abs * 0.0174532925f));
                scan_sh_comp.push_back(sh_raw / cos_y);
                if (s_hip) {
                    const float hx = 0.5f * (slhip.x + srhip.x);
                    const float hy = 0.5f * (slhip.y + srhip.y);
                    const float torso = std::hypot(0.5f * (slsh.x + srsh.x) - hx,
                                                   0.5f * (slsh.y + srsh.y) - hy);
                    scan_torso_px.push_back(torso);
                    scan_hip_x.push_back(hx / fw_s);
                    scan_hip_y.push_back(hy / fh_s);
                }
                room_scan_pct = static_cast<uint8_t>(std::min<size_t>(100, (scan_sh_comp.size() * 100) / 36));
                if (scan_sh_comp.size() >= 36) {
                    const float med_torso = median_of(scan_torso_px);
                    const float med_sh = median_of(scan_sh_comp);
                    if (use_rtmo) {
                        rtmo_engine.apply_room_scan_baseline(med_torso, med_sh,
                            static_cast<float>(frame.width), static_cast<float>(frame.height));
                    }
                    if (!scan_hip_x.empty()) {
                        room_lat_base = median_of(scan_hip_x);
                        room_hip_y_base = median_of(scan_hip_y);
                        has_room_base = true;
                    }
                    room_lat_ema = 0.0f;
                    room_h_ema = 0.0f;
                    room_zone_state = 0u;
                    room_scanned = true;
                    room_scan_pct = 100;
                    scan_pending = false;
                    char sbuf[160];
                    std::snprintf(sbuf, sizeof(sbuf),
                        "Room Scan LOCKED (torso=%.0fpx sh=%.0fpx scale=%.2fx)",
                        med_torso, med_sh, ring_scale_.load());
                    Logger::instance().info("ROOM", sbuf);
                }
            } else if (++scan_wait_frames > 140) {
                Logger::instance().warn("ROOM", "Room Scan timed out: stand facing the camera cleanly");
                scan_pending = false;
                room_scan_pct = 0;
            }
        }

        if (hand_ready && phone_rx.is_connected()) {
            phone_rx.send_hand_mesh(active_hands[0], active_hands[1],
                                    std::max(1, phone_frame.width), std::max(1, phone_frame.height),
                                    solved.depth_offset_m, solved.body_yaw_deg,
                                    room_zone_state, room_lat_ema, solved.depth_offset_m,
                                    ring_scale_.load(), room_scan_pct, room_scanned);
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

        // JAWS OREGION: emit 44-byte JBDY room-body telemetry to JAWS fusion server (127.0.0.1:11243)
        if (oregion_ok) {
            const float fw = static_cast<float>(std::max(1, frame.width));
            const float fh = static_cast<float>(std::max(1, frame.height));
            const bool hip_ok = pose.valid &&
                pose.screen[LM_LEFT_HIP].visibility > 0.35f &&
                pose.screen[LM_RIGHT_HIP].visibility > 0.35f;
            const bool legs_ok = hip_ok &&
                pose.screen[LM_LEFT_KNEE].visibility > 0.35f &&
                pose.screen[LM_RIGHT_KNEE].visibility > 0.35f;
            const bool sh_ok = pose.valid &&
                pose.screen[LM_LEFT_SHOULDER].visibility > 0.35f &&
                pose.screen[LM_RIGHT_SHOULDER].visibility > 0.35f;

            float lat_m = room_lat_ema;
            float height_m = room_h_ema;
            if (hip_ok) {
                const float hx = (0.5f * (pose.screen[LM_LEFT_HIP].x + pose.screen[LM_RIGHT_HIP].x)) / fw;
                const float hy = (0.5f * (pose.screen[LM_LEFT_HIP].y + pose.screen[LM_RIGHT_HIP].y)) / fh;
                if (!has_room_base) {
                    room_lat_base = hx;
                    room_hip_y_base = hy;
                    has_room_base = true;
                }
                // Camera horizontal span ~2.6m at typical room distance; vertical ~1.8m (+up).
                const float raw_lat = std::clamp((hx - room_lat_base) * 2.6f, -2.5f, 2.5f);
                const float raw_h = std::clamp((room_hip_y_base - hy) * 1.8f, -1.2f, 1.2f);
                room_lat_ema += (raw_lat - room_lat_ema) * 0.25f;
                room_h_ema += (raw_h - room_h_ema) * 0.25f;
                lat_m = room_lat_ema;
                height_m = room_h_ema;

                const float sh_y = sh_ok ? (0.5f * (pose.screen[LM_LEFT_SHOULDER].y + pose.screen[LM_RIGHT_SHOULDER].y)) / fh : hy;
                const float kn_y = legs_ok ? (0.5f * (pose.screen[LM_LEFT_KNEE].y + pose.screen[LM_RIGHT_KNEE].y)) / fh : hy;
                if (has_prev_step_y) {
                    const float inv_dt = 1.0f / std::max(0.01f, dt);
                    const float d_hip = std::fabs(hy - prev_hip_yn) * inv_dt;
                    const float d_sh = sh_ok ? (std::fabs(sh_y - prev_sh_yn) * inv_dt) : 0.0f;
                    const float d_kn = legs_ok ? (std::fabs(kn_y - prev_knee_yn) * inv_dt) : 0.0f;
                    // Combine hip/shoulder bounce + alternating knee lift for walk-in-place cadence.
                    const float inst = std::clamp(d_hip * 1.2f + d_sh * 1.1f + d_kn * 0.9f, 0.0f, 4.0f);
                    step_energy_ema = step_energy_ema * 0.78f + inst * 0.22f;
                }
                prev_hip_yn = hy;
                prev_sh_yn = sh_y;
                prev_knee_yn = kn_y;
                has_prev_step_y = true;
            } else {
                step_energy_ema *= 0.65f;
                has_prev_step_y = false;
            }

            uint8_t jbdy[44]{};
            jbdy[0] = 'J'; jbdy[1] = 'B'; jbdy[2] = 'D'; jbdy[3] = 'Y';
            jbdy[4] = pose.valid ? 1u : 0u;
            jbdy[5] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(ring_scale_.load() * 100.0f)), 40, 250));
            const uint16_t bflags = static_cast<uint16_t>(
                (hip_ok ? 1u : 0u) |
                (legs_ok ? 2u : 0u) |
                (depth_fb_enabled_.load() ? 4u : 0u));
            auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(jbdy + off, &v, 2); };
            auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(jbdy + off, &v, 4); };
            auto put_f32 = [&](size_t off, float v) {
                const float clean = std::isfinite(v) ? v : 0.0f;
                std::memcpy(jbdy + off, &clean, 4);
            };
            put_u16(6, bflags);
            put_u32(8, cur_seq);
            put_f32(12, pose.confidence);
            put_f32(16, lat_m);
            put_f32(20, solved.depth_offset_m);
            put_f32(24, height_m);
            put_f32(28, solved.body_yaw_deg);
            put_f32(32, step_energy_ema);
            put_f32(36, solved.head_yaw_deg);
            put_f32(40, solved.head_pitch_deg);
            oregion_sender.send(jbdy, sizeof(jbdy));

            // Update local Room-Plane depth-based zone using pure helper + on-screen hip guard:
            // Close or normal distance (or close override >= +0.20m) = GREEN SAFE immediately.
            const bool hips_in_frame = hip_ok &&
                pose.screen[LM_LEFT_HIP].visibility >= 0.50f &&
                pose.screen[LM_RIGHT_HIP].visibility >= 0.50f &&
                pose.screen[LM_LEFT_HIP].y < fh * 0.94f &&
                pose.screen[LM_RIGHT_HIP].y < fh * 0.94f;
            if (pose.valid && (solved.depth_offset_m >= 0.20f)) {
                room_zone_state = 0u;
            } else if (hips_in_frame) {
                room_zone_state = classify_room_zone(solved.depth_offset_m, solved.depth_offset_m >= 0.20f, room_zone_state, ring_scale_.load());
            } else {
                room_zone_state = 0u;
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
        } else if (scan_pending) {
            ui_status = "Scanning Room (" + std::to_string(room_scan_pct) + "%)...";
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
            snap_.room_lat_m = room_lat_ema;
            snap_.room_depth_m = solved.depth_offset_m;
            snap_.room_zone = room_zone_state;
            snap_.ring_scale = ring_scale_.load();
            snap_.room_scan_pct = room_scan_pct;
            snap_.room_scanned = room_scanned;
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
