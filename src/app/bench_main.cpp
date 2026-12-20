#include "core/bone_solver.hpp"
#include "core/gait_detector.hpp"
#include "core/pose_types.hpp"
#include "engine/onnx_hand_engine.hpp"
#include "engine/onnx_pose_engine.hpp"
#include "engine/onnx_rtmo_engine.hpp"
#include "engine/video_file_mf.hpp"

#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string resolve_model(const std::string& name) {
    char exe_buf[MAX_PATH]{};
    const DWORD n = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
    std::string exe_dir(exe_buf, n);
    const size_t pos = exe_dir.find_last_of("\\/");
    if (pos != std::string::npos) exe_dir = exe_dir.substr(0, pos);
    const std::vector<std::string> paths = {
        exe_dir + "\\models\\" + name,
        exe_dir + "\\..\\models\\" + name,
        "models\\" + name,
        "..\\models\\" + name
    };
    for (const auto& p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) return p;
    }
    return paths[0];
}

float percentile(std::vector<float> vals, float p) {
    if (vals.empty()) return 0.0f;
    std::sort(vals.begin(), vals.end());
    const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(p * static_cast<float>(vals.size() - 1)));
    return vals[idx];
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: jaw_bench.exe <video.mp4> [--max-frames N] [--hands] [--out-csv file.csv]\n");
        return 1;
    }

    const std::string video_path = argv[1];
    int max_frames = 300;
    bool run_hands = false;
    bool use_rtmo = false;
    std::string csv_path;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--max-frames" && i + 1 < argc) {
            max_frames = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--hands") {
            run_hands = true;
        } else if (arg == "--rtmo") {
            use_rtmo = true;
        } else if (arg == "--out-csv" && i + 1 < argc) {
            csv_path = argv[++i];
        }
    }

    jaw::VideoFileMF video;
    if (!video.open(video_path)) {
        std::fprintf(stderr, "Video open failed: %s\n", video.last_error().c_str());
        return 1;
    }

    jaw::OnnxRtmoEngine rtmo_engine;
    jaw::OnnxPoseEngine pose_engine;
    if (use_rtmo) {
        if (!rtmo_engine.initialize(resolve_model("rtmo-s.onnx"), true)) {
            std::fprintf(stderr, "RTMO engine init failed: %s\n", rtmo_engine.last_error().c_str());
            return 1;
        }
    } else {
        if (!pose_engine.initialize(
                resolve_model("person_detection_mediapipe_2023mar.onnx"),
                resolve_model("pose_estimation_mediapipe_2023mar.onnx"),
                true)) {
            std::fprintf(stderr, "Pose engine init failed: %s\n", pose_engine.last_error().c_str());
            return 1;
        }
    }

    jaw::OnnxHandEngine hand_engine;
    if (run_hands) {
        if (!hand_engine.initialize(
                resolve_model("palm_detection_mediapipe_2023feb.onnx"),
                resolve_model("handpose_estimation_mediapipe_2023feb.onnx"),
                true)) {
            std::fprintf(stderr, "Hand engine init failed: %s\n", hand_engine.last_error().c_str());
            return 1;
        }
    }

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path, std::ios::out | std::ios::trunc);
        csv << "frame,ts_s,status,raw_conf,det_score,pose_ms,det_ms,action,speed,cadence_hz,hands\n";
    }

    jaw::BoneSolver solver;
    jaw::GaitDetector gait;
    jaw::CameraFrame frame;

    int total = 0;
    int valid_frames = 0;
    int cnt_status[5]{};
    int cnt_action[5]{};
    int hands_seen_frames = 0;
    float sum_conf = 0.0f;
    float sum_det_ms = 0.0f;
    float sum_pose_ms = 0.0f;
    int det_runs = 0;
    std::vector<float> pose_ms_samples;
    pose_ms_samples.reserve(static_cast<size_t>(max_frames));

    // Second-difference jitter RMS on core world joints (shoulders + hips)
    std::array<jaw::Vec3, 4> prev1{};
    std::array<jaw::Vec3, 4> prev2{};
    int valid_streak = 0;
    double jitter_sq_sum = 0.0;
    size_t jitter_cnt = 0;

    double prev_ts = -1.0;
    double ts = 0.0;
    const int kJitterIds[4] = {
        jaw::LM_LEFT_SHOULDER, jaw::LM_RIGHT_SHOULDER, jaw::LM_LEFT_HIP, jaw::LM_RIGHT_HIP
    };

    while (total < max_frames && video.read_frame(frame, ts)) {
        const float dt = (prev_ts >= 0.0 && ts > prev_ts)
                             ? std::clamp(static_cast<float>(ts - prev_ts), 0.005f, 0.25f)
                             : (1.0f / std::max(1.0f, video.fps()));
        prev_ts = ts;

        jaw::InferenceStats stats{};
        jaw::PoseEstimate pose{};
        if (use_rtmo) {
            jaw::RtmoStats rs{};
            pose = rtmo_engine.infer(frame.rgb24.data(), frame.width, frame.height, dt, &rs);
            stats.pose_ms = rs.infer_ms;
            stats.raw_pose_conf = pose.confidence;
            stats.det_score = rs.det_score;
            stats.track_status = rs.track_status;
        } else {
            pose = pose_engine.infer(frame.rgb24.data(), frame.width, frame.height, &stats);
        }
        const jaw::SolvedPose solved = solver.solve(pose, dt);
        const jaw::GaitMetrics gm = gait.update(pose, static_cast<float>(ts), dt);

        int hand_cnt = 0;
        if (run_hands) {
            jaw::HandInferStats hs{};
            (void)hand_engine.infer(frame.rgb24.data(), frame.width, frame.height, &hs);
            hand_cnt = hs.hands_found;
            if (hand_cnt > 0) ++hands_seen_frames;
        }

        const int si = std::clamp(static_cast<int>(stats.track_status), 0, 4);
        ++cnt_status[si];
        if (pose.valid) {
            ++valid_frames;
            sum_conf += stats.raw_pose_conf;
            const int ai = std::clamp(static_cast<int>(gm.action), 0, 4);
            ++cnt_action[ai];

            std::array<jaw::Vec3, 4> cur{};
            for (int k = 0; k < 4; ++k) cur[static_cast<size_t>(k)] = solved.world_ue[static_cast<size_t>(kJitterIds[k])];
            if (valid_streak >= 2) {
                for (int k = 0; k < 4; ++k) {
                    const jaw::Vec3 dd = cur[static_cast<size_t>(k)] - (prev1[static_cast<size_t>(k)] * 2.0f) + prev2[static_cast<size_t>(k)];
                    jitter_sq_sum += static_cast<double>(jaw::length_sq(dd));
                    ++jitter_cnt;
                }
            }
            prev2 = prev1;
            prev1 = cur;
            ++valid_streak;
        } else {
            valid_streak = 0;
        }

        if (stats.used_detector) {
            sum_det_ms += stats.detect_ms;
            ++det_runs;
        }
        sum_pose_ms += stats.pose_ms;
        pose_ms_samples.push_back(stats.pose_ms);

        if (csv.is_open()) {
            csv << total << "," << ts << "," << si << "," << stats.raw_pose_conf << ","
                << stats.det_score << "," << stats.pose_ms << "," << stats.detect_ms << ","
                << jaw::action_name(gm.action) << "," << gm.speed << "," << gm.cadence_hz << ","
                << hand_cnt << "\n";
        }
        ++total;
    }

    const float lock_pct = total > 0 ? (100.0f * static_cast<float>(valid_frames) / static_cast<float>(total)) : 0.0f;
    const float avg_conf = valid_frames > 0 ? (sum_conf / static_cast<float>(valid_frames)) : 0.0f;
    const float avg_det = det_runs > 0 ? (sum_det_ms / static_cast<float>(det_runs)) : 0.0f;
    const float avg_pose = total > 0 ? (sum_pose_ms / static_cast<float>(total)) : 0.0f;
    const float p95_pose = percentile(pose_ms_samples, 0.95f);
    const float jitter_rms = jitter_cnt > 0 ? static_cast<float>(std::sqrt(jitter_sq_sum / static_cast<double>(jitter_cnt))) : 0.0f;

    std::printf("JAWcore Video Benchmark\n");
    std::printf("  video:       %s (%dx%d @ %.2f fps)\n", video_path.c_str(), video.width(), video.height(), video.fps());
    std::printf("  provider:    %s (%s)\n",
                (use_rtmo ? rtmo_engine.execution_provider() : pose_engine.execution_provider()).c_str(),
                use_rtmo ? "RTMO-s" : "BlazePose");
    std::printf("  frames:      %d (valid=%d, lock=%.1f%%)\n", total, valid_frames, lock_pct);
    std::printf("  status:      SEARCH=%d ACQUIRED=%d TRACK=%d GRACE_HOLD=%d LOST=%d\n",
                cnt_status[0], cnt_status[1], cnt_status[2], cnt_status[3], cnt_status[4]);
    std::printf("  avg_conf:    %.3f\n", avg_conf);
    std::printf("  latency_ms:  det_avg=%.2f (runs=%d) pose_avg=%.2f pose_p95=%.2f\n",
                avg_det, det_runs, avg_pose, p95_pose);
    std::printf("  jitter_rms:  %.5f m (filtered torso/hip 2nd diff)\n", jitter_rms);
    std::printf("  actions:     IDLE=%d WALK=%d RUN=%d CROUCH=%d JUMP=%d\n",
                cnt_action[0], cnt_action[1], cnt_action[2], cnt_action[3], cnt_action[4]);
    if (run_hands) {
        std::printf("  hands_frames: %d/%d\n", hands_seen_frames, total);
    }
    return total > 0 ? 0 : 1;
}
