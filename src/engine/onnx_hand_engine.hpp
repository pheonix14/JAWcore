#pragma once

#include "core/hand_decode.hpp"
#include "core/one_euro_filter.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace jaw {

struct HandInferStats {
    float detect_ms = 0.0f;
    float hand_ms = 0.0f;
    int hands_found = 0;
};

class OnnxHandEngine {
public:
    OnnxHandEngine();
    ~OnnxHandEngine();
    OnnxHandEngine(const OnnxHandEngine&) = delete;
    OnnxHandEngine& operator=(const OnnxHandEngine&) = delete;

    bool initialize(
        const std::string& palm_model_path,
        const std::string& hand_model_path,
        bool prefer_gpu_directml = true);

    bool is_ready() const { return ready_; }
    std::string execution_provider() const { return ep_name_; }
    std::string last_error() const { return last_error_; }
    std::string describe_models() const { return model_summary_; }

    std::array<HandPoseEstimate, 2> infer(
        const uint8_t* rgb24,
        int width,
        int height,
        HandInferStats* out_stats = nullptr);

    void probe_models(const uint8_t* rgb24, int width, int height, HandInferStats& out_stats);

private:
    struct SessionState;
    std::vector<PalmDetection> run_palm_detector(
        const uint8_t* rgb24,
        int width,
        int height,
        float& out_ms);
    HandPoseEstimate run_hand_estimator(
        const uint8_t* rgb24,
        int width,
        int height,
        const PoseRoi& roi,
        float& out_ms);

    bool ready_ = false;
    std::string ep_name_ = "Uninitialized";
    std::string last_error_;
    std::string model_summary_;
    std::vector<Vec2> anchors_;
    std::array<GrabDetector, 2> grab_detectors_{};
    struct TrackSlot {
        bool active = false;
        int missed_frames = 0;
        HandPoseEstimate last_raw{};
        std::array<OneEuroFilter3D, kNumHandLandmarks> screen_filters{};
        std::array<OneEuroFilter3D, kNumHandLandmarks> world_filters{};
    };
    std::array<TrackSlot, 2> slots_{};
    int frames_since_palm_ = 999;
    std::chrono::steady_clock::time_point last_infer_tp_{};
    bool has_infer_tp_ = false;
    SessionState* state_ = nullptr;
};

} // namespace jaw
