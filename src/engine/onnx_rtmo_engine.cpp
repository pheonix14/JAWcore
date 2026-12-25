#include "engine/onnx_rtmo_engine.hpp"

#include "onnxruntime_c_api.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

namespace jaw {

namespace {

constexpr int kRtmoSize = 640;
constexpr float kMinDetScore = 0.35f;
constexpr float kMaintainDetScore = 0.25f;
constexpr int kMaxGraceFrames = 8;

struct JawDmlDeviceOptions {
    int preference;
    uint32_t filter;
};

struct JawOrtDmlApiPrefix {
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML)(OrtSessionOptions*, int);
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML1)(OrtSessionOptions*, void*, void*);
    OrtStatus*(ORT_API_CALL* CreateGPUAllocationFromD3DResource)(void*, void**);
    OrtStatus*(ORT_API_CALL* FreeGPUAllocation)(void*);
    OrtStatus*(ORT_API_CALL* GetD3D12ResourceFromAllocation)(void*, void*, void**);
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML2)(OrtSessionOptions*, JawDmlDeviceOptions*);
};

std::wstring utf8_to_wide_path(const std::string& s) {
    if (s.empty()) return {};
#ifdef _WIN32
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring out(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), n);
    return out;
#else
    return std::wstring(s.begin(), s.end());
#endif
}

bool try_enable_dml(const OrtApi* ort, OrtSessionOptions* opts, std::string& ep_label) {
    const JawOrtDmlApiPrefix* dml_api = nullptr;
    OrtStatus* st = ort->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dml_api));
    if (!st && dml_api) {
        if (OrtStatus* sm = ort->SetSessionExecutionMode(opts, ORT_SEQUENTIAL)) ort->ReleaseStatus(sm);
        if (OrtStatus* mp = ort->DisableMemPattern(opts)) ort->ReleaseStatus(mp);
        if (dml_api->SessionOptionsAppendExecutionProvider_DML2) {
            JawDmlDeviceOptions dev_opts{1, 1u};
            if (OrtStatus* st2 = dml_api->SessionOptionsAppendExecutionProvider_DML2(opts, &dev_opts)) {
                ort->ReleaseStatus(st2);
            } else {
                ep_label = "DirectML (GPU HighPerformance)";
                return true;
            }
        }
        if (dml_api->SessionOptionsAppendExecutionProvider_DML) {
            if (OrtStatus* st3 = dml_api->SessionOptionsAppendExecutionProvider_DML(opts, 0)) {
                ort->ReleaseStatus(st3);
            } else {
                ep_label = "DirectML (GPU 0)";
                return true;
            }
        }
    } else if (st) {
        ort->ReleaseStatus(st);
    }
    ep_label = "CPU";
    return false;
}

// COCO-17 -> BlazePose-33 landmark index table
void preprocess_rtmo(const uint8_t* rgb, int w, int h, std::vector<float>& nchw_out, float& out_ratio) {
    out_ratio = std::min(static_cast<float>(kRtmoSize) / static_cast<float>(h),
                         static_cast<float>(kRtmoSize) / static_cast<float>(w));
    const int rw = std::max(1, std::min(kRtmoSize, static_cast<int>(std::floor(static_cast<float>(w) * out_ratio))));
    const int rh = std::max(1, std::min(kRtmoSize, static_cast<int>(std::floor(static_cast<float>(h) * out_ratio))));

    const size_t plane = static_cast<size_t>(kRtmoSize * kRtmoSize);
    nchw_out.assign(plane * 3u, 114.0f);

    const float scale_x = static_cast<float>(w) / static_cast<float>(rw);
    const float scale_y = static_cast<float>(h) / static_cast<float>(rh);
    for (int dy = 0; dy < rh; ++dy) {
        const float sy = std::clamp((static_cast<float>(dy) + 0.5f) * scale_y - 0.5f, 0.0f, static_cast<float>(h - 1));
        const int y0 = static_cast<int>(std::floor(sy));
        const int y1 = std::min(y0 + 1, h - 1);
        const float fy = sy - static_cast<float>(y0);
        for (int dx = 0; dx < rw; ++dx) {
            const float sx = std::clamp((static_cast<float>(dx) + 0.5f) * scale_x - 0.5f, 0.0f, static_cast<float>(w - 1));
            const int x0 = static_cast<int>(std::floor(sx));
            const int x1 = std::min(x0 + 1, w - 1);
            const float fx = sx - static_cast<float>(x0);

            const size_t i00 = (static_cast<size_t>(y0) * w + x0) * 3u;
            const size_t i10 = (static_cast<size_t>(y0) * w + x1) * 3u;
            const size_t i01 = (static_cast<size_t>(y1) * w + x0) * 3u;
            const size_t i11 = (static_cast<size_t>(y1) * w + x1) * 3u;
            const size_t dst = static_cast<size_t>(dy) * kRtmoSize + dx;

            // Convert RGB -> BGR channels for OpenMMLab/rtmlib RTMO weights
            for (int c_out = 0; c_out < 3; ++c_out) {
                const int c_in = 2 - c_out;
                const float v00 = static_cast<float>(rgb[i00 + c_in]);
                const float v10 = static_cast<float>(rgb[i10 + c_in]);
                const float v01 = static_cast<float>(rgb[i01 + c_in]);
                const float v11 = static_cast<float>(rgb[i11 + c_in]);
                const float top = v00 + (v10 - v00) * fx;
                const float bot = v01 + (v11 - v01) * fx;
                nchw_out[static_cast<size_t>(c_out) * plane + dst] = top + (bot - top) * fy;
            }
        }
    }
}

// COCO-17 -> BlazePose-33 landmark index table
constexpr int kCocoToMp[17] = {
    LM_NOSE,
    LM_LEFT_EYE,
    LM_RIGHT_EYE,
    LM_LEFT_EAR,
    LM_RIGHT_EAR,
    LM_LEFT_SHOULDER,
    LM_RIGHT_SHOULDER,
    LM_LEFT_ELBOW,
    LM_RIGHT_ELBOW,
    LM_LEFT_WRIST,
    LM_RIGHT_WRIST,
    LM_LEFT_HIP,
    LM_RIGHT_HIP,
    LM_LEFT_KNEE,
    LM_RIGHT_KNEE,
    LM_LEFT_ANKLE,
    LM_RIGHT_ANKLE
};

} // namespace

struct OnnxRtmoEngine::State {
    const OrtApi* ort = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* cpu_mem = nullptr;
    OrtSession* session = nullptr;
    std::vector<std::string> in_names;
    std::vector<std::string> out_names;
    std::vector<float> input_buf;
};

OnnxRtmoEngine::OnnxRtmoEngine() : state_(new State()) {
    for (size_t i = 0; i < 17; ++i) {
        // Extra stability for head keypoints (0..4)
        const bool is_head = (i <= 4);
        fx_[i] = OneEuroFilter(is_head ? 0.65f : 1.15f, is_head ? 0.008f : 0.015f, 1.0f);
        fy_[i] = OneEuroFilter(is_head ? 0.65f : 1.15f, is_head ? 0.008f : 0.015f, 1.0f);
    }
}

void OnnxRtmoEngine::recalibrate_baseline() {
    room_depth_est_.reset();
    max_sh_torso_ratio_ = 0.72f;
    last_depth_m_ = 0.0f;
    last_body_yaw_deg_ = 0.0f;
    last_head_yaw_deg_ = 0.0f;
    last_head_pitch_deg_ = 0.0f;
    depth_filter_.reset();
    body_yaw_filter_.reset();
    head_yaw_filter_.reset();
    head_pitch_filter_.reset();
}

void OnnxRtmoEngine::apply_room_scan_baseline(float torso_px, float sh_comp_px, float frame_w, float frame_h) {
    room_depth_est_.apply_scanned_baseline(torso_px, sh_comp_px, frame_w, frame_h);
    last_depth_m_ = 0.0f;
    depth_filter_.reset();
}

OnnxRtmoEngine::~OnnxRtmoEngine() {
    shutdown();
    delete state_;
    state_ = nullptr;
}

void OnnxRtmoEngine::shutdown() {
    ready_ = false;
    tracking_ = false;
    has_prev_center_ = false;
    miss_count_ = 0;
    f_active_.fill(false);
    if (!state_ || !state_->ort) return;
    const OrtApi* ort = state_->ort;
    if (state_->session) {
        ort->ReleaseSession(state_->session);
        state_->session = nullptr;
    }
    if (state_->cpu_mem) {
        ort->ReleaseMemoryInfo(state_->cpu_mem);
        state_->cpu_mem = nullptr;
    }
    if (state_->env) {
        ort->ReleaseEnv(state_->env);
        state_->env = nullptr;
    }
    state_->in_names.clear();
    state_->out_names.clear();
}

bool OnnxRtmoEngine::initialize(const std::string& rtmo_model_path, bool prefer_gpu_directml) {
    shutdown();
    last_error_.clear();

    const OrtApiBase* base = OrtGetApiBase();
    if (!base) {
        last_error_ = "OrtGetApiBase returned null.";
        return false;
    }
    state_->ort = base->GetApi(ORT_API_VERSION);
    if (!state_->ort) {
        last_error_ = "Failed to acquire ONNX Runtime API.";
        return false;
    }
    const OrtApi* ort = state_->ort;

    if (OrtStatus* st = ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "jaw_rtmo", &state_->env)) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }
    if (OrtStatus* st = ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &state_->cpu_mem)) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }

    auto build_session = [&](bool use_dml, std::string& out_ep) -> bool {
        OrtSessionOptions* opts = nullptr;
        if (OrtStatus* st = ort->CreateSessionOptions(&opts)) {
            last_error_ = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        (void)ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        if (use_dml) {
            try_enable_dml(ort, opts, out_ep);
        } else {
            out_ep = "CPU";
        }
        OrtSession* sess = nullptr;
        const std::wstring wp = utf8_to_wide_path(rtmo_model_path);
        OrtStatus* st = ort->CreateSession(state_->env, wp.c_str(), opts, &sess);
        ort->ReleaseSessionOptions(opts);
        if (st) {
            last_error_ = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        state_->session = sess;
        return true;
    };

    std::string ep_used = "CPU";
    if (!build_session(prefer_gpu_directml, ep_used)) {
        if (prefer_gpu_directml && build_session(false, ep_used)) {
            last_error_.clear();
        } else {
            shutdown();
            return false;
        }
    }

    OrtAllocator* alloc = nullptr;
    if (OrtStatus* st = ort->GetAllocatorWithDefaultOptions(&alloc)) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        shutdown();
        return false;
    }

    std::ostringstream oss;
    oss << "EP=" << ep_used << " | RTMO-s ";

    size_t in_cnt = 0;
    (void)ort->SessionGetInputCount(state_->session, &in_cnt);
    for (size_t i = 0; i < in_cnt; ++i) {
        char* nm = nullptr;
        if (OrtStatus* st = ort->SessionGetInputName(state_->session, i, alloc, &nm)) {
            ort->ReleaseStatus(st);
            continue;
        }
        state_->in_names.emplace_back(nm);
        (void)ort->AllocatorFree(alloc, nm);
        oss << "in=" << state_->in_names.back() << "[1,3,640,640] ";
    }
    size_t out_cnt = 0;
    (void)ort->SessionGetOutputCount(state_->session, &out_cnt);
    for (size_t i = 0; i < out_cnt; ++i) {
        char* nm = nullptr;
        if (OrtStatus* st = ort->SessionGetOutputName(state_->session, i, alloc, &nm)) {
            ort->ReleaseStatus(st);
            continue;
        }
        state_->out_names.emplace_back(nm);
        (void)ort->AllocatorFree(alloc, nm);
        oss << (i == 0 ? "out=" : ",") << state_->out_names.back();
    }

    if (state_->in_names.empty() || state_->out_names.size() < 2) {
        last_error_ = "Unexpected RTMO ONNX I/O layout.";
        shutdown();
        return false;
    }

    ep_name_ = ep_used;
    model_summary_ = oss.str();
    ready_ = true;
    return true;
}

PoseEstimate OnnxRtmoEngine::infer(
    const uint8_t* rgb24,
    int width,
    int height,
    float dt_sec,
    RtmoStats* out_stats) {
    RtmoStats stats{};
    if (!ready_ || !rgb24 || width <= 0 || height <= 0) {
        if (out_stats) *out_stats = stats;
        return {};
    }

    const auto t0 = std::chrono::steady_clock::now();
    float ratio = 1.0f;
    preprocess_rtmo(rgb24, width, height, state_->input_buf, ratio);

    const OrtApi* ort = state_->ort;
    int64_t in_shape[4] = {1, 3, kRtmoSize, kRtmoSize};
    OrtValue* in_tensor = nullptr;
    OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(
        state_->cpu_mem,
        state_->input_buf.data(),
        state_->input_buf.size() * sizeof(float),
        in_shape,
        4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor);
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        if (out_stats) *out_stats = stats;
        return {};
    }

    const char* in_cnames[1] = {state_->in_names[0].c_str()};
    std::vector<const char*> out_cnames;
    out_cnames.reserve(state_->out_names.size());
    for (const auto& n : state_->out_names) out_cnames.push_back(n.c_str());
    std::vector<OrtValue*> outs(out_cnames.size(), nullptr);

    st = ort->Run(state_->session, nullptr, in_cnames, &in_tensor, 1,
                  out_cnames.data(), out_cnames.size(), outs.data());
    ort->ReleaseValue(in_tensor);

    const auto t1 = std::chrono::steady_clock::now();
    stats.infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        for (auto* v : outs) if (v) ort->ReleaseValue(v);
        if (out_stats) *out_stats = stats;
        return {};
    }

    const float* dets = nullptr;
    const float* kpts = nullptr;
    int64_t num_dets = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        if (!outs[i]) continue;
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (OrtStatus* s1 = ort->GetTensorTypeAndShape(outs[i], &info)) {
            ort->ReleaseStatus(s1);
            continue;
        }
        size_t dims = 0;
        (void)ort->GetDimensionsCount(info, &dims);
        std::vector<int64_t> shp(dims, 0);
        (void)ort->GetDimensions(info, shp.data(), dims);
        ort->ReleaseTensorTypeAndShapeInfo(info);

        float* ptr = nullptr;
        if (OrtStatus* s2 = ort->GetTensorMutableData(outs[i], reinterpret_cast<void**>(&ptr))) {
            ort->ReleaseStatus(s2);
            continue;
        }
        if (dims == 3 && shp[2] == 5) {
            dets = ptr;
            num_dets = shp[1];
        } else if (dims == 4 && shp[2] == 17 && shp[3] == 3) {
            kpts = ptr;
        }
    }

    const float thresh = tracking_ ? kMaintainDetScore : kMinDetScore;
    int best_idx = -1;
    float best_rank = -1.0f;
    float best_score = 0.0f;
    int valid_cnt = 0;
    const float inv_ratio = ratio > 1e-6f ? (1.0f / ratio) : 1.0f;
    const float diag = std::max(1.0f, std::hypot(static_cast<float>(width), static_cast<float>(height)));

    if (dets && kpts && num_dets > 0) {
        for (int64_t i = 0; i < num_dets; ++i) {
            const float* d = dets + i * 5;
            const float sc = d[4];
            if (!std::isfinite(sc) || sc < thresh) continue;
            ++valid_cnt;
            const float bx1 = d[0] * inv_ratio;
            const float by1 = d[1] * inv_ratio;
            const float bx2 = d[2] * inv_ratio;
            const float by2 = d[3] * inv_ratio;
            const float area_frac = std::max(0.0f, bx2 - bx1) * std::max(0.0f, by2 - by1) /
                                    std::max(1.0f, static_cast<float>(width * height));
            float rank = sc * (0.7f + 0.6f * std::min(1.0f, area_frac * 2.5f));
            if (has_prev_center_) {
                const float cx = 0.5f * (bx1 + bx2);
                const float cy = 0.5f * (by1 + by2);
                const float dist = std::hypot(cx - prev_cx_, cy - prev_cy_) / diag;
                rank *= (1.0f - 0.35f * std::clamp(dist, 0.0f, 1.0f));
            }
            if (rank > best_rank) {
                best_rank = rank;
                best_idx = static_cast<int>(i);
                best_score = sc;
            }
        }
    }

    stats.num_persons = valid_cnt;
    stats.det_score = best_score;

    PoseEstimate est{};
    if (best_idx >= 0) {
        const float* d = dets + static_cast<size_t>(best_idx) * 5;
        const float* kp = kpts + static_cast<size_t>(best_idx) * 17 * 3;
        est.bbox_x1 = std::clamp(d[0] * inv_ratio, 0.0f, static_cast<float>(width));
        est.bbox_y1 = std::clamp(d[1] * inv_ratio, 0.0f, static_cast<float>(height));
        est.bbox_x2 = std::clamp(d[2] * inv_ratio, 0.0f, static_cast<float>(width));
        est.bbox_y2 = std::clamp(d[3] * inv_ratio, 0.0f, static_cast<float>(height));
        est.confidence = std::clamp(best_score, 0.0f, 1.0f);

        prev_cx_ = 0.5f * (est.bbox_x1 + est.bbox_x2);
        prev_cy_ = 0.5f * (est.bbox_y1 + est.bbox_y2);
        has_prev_center_ = true;

        const float safe_dt = std::isfinite(dt_sec) ? std::clamp(dt_sec, 0.004f, 0.2f) : (1.0f / 30.0f);
        int good = 0;
        for (int j = 0; j < 17; ++j) {
            const float rx = kp[j * 3 + 0] * inv_ratio;
            const float ry = kp[j * 3 + 1] * inv_ratio;
            const float rs = std::clamp(kp[j * 3 + 2], 0.0f, 1.0f);
            float sx = rx;
            float sy = ry;
            if (std::isfinite(rx) && std::isfinite(ry) && rs >= 0.25f) {
                if (!f_active_[static_cast<size_t>(j)]) {
                    fx_[static_cast<size_t>(j)].reset();
                    fy_[static_cast<size_t>(j)].reset();
                    f_active_[static_cast<size_t>(j)] = true;
                }
                sx = fx_[static_cast<size_t>(j)].update(rx, safe_dt);
                sy = fy_[static_cast<size_t>(j)].update(ry, safe_dt);
            } else {
                f_active_[static_cast<size_t>(j)] = false;
            }
            if (rs >= 0.40f) ++good;
            est.screen[static_cast<size_t>(kCocoToMp[j])] = {sx, sy, 0.0f, rs, rs};
        }
        stats.good_keypoints = good;

        // Build clean metric 3D coordinates (MediaPipe axes: x=right, y=down, z=away) centered at hips/shoulders
        const auto& lsh = est.screen[LM_LEFT_SHOULDER];
        const auto& rsh = est.screen[LM_RIGHT_SHOULDER];
        const auto& lhip = est.screen[LM_LEFT_HIP];
        const auto& rhip = est.screen[LM_RIGHT_HIP];
        const float sh_w = (lsh.visibility >= 0.35f && rsh.visibility >= 0.35f)
                               ? std::hypot(lsh.x - rsh.x, lsh.y - rsh.y)
                               : 0.0f;
        const bool hip_ok = (lhip.visibility >= 0.35f && rhip.visibility >= 0.35f);
        const float torso_px = (sh_w > 10.0f && hip_ok)
                                   ? std::hypot(0.5f * (lsh.x + rsh.x) - 0.5f * (lhip.x + rhip.x),
                                                0.5f * (lsh.y + rsh.y) - 0.5f * (lhip.y + rhip.y))
                                   : 0.0f;
        const float m_per_px = (sh_w > 20.0f) ? (0.38f / sh_w)
                                              : ((torso_px > 20.0f) ? (0.50f / torso_px) : (1.0f / std::max(100.0f, static_cast<float>(height))));
        const float ox = hip_ok ? 0.5f * (lhip.x + rhip.x) : 0.5f * (lsh.x + rsh.x);
        const float oy = hip_ok ? 0.5f * (lhip.y + rhip.y) : (0.5f * (lsh.y + rsh.y) + 0.50f / m_per_px);

        for (int j = 0; j < 17; ++j) {
            const int mp_i = kCocoToMp[j];
            const auto& lm = est.screen[static_cast<size_t>(mp_i)];
            est.world[static_cast<size_t>(mp_i)] = {
                (lm.x - ox) * m_per_px,
                (lm.y - oy) * m_per_px,
                0.0f
            };
        }
        // Subtle forward nose Z so head orientation faces camera cleanly
        est.world[LM_NOSE].z = -0.06f;

        // Forward arm Z prior: 2D RTMO has z=0, so arms crossing/foreshortening in front of the torso
        // would clip inside the chest/stomach. Real elbows/wrists bend forward (-Z in MediaPipe).
        auto push_arm_forward = [&](int sh_i, int el_i, int wr_i) {
            const auto& sh = est.screen[static_cast<size_t>(sh_i)];
            const auto& el = est.screen[static_cast<size_t>(el_i)];
            const auto& wr = est.screen[static_cast<size_t>(wr_i)];
            if (sh.visibility < 0.35f || el.visibility < 0.35f || wr.visibility < 0.35f) return;
            const float sh_min_x = std::min(lsh.x, rsh.x);
            const float sh_max_x = std::max(lsh.x, rsh.x);
            const float sh_mid_x = 0.5f * (lsh.x + rsh.x);
            const float sh_mid_y = 0.5f * (lsh.y + rsh.y);
            const float hip_mid_y = hip_ok ? 0.5f * (lhip.y + rhip.y) : (sh_mid_y + std::max(60.0f, sh_w * 1.25f));
            const float half_w = std::max(20.0f, 0.55f * (sh_max_x - sh_min_x));

            const bool wr_over_torso =
                (std::fabs(wr.x - sh_mid_x) < half_w) &&
                (wr.y > sh_mid_y - 0.15f * half_w) &&
                (wr.y < hip_mid_y + 0.25f * half_w);
            const float fa_len_m = std::hypot(est.world[static_cast<size_t>(wr_i)].x - est.world[static_cast<size_t>(el_i)].x,
                                              est.world[static_cast<size_t>(wr_i)].y - est.world[static_cast<size_t>(el_i)].y);
            const float foreshorten = std::clamp((0.26f - fa_len_m) / 0.20f, 0.0f, 1.0f);

            float wr_fwd = 0.10f * foreshorten;
            float el_fwd = 0.04f * foreshorten;
            if (wr_over_torso) {
                const float center_t = 1.0f - std::clamp(std::fabs(wr.x - sh_mid_x) / half_w, 0.0f, 1.0f);
                wr_fwd = std::max(wr_fwd, 0.22f + 0.14f * center_t);
                el_fwd = std::max(el_fwd, 0.10f + 0.06f * center_t);
            }
            est.world[static_cast<size_t>(wr_i)].z = -wr_fwd;
            est.world[static_cast<size_t>(el_i)].z = -el_fwd;
        };
        push_arm_forward(LM_LEFT_SHOULDER, LM_LEFT_ELBOW, LM_LEFT_WRIST);
        push_arm_forward(LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW, LM_RIGHT_WRIST);

        // Synthesize hand index + foot index stubs from wrist/ankle so bone_solver stays neutral/valid
        est.screen[LM_LEFT_INDEX] = est.screen[LM_LEFT_WRIST];
        est.screen[LM_RIGHT_INDEX] = est.screen[LM_RIGHT_WRIST];
        est.world[LM_LEFT_INDEX] = est.world[LM_LEFT_WRIST] + Vec3{0.0f, 0.08f, 0.0f};
        est.world[LM_RIGHT_INDEX] = est.world[LM_RIGHT_WRIST] + Vec3{0.0f, 0.08f, 0.0f};
        est.screen[LM_LEFT_HEEL] = est.screen[LM_LEFT_ANKLE];
        est.screen[LM_RIGHT_HEEL] = est.screen[LM_RIGHT_ANKLE];
        est.screen[LM_LEFT_FOOT_INDEX] = est.screen[LM_LEFT_ANKLE];
        est.screen[LM_RIGHT_FOOT_INDEX] = est.screen[LM_RIGHT_ANKLE];
        est.world[LM_LEFT_HEEL] = est.world[LM_LEFT_ANKLE] + Vec3{0.0f, 0.03f, 0.04f};
        est.world[LM_RIGHT_HEEL] = est.world[LM_RIGHT_ANKLE] + Vec3{0.0f, 0.03f, 0.04f};
        est.world[LM_LEFT_FOOT_INDEX] = est.world[LM_LEFT_ANKLE] + Vec3{0.0f, 0.03f, -0.10f};
        est.world[LM_RIGHT_FOOT_INDEX] = est.world[LM_RIGHT_ANKLE] + Vec3{0.0f, 0.03f, -0.10f};

        // Synthesize missing hips directly below shoulders when seated close-up so spine stays upright
        if (!hip_ok && sh_w > 20.0f) {
            const float sh_mx = 0.5f * (lsh.x + rsh.x);
            const float sh_my = 0.5f * (lsh.y + rsh.y);
            const float drop_px = sh_w * 1.25f;
            est.world[LM_LEFT_HIP] = {0.10f, 0.0f, 0.0f};
            est.world[LM_RIGHT_HIP] = {-0.10f, 0.0f, 0.0f};
            est.screen[LM_LEFT_HIP] = {sh_mx + 0.28f * sh_w, sh_my + drop_px, 0.0f, 0.65f, 0.65f};
            est.screen[LM_RIGHT_HIP] = {sh_mx - 0.28f * sh_w, sh_my + drop_px, 0.0f, 0.65f, 0.65f};
        }

        // Smooth forward/back depth (apparent torso/shoulder scale) + body yaw + head yaw/pitch
        const auto& nose = est.screen[LM_NOSE];
        const auto& lear = est.screen[LM_LEFT_EAR];
        const auto& rear = est.screen[LM_RIGHT_EAR];
        const bool nose_ok = nose.visibility >= 0.45f;
        const bool lear_ok = lear.visibility >= 0.40f;
        const bool rear_ok = rear.visibility >= 0.40f;

        const bool both_sh_seen = (lsh.visibility >= 0.45f && rsh.visibility >= 0.45f);
        const bool hips_on_screen = hip_ok &&
                                    lhip.visibility >= 0.50f && rhip.visibility >= 0.50f &&
                                    lhip.y < static_cast<float>(height) * 0.94f &&
                                    rhip.y < static_cast<float>(height) * 0.94f;
        const bool face_seen =
            est.screen[LM_NOSE].visibility >= 0.45f ||
            est.screen[LM_LEFT_EYE].visibility >= 0.45f ||
            est.screen[LM_RIGHT_EYE].visibility >= 0.45f;
        // Facing front in mirrored camera: anatomical left shoulder (viewer-right) has x > right shoulder.
        // Facing back: shoulders swap horizontally (rsh.x > lsh.x) with no face visible.
        const bool facing_back = !face_seen && both_sh_seen && (rsh.x > lsh.x + 12.0f);

        float raw_body_yaw = 0.0f;
        if (facing_back) {
            raw_body_yaw = 180.0f;
        } else if (sh_w > 20.0f && torso_px > 24.0f) {
            const float ratio_st = sh_w / torso_px;
            if (ratio_st > max_sh_torso_ratio_ && ratio_st < 1.25f) {
                max_sh_torso_ratio_ = ratio_st;
            }
            const float cos_y = std::clamp(ratio_st / std::max(0.55f, max_sh_torso_ratio_), 0.25f, 1.0f);
            float yaw_mag = std::acos(cos_y) * (180.0f / kPi);
            float sign = 0.0f;
            const float sh_mx = 0.5f * (lsh.x + rsh.x);
            if (nose_ok) {
                const float off = (nose.x - sh_mx) / std::max(20.0f, sh_w);
                if (std::fabs(off) > 0.08f) sign = off > 0.0f ? 1.0f : -1.0f;
            } else if (lear_ok && !rear_ok) {
                sign = -1.0f;
            } else if (rear_ok && !lear_ok) {
                sign = 1.0f;
            }
            raw_body_yaw = std::clamp(sign * yaw_mag, -72.0f, 72.0f);
        }
        last_body_yaw_deg_ = body_yaw_filter_.update(raw_body_yaw, safe_dt);
        est.body_yaw_deg = last_body_yaw_deg_;

        // Separate torso/shoulder baselines + foreshortening compensation + close-range physical guard
        if (depth_enabled_) {
            RoomDepthInput rin{};
            rin.frame_w = static_cast<float>(width);
            rin.frame_h = static_cast<float>(height);
            rin.bbox_w = std::max(0.0f, est.bbox_x2 - est.bbox_x1);
            rin.bbox_h = std::max(0.0f, est.bbox_y2 - est.bbox_y1);
            rin.shoulder_w_px = sh_w;
            rin.torso_px = hips_on_screen ? torso_px : 0.0f;
            rin.body_yaw_deg = last_body_yaw_deg_;
            rin.shoulders_valid = both_sh_seen && (sh_w > 24.0f);
            rin.hips_on_screen = hips_on_screen;
            const RoomDepthResult dres = room_depth_est_.update(rin);
            last_depth_m_ = depth_filter_.update(dres.depth_m, safe_dt);
            if (dres.is_close_override) {
                last_depth_m_ = std::max(last_depth_m_, 0.25f);
            }
        } else {
            last_depth_m_ = depth_filter_.update(0.0f, safe_dt);
        }
        est.depth_offset_m = last_depth_m_;

        // Head yaw + pitch relative to ears/shoulders (returns cleanly to 0 when head is cropped off)
        float raw_hy = 0.0f;
        float raw_hp = 0.0f;
        if (nose_ok && (lear_ok || rear_ok)) {
            const float ear_x = (lear_ok && rear_ok) ? 0.5f * (lear.x + rear.x) : (lear_ok ? lear.x : rear.x);
            const float ear_y = (lear_ok && rear_ok) ? 0.5f * (lear.y + rear.y) : (lear_ok ? lear.y : rear.y);
            const float head_w = (lear_ok && rear_ok) ? std::max(24.0f, std::fabs(lear.x - rear.x)) : std::max(24.0f, sh_w * 0.42f);
            raw_hy = std::clamp(((nose.x - ear_x) / head_w) * 110.0f, -65.0f, 65.0f);
            raw_hp = std::clamp(((nose.y - ear_y) / head_w) * 90.0f - 8.0f, -40.0f, 40.0f);
        }
        last_head_yaw_deg_ = head_yaw_filter_.update(raw_hy, safe_dt);
        last_head_pitch_deg_ = head_pitch_filter_.update(raw_hp, safe_dt);
        est.head_yaw_deg = last_head_yaw_deg_;
        est.head_pitch_deg = last_head_pitch_deg_;

        // Wait: in mirror=true mode, COCO left/right map identically to MediaPipe screen x/y.
        // Reject tiny bogus boxes (< 2 valid keypoints)
        est.valid = (good >= 4);
    }

    for (auto* v : outs) if (v) ort->ReleaseValue(v);

    if (est.valid) {
        const bool was_tracking = tracking_;
        tracking_ = true;
        miss_count_ = 0;
        last_good_ = est;
        stats.track_status = was_tracking ? TrackStatus::Tracking : TrackStatus::Acquired;
        if (out_stats) *out_stats = stats;
        return est;
    }

    if (tracking_) {
        ++miss_count_;
        if (miss_count_ <= kMaxGraceFrames) {
            PoseEstimate held = last_good_;
            held.confidence *= std::pow(0.92f, static_cast<float>(miss_count_));
            stats.track_status = TrackStatus::GraceHold;
            if (out_stats) *out_stats = stats;
            return held;
        }
        tracking_ = false;
        has_prev_center_ = false;
        last_good_ = {};
        f_active_.fill(false);
        stats.track_status = TrackStatus::Lost;
        if (out_stats) *out_stats = stats;
        return {};
    }

    stats.track_status = TrackStatus::Searching;
    if (out_stats) *out_stats = stats;
    return {};
}

} // namespace jaw
