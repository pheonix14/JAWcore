#include "engine/onnx_pose_engine.hpp"

#include "core/image_ops.hpp"
#include "core/logger.hpp"

#include <onnxruntime_c_api.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace jaw {

namespace {

// Minimal C ABI prefix matching OrtDmlApi in dml_provider_factory.h without requiring DirectML.h.
struct JawOrtDmlApiPrefix {
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML)(OrtSessionOptions* options, int device_id);
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML1)(OrtSessionOptions*, void*, void*);
    OrtStatus*(ORT_API_CALL* CreateGPUAllocationFromD3DResource)(void*, void**);
    OrtStatus*(ORT_API_CALL* FreeGPUAllocation)(void*);
    OrtStatus*(ORT_API_CALL* GetD3D12ResourceFromAllocation)(OrtAllocator*, void*, void**);
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML2)(OrtSessionOptions* options, void* device_opts);
};

struct JawDmlDeviceOptions {
    int preference; // 1 = HighPerformance
    uint32_t filter; // 1 = Gpu
};

std::wstring utf8_to_wide(const std::string& s) {
#ifdef _WIN32
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
#else
    return std::wstring(s.begin(), s.end());
#endif
}

bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

struct ModelMeta {
    std::vector<std::string> input_names;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<std::string> output_names;
    std::vector<std::vector<int64_t>> output_shapes;
    bool input_is_nchw = false;
};

std::string format_shape(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ",";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

int64_t elem_count(const std::vector<int64_t>& shape) {
    int64_t total = 1;
    for (int64_t d : shape) {
        if (d <= 0) return -1;
        total *= d;
    }
    return total;
}

bool query_model_meta(const OrtApi* ort, OrtSession* session, ModelMeta& meta, std::string& err) {
    OrtAllocator* alloc = nullptr;
    OrtStatus* st = ort->GetAllocatorWithDefaultOptions(&alloc);
    if (st) {
        err = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }

    size_t in_count = 0;
    st = ort->SessionGetInputCount(session, &in_count);
    if (st) {
        err = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }

    meta.input_names.clear();
    meta.input_shapes.clear();
    for (size_t i = 0; i < in_count; ++i) {
        char* name = nullptr;
        st = ort->SessionGetInputName(session, i, alloc, &name);
        if (st) {
            err = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        meta.input_names.emplace_back(name);
        (void)ort->AllocatorFree(alloc, name);

        OrtTypeInfo* ti = nullptr;
        st = ort->SessionGetInputTypeInfo(session, i, &ti);
        if (st) {
            err = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        const OrtTensorTypeAndShapeInfo* info = nullptr;
        st = ort->CastTypeInfoToTensorInfo(ti, &info);
        if (st) {
            ort->ReleaseTypeInfo(ti);
            err = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        size_t dims = 0;
        (void)ort->GetDimensionsCount(info, &dims);
        std::vector<int64_t> shape(dims, 0);
        (void)ort->GetDimensions(info, shape.data(), dims);
        meta.input_shapes.push_back(shape);
        ort->ReleaseTypeInfo(ti);
    }

    if (!meta.input_shapes.empty() && meta.input_shapes[0].size() == 4) {
        meta.input_is_nchw = (meta.input_shapes[0][1] == 3);
    }

    size_t out_count = 0;
    st = ort->SessionGetOutputCount(session, &out_count);
    if (st) {
        err = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }
    meta.output_names.clear();
    meta.output_shapes.clear();
    for (size_t i = 0; i < out_count; ++i) {
        char* name = nullptr;
        st = ort->SessionGetOutputName(session, i, alloc, &name);
        if (st) {
            err = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        meta.output_names.emplace_back(name);
        (void)ort->AllocatorFree(alloc, name);

        OrtTypeInfo* ti = nullptr;
        st = ort->SessionGetOutputTypeInfo(session, i, &ti);
        if (st) {
            err = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        const OrtTensorTypeAndShapeInfo* info = nullptr;
        st = ort->CastTypeInfoToTensorInfo(ti, &info);
        if (st) {
            ort->ReleaseTypeInfo(ti);
            err = ort->GetErrorMessage(st);
            ort->ReleaseStatus(st);
            return false;
        }
        size_t dims = 0;
        (void)ort->GetDimensionsCount(info, &dims);
        std::vector<int64_t> shape(dims, 0);
        (void)ort->GetDimensions(info, shape.data(), dims);
        meta.output_shapes.push_back(shape);
        ort->ReleaseTypeInfo(ti);
    }
    return true;
}

std::vector<float> nchw_to_nhwc(const std::vector<float>& nchw, int h, int w) {
    std::vector<float> nhwc(static_cast<size_t>(h * w * 3), 0.0f);
    const size_t plane = static_cast<size_t>(h * w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y * w + x);
            nhwc[idx * 3 + 0] = nchw[0 * plane + idx];
            nhwc[idx * 3 + 1] = nchw[1 * plane + idx];
            nhwc[idx * 3 + 2] = nchw[2 * plane + idx];
        }
    }
    return nhwc;
}

std::vector<float> nhwc_to_nchw(const std::vector<float>& nhwc, int h, int w) {
    std::vector<float> nchw(static_cast<size_t>(3 * h * w), 0.0f);
    const size_t plane = static_cast<size_t>(h * w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y * w + x);
            nchw[0 * plane + idx] = nhwc[idx * 3 + 0];
            nchw[1 * plane + idx] = nhwc[idx * 3 + 1];
            nchw[2 * plane + idx] = nhwc[idx * 3 + 2];
        }
    }
    return nchw;
}

bool try_enable_dml(const OrtApi* ort, OrtSessionOptions* opts, std::string& ep_label) {
    const JawOrtDmlApiPrefix* dml_api = nullptr;
    OrtStatus* st = ort->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dml_api));
    if (!st && dml_api) {
        OrtStatus* sm = ort->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
        if (sm) ort->ReleaseStatus(sm);
        OrtStatus* mp = ort->DisableMemPattern(opts);
        if (mp) ort->ReleaseStatus(mp);

        if (dml_api->SessionOptionsAppendExecutionProvider_DML2) {
            JawDmlDeviceOptions dev_opts{1, 1u}; // HighPerformance, Gpu
            OrtStatus* st2 = dml_api->SessionOptionsAppendExecutionProvider_DML2(opts, &dev_opts);
            if (!st2) {
                ep_label = "DirectML (GPU HighPerformance)";
                return true;
            }
            ort->ReleaseStatus(st2);
        }
        if (dml_api->SessionOptionsAppendExecutionProvider_DML) {
            OrtStatus* st3 = dml_api->SessionOptionsAppendExecutionProvider_DML(opts, 0);
            if (!st3) {
                ep_label = "DirectML (GPU 0)";
                return true;
            }
            ort->ReleaseStatus(st3);
        }
    } else if (st) {
        ort->ReleaseStatus(st);
    }

#ifdef _WIN32
    HMODULE mod = GetModuleHandleW(L"onnxruntime.dll");
    if (mod) {
        using FnAppendDml = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
        auto fn = reinterpret_cast<FnAppendDml>(
            GetProcAddress(mod, "OrtSessionOptionsAppendExecutionProvider_DML"));
        if (fn) {
            OrtStatus* st4 = fn(opts, 0);
            if (!st4) {
                ep_label = "DirectML (GPU 0 legacy)";
                return true;
            }
            ort->ReleaseStatus(st4);
        }
    }
#endif
    return false;
}

} // namespace

struct OnnxPoseEngine::SessionState {
    const OrtApi* ort = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* cpu_mem = nullptr;
    OrtSession* person_session = nullptr;
    OrtSession* pose_session = nullptr;
    ModelMeta person_meta;
    ModelMeta pose_meta;

    ~SessionState() {
        if (!ort) return;
        if (pose_session) ort->ReleaseSession(pose_session);
        if (person_session) ort->ReleaseSession(person_session);
        if (cpu_mem) ort->ReleaseMemoryInfo(cpu_mem);
        if (env) ort->ReleaseEnv(env);
    }
};

OnnxPoseEngine::OnnxPoseEngine() : anchors_(generate_blazepose_anchors()) {}

OnnxPoseEngine::~OnnxPoseEngine() {
    delete state_;
    state_ = nullptr;
}

void OnnxPoseEngine::reset_tracking() {
    stabilizer_.reset();
    frames_since_detect_ = 0;
}

bool OnnxPoseEngine::initialize(
    const std::string& person_model_path,
    const std::string& pose_model_path,
    bool prefer_gpu_directml) {
    ready_ = false;
    last_error_.clear();
    model_summary_.clear();
    reset_tracking();

    if (!file_exists(person_model_path)) {
        last_error_ = "Missing person model: " + person_model_path + " (run scripts/setup.ps1)";
        return false;
    }
    if (!file_exists(pose_model_path)) {
        last_error_ = "Missing pose model: " + pose_model_path + " (run scripts/setup.ps1)";
        return false;
    }

    delete state_;
    state_ = new SessionState();
    state_->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!state_->ort) {
        last_error_ = "Failed to initialize ONNX Runtime C API (version mismatch).";
        return false;
    }
    const OrtApi* ort = state_->ort;

    OrtStatus* st = ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "JAW", &state_->env);
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }

    st = ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &state_->cpu_mem);
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }

    auto create_session = [&](const std::string& path, bool use_dml, std::string& out_ep, OrtSession** out_sess, std::string& err) -> bool {
        OrtSessionOptions* opts = nullptr;
        OrtStatus* s = ort->CreateSessionOptions(&opts);
        if (s) {
            err = ort->GetErrorMessage(s);
            ort->ReleaseStatus(s);
            return false;
        }
        s = ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        if (s) ort->ReleaseStatus(s);
        s = ort->SetIntraOpNumThreads(opts, 4);
        if (s) ort->ReleaseStatus(s);

        out_ep = "CPU";
        if (use_dml) {
            if (!try_enable_dml(ort, opts, out_ep)) {
                out_ep = "CPU (DirectML unavailable)";
            }
        }

        const std::wstring wpath = utf8_to_wide(path);
        s = ort->CreateSession(state_->env, wpath.c_str(), opts, out_sess);
        ort->ReleaseSessionOptions(opts);
        if (s) {
            err = ort->GetErrorMessage(s);
            ort->ReleaseStatus(s);
            return false;
        }
        return true;
    };

    std::string ep_used;
    std::string err;
    bool ok = create_session(person_model_path, prefer_gpu_directml, ep_used, &state_->person_session, err);
    if (ok) {
        ok = create_session(pose_model_path, prefer_gpu_directml, ep_used, &state_->pose_session, err);
    }

    if (!ok && prefer_gpu_directml) {
        // Retry both on CPU cleanly if DirectML session creation failed on this driver/model.
        if (state_->person_session) {
            ort->ReleaseSession(state_->person_session);
            state_->person_session = nullptr;
        }
        if (state_->pose_session) {
            ort->ReleaseSession(state_->pose_session);
            state_->pose_session = nullptr;
        }
        err.clear();
        ok = create_session(person_model_path, false, ep_used, &state_->person_session, err) &&
             create_session(pose_model_path, false, ep_used, &state_->pose_session, err);
        if (ok) {
            ep_used = "CPU (DirectML fallback)";
        }
    }

    if (!ok) {
        last_error_ = "Failed to load ONNX models: " + err;
        return false;
    }

    if (!query_model_meta(ort, state_->person_session, state_->person_meta, err) ||
        !query_model_meta(ort, state_->pose_session, state_->pose_meta, err)) {
        last_error_ = "Failed to inspect ONNX model metadata: " + err;
        return false;
    }

    std::ostringstream oss;
    oss << "EP=" << ep_used << " | Person in=";
    if (!state_->person_meta.input_names.empty()) {
        oss << state_->person_meta.input_names[0] << format_shape(state_->person_meta.input_shapes[0]);
    }
    oss << " out=";
    for (size_t i = 0; i < state_->person_meta.output_names.size(); ++i) {
        if (i > 0) oss << ",";
        oss << state_->person_meta.output_names[i] << format_shape(state_->person_meta.output_shapes[i]);
    }
    oss << " | Pose in=";
    if (!state_->pose_meta.input_names.empty()) {
        oss << state_->pose_meta.input_names[0] << format_shape(state_->pose_meta.input_shapes[0]);
    }
    oss << " out=";
    for (size_t i = 0; i < state_->pose_meta.output_names.size(); ++i) {
        if (i > 0) oss << ",";
        oss << state_->pose_meta.output_names[i] << format_shape(state_->pose_meta.output_shapes[i]);
    }
    model_summary_ = oss.str();
    ep_name_ = ep_used;
    ready_ = true;
    return true;
}

bool OnnxPoseEngine::run_person_detector(
    const uint8_t* rgb24,
    int width,
    int height,
    PersonDetection& out_best,
    float& out_ms) {
    out_ms = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();

    const LetterboxResult lb = letterbox_rgb_nchw_normalized(rgb24, width, height, 224, 224, true);
    std::vector<float> input_buf;
    std::vector<int64_t> input_shape;
    if (state_->person_meta.input_is_nchw) {
        input_buf = lb.data;
        input_shape = {1, 3, 224, 224};
    } else {
        input_buf = nchw_to_nhwc(lb.data, 224, 224);
        input_shape = {1, 224, 224, 3};
    }

    const OrtApi* ort = state_->ort;
    OrtValue* in_tensor = nullptr;
    OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(
        state_->cpu_mem,
        input_buf.data(),
        input_buf.size() * sizeof(float),
        input_shape.data(),
        input_shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor);
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return false;
    }

    std::vector<const char*> in_names;
    for (const auto& n : state_->person_meta.input_names) in_names.push_back(n.c_str());
    std::vector<const char*> out_names;
    for (const auto& n : state_->person_meta.output_names) out_names.push_back(n.c_str());
    std::vector<OrtValue*> outs(out_names.size(), nullptr);

    st = ort->Run(
        state_->person_session,
        nullptr,
        in_names.data(),
        &in_tensor,
        1,
        out_names.data(),
        out_names.size(),
        outs.data());
    ort->ReleaseValue(in_tensor);

    const auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        for (auto* v : outs) {
            if (v) ort->ReleaseValue(v);
        }
        return false;
    }

    const float* regressors = nullptr;
    const float* scores = nullptr;
    for (size_t i = 0; i < outs.size(); ++i) {
        if (!outs[i]) continue;
        float* ptr = nullptr;
        if (OrtStatus* s2 = ort->GetTensorMutableData(outs[i], reinterpret_cast<void**>(&ptr))) {
            ort->ReleaseStatus(s2);
            continue;
        }
        const int64_t count = elem_count(state_->person_meta.output_shapes[i]);
        if (count == 2254 * 12) {
            regressors = ptr;
        } else if (count == 2254) {
            scores = ptr;
        }
    }

    bool found = false;
    if (regressors && scores) {
        auto dets = decode_person_detections(
            regressors, scores, 2254, width, height, lb.pad_x, lb.pad_y, 0.40f, 0.3f, anchors_);
        if (!dets.empty()) {
            out_best = dets[0];
            found = true;
        }
    }

    for (auto* v : outs) {
        if (v) ort->ReleaseValue(v);
    }
    return found;
}

PoseEstimate OnnxPoseEngine::run_pose_estimator(
    const uint8_t* rgb24,
    int width,
    int height,
    const PoseRoi& roi,
    float& out_ms) {
    out_ms = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> nhwc = warp_affine_crop_rgb_nhwc(
        rgb24, width, height, roi.cx, roi.cy, roi.size_px, roi.angle_rad, 256, 256);
    if (nhwc.empty()) return {};

    std::vector<float> input_buf;
    std::vector<int64_t> input_shape;
    if (state_->pose_meta.input_is_nchw) {
        input_buf = nhwc_to_nchw(nhwc, 256, 256);
        input_shape = {1, 3, 256, 256};
    } else {
        input_buf = std::move(nhwc);
        input_shape = {1, 256, 256, 3};
    }

    const OrtApi* ort = state_->ort;
    OrtValue* in_tensor = nullptr;
    OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(
        state_->cpu_mem,
        input_buf.data(),
        input_buf.size() * sizeof(float),
        input_shape.data(),
        input_shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &in_tensor);
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        return {};
    }

    std::vector<const char*> in_names;
    for (const auto& n : state_->pose_meta.input_names) in_names.push_back(n.c_str());
    std::vector<const char*> out_names;
    for (const auto& n : state_->pose_meta.output_names) out_names.push_back(n.c_str());
    std::vector<OrtValue*> outs(out_names.size(), nullptr);

    st = ort->Run(
        state_->pose_session,
        nullptr,
        in_names.data(),
        &in_tensor,
        1,
        out_names.data(),
        out_names.size(),
        outs.data());
    ort->ReleaseValue(in_tensor);

    const auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        for (auto* v : outs) {
            if (v) ort->ReleaseValue(v);
        }
        return {};
    }

    const float* raw_lm = nullptr;
    const float* raw_world = nullptr;
    const float* raw_conf_ptr = nullptr;
    for (size_t i = 0; i < outs.size(); ++i) {
        if (!outs[i]) continue;
        float* ptr = nullptr;
        if (OrtStatus* s2 = ort->GetTensorMutableData(outs[i], reinterpret_cast<void**>(&ptr))) {
            ort->ReleaseStatus(s2);
            continue;
        }
        const int64_t count = elem_count(state_->pose_meta.output_shapes[i]);
        if (count == 195) {
            raw_lm = ptr;
        } else if (count == 117) {
            raw_world = ptr;
        } else if (count == 1) {
            raw_conf_ptr = ptr;
        }
    }

    PoseEstimate est;
    if (raw_lm && raw_world && raw_conf_ptr) {
        // Use hysteresis floor so TrackingStabilizer decides acquire vs maintain cleanly.
        est = decode_pose_landmarks(raw_lm, raw_conf_ptr[0], raw_world, roi, width, height, 0.05f);
    }

    for (auto* v : outs) {
        if (v) ort->ReleaseValue(v);
    }
    return est;
}

PoseEstimate OnnxPoseEngine::probe_pose_roi(
    const uint8_t* rgb24,
    int width,
    int height,
    const PoseRoi& roi,
    float& out_ms) {
    if (!ready_ || !rgb24 || width <= 0 || height <= 0) {
        out_ms = 0.0f;
        return {};
    }
    return run_pose_estimator(rgb24, width, height, roi, out_ms);
}

PoseEstimate OnnxPoseEngine::infer(
    const uint8_t* rgb24,
    int width,
    int height,
    InferenceStats* out_stats) {
    InferenceStats stats{};
    if (!ready_ || !rgb24 || width <= 0 || height <= 0) {
        if (out_stats) *out_stats = stats;
        return {};
    }

    const float needed_conf = stabilizer_.active_conf_threshold();
    PoseRoi roi{};
    bool need_detect = !stabilizer_.has_roi() || frames_since_detect_ > 600;

    if (need_detect) {
        PersonDetection best{};
        stats.used_detector = true;
        if (run_person_detector(rgb24, width, height, best, stats.detect_ms)) {
            stats.det_score = best.score;
            roi = roi_from_person(best, 1.25f);
            // Reject implausibly tiny false-positive boxes on close-up webcams
            if (roi.size_px < static_cast<float>(height) * 0.40f && !stabilizer_.has_roi()) {
                stats.used_center_fallback = true;
                roi = {static_cast<float>(width) * 0.5f,
                       static_cast<float>(height) * 0.5f,
                       static_cast<float>(std::max(width, height)) * 1.05f,
                       0.0f};
            }
            stabilizer_.seed_roi(roi, width, height);
            roi = stabilizer_.current_roi();
            frames_since_detect_ = 0;
        } else if (stabilizer_.has_roi()) {
            // Keep existing ROI if detector missed during periodic refresh
            roi = stabilizer_.current_roi();
            frames_since_detect_ = 0;
        } else {
            // Fallback for close-up laptop webcams where person detector misses upper body
            stats.used_center_fallback = true;
            roi = {static_cast<float>(width) * 0.5f,
                   static_cast<float>(height) * 0.5f,
                   static_cast<float>(std::max(width, height)) * 1.05f,
                   0.0f};
        }
    } else {
        roi = stabilizer_.current_roi();
        ++frames_since_detect_;
    }

    stats.roi = roi;
    PoseEstimate raw = run_pose_estimator(rgb24, width, height, roi, stats.pose_ms);
    stats.raw_pose_conf = raw.confidence;

    // If tracking ROI produced low confidence and we didn't just run the detector, try re-detecting once
    if ((!raw.valid || raw.confidence < needed_conf) && !stats.used_detector) {
        PersonDetection best{};
        stats.used_detector = true;
        PoseRoi retry_roi{};
        bool have_retry = false;
        if (run_person_detector(rgb24, width, height, best, stats.detect_ms)) {
            stats.det_score = best.score;
            const PoseRoi det_roi = roi_from_person(best, 1.25f);
            if (det_roi.size_px >= static_cast<float>(height) * 0.40f) {
                retry_roi = det_roi;
                have_retry = true;
            }
        }
        if (!have_retry) {
            stats.used_center_fallback = true;
            retry_roi = {static_cast<float>(width) * 0.5f,
                         static_cast<float>(height) * 0.5f,
                         static_cast<float>(std::max(width, height)) * 1.0f,
                         0.0f};
        }
        float retry_ms = 0.0f;
        PoseEstimate retry = run_pose_estimator(rgb24, width, height, retry_roi, retry_ms);
        stats.pose_ms += retry_ms;
        if (retry.valid && retry.confidence >= needed_conf && retry.confidence > raw.confidence + 0.15f) {
            raw = retry;
            stats.raw_pose_conf = retry.confidence;
            stats.roi = retry_roi;
            stabilizer_.seed_roi(retry_roi, width, height);
            frames_since_detect_ = 0;
        }
    }

    PoseEstimate stable = stabilizer_.update(raw, width, height, &stats.track_status);
    if (out_stats) *out_stats = stats;
    return stable;
}

} // namespace jaw
