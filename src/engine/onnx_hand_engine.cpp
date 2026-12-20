#include "engine/onnx_hand_engine.hpp"

#include "core/image_ops.hpp"

#include <onnxruntime_c_api.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>

namespace jaw {

namespace {

struct HandDmlApiPrefix {
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML)(OrtSessionOptions*, int);
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML1)(OrtSessionOptions*, void*, void*);
    OrtStatus*(ORT_API_CALL* CreateGPUAllocationFromD3DResource)(void*, void**);
    OrtStatus*(ORT_API_CALL* FreeGPUAllocation)(void*);
    OrtStatus*(ORT_API_CALL* GetD3D12ResourceFromAllocation)(OrtAllocator*, void*, void**);
    OrtStatus*(ORT_API_CALL* SessionOptionsAppendExecutionProvider_DML2)(OrtSessionOptions*, void*);
};

struct HandDmlDeviceOptions {
    int preference;
    uint32_t filter;
};

std::wstring utf8_to_wide_h(const std::string& s) {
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

bool file_exists_h(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

struct HandModelMeta {
    std::vector<std::string> input_names;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<std::string> output_names;
    std::vector<std::vector<int64_t>> output_shapes;
    bool input_is_nchw = false;
};

int64_t count_elems(const std::vector<int64_t>& shape) {
    int64_t total = 1;
    for (int64_t d : shape) {
        if (d <= 0) return -1;
        total *= d;
    }
    return total;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) o << ",";
        o << s[i];
    }
    o << "]";
    return o.str();
}

bool query_meta_h(const OrtApi* ort, OrtSession* sess, HandModelMeta& m, std::string& err) {
    OrtAllocator* alloc = nullptr;
    OrtStatus* st = ort->GetAllocatorWithDefaultOptions(&alloc);
    if (st) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }

    size_t in_n = 0, out_n = 0;
    if ((st = ort->SessionGetInputCount(sess, &in_n))) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
    for (size_t i = 0; i < in_n; ++i) {
        char* nm = nullptr;
        if ((st = ort->SessionGetInputName(sess, i, alloc, &nm))) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
        m.input_names.emplace_back(nm);
        (void)ort->AllocatorFree(alloc, nm);
        OrtTypeInfo* ti = nullptr;
        if ((st = ort->SessionGetInputTypeInfo(sess, i, &ti))) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
        const OrtTensorTypeAndShapeInfo* info = nullptr;
        if ((st = ort->CastTypeInfoToTensorInfo(ti, &info))) { ort->ReleaseTypeInfo(ti); err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
        size_t d = 0;
        (void)ort->GetDimensionsCount(info, &d);
        std::vector<int64_t> sh(d, 0);
        (void)ort->GetDimensions(info, sh.data(), d);
        m.input_shapes.push_back(sh);
        ort->ReleaseTypeInfo(ti);
    }
    if (!m.input_shapes.empty() && m.input_shapes[0].size() == 4) {
        m.input_is_nchw = (m.input_shapes[0][1] == 3);
    }

    if ((st = ort->SessionGetOutputCount(sess, &out_n))) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
    for (size_t i = 0; i < out_n; ++i) {
        char* nm = nullptr;
        if ((st = ort->SessionGetOutputName(sess, i, alloc, &nm))) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
        m.output_names.emplace_back(nm);
        (void)ort->AllocatorFree(alloc, nm);
        OrtTypeInfo* ti = nullptr;
        if ((st = ort->SessionGetOutputTypeInfo(sess, i, &ti))) { err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
        const OrtTensorTypeAndShapeInfo* info = nullptr;
        if ((st = ort->CastTypeInfoToTensorInfo(ti, &info))) { ort->ReleaseTypeInfo(ti); err = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return false; }
        size_t d = 0;
        (void)ort->GetDimensionsCount(info, &d);
        std::vector<int64_t> sh(d, 0);
        (void)ort->GetDimensions(info, sh.data(), d);
        m.output_shapes.push_back(sh);
        ort->ReleaseTypeInfo(ti);
    }
    return true;
}

std::vector<float> nchw_to_nhwc_h(const std::vector<float>& nchw, int h, int w) {
    std::vector<float> out(static_cast<size_t>(h * w * 3), 0.0f);
    const size_t plane = static_cast<size_t>(h * w);
    for (size_t i = 0; i < plane; ++i) {
        out[i * 3 + 0] = nchw[0 * plane + i];
        out[i * 3 + 1] = nchw[1 * plane + i];
        out[i * 3 + 2] = nchw[2 * plane + i];
    }
    return out;
}

std::vector<float> nhwc_to_nchw_h(const std::vector<float>& nhwc, int h, int w) {
    std::vector<float> out(static_cast<size_t>(3 * h * w), 0.0f);
    const size_t plane = static_cast<size_t>(h * w);
    for (size_t i = 0; i < plane; ++i) {
        out[0 * plane + i] = nhwc[i * 3 + 0];
        out[1 * plane + i] = nhwc[i * 3 + 1];
        out[2 * plane + i] = nhwc[i * 3 + 2];
    }
    return out;
}

bool try_dml_h(const OrtApi* ort, OrtSessionOptions* opts, std::string& ep_label) {
    const HandDmlApiPrefix* api = nullptr;
    OrtStatus* st = ort->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&api));
    if (!st && api) {
        if (OrtStatus* s1 = ort->SetSessionExecutionMode(opts, ORT_SEQUENTIAL)) ort->ReleaseStatus(s1);
        if (OrtStatus* s2 = ort->DisableMemPattern(opts)) ort->ReleaseStatus(s2);
        if (api->SessionOptionsAppendExecutionProvider_DML2) {
            HandDmlDeviceOptions dev{1, 1u};
            OrtStatus* s3 = api->SessionOptionsAppendExecutionProvider_DML2(opts, &dev);
            if (!s3) { ep_label = "DirectML (GPU HighPerformance)"; return true; }
            ort->ReleaseStatus(s3);
        }
        if (api->SessionOptionsAppendExecutionProvider_DML) {
            OrtStatus* s4 = api->SessionOptionsAppendExecutionProvider_DML(opts, 0);
            if (!s4) { ep_label = "DirectML (GPU 0)"; return true; }
            ort->ReleaseStatus(s4);
        }
    } else if (st) {
        ort->ReleaseStatus(st);
    }
    return false;
}

} // namespace

struct OnnxHandEngine::SessionState {
    const OrtApi* ort = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* mem = nullptr;
    OrtSession* palm_sess = nullptr;
    OrtSession* hand_sess = nullptr;
    HandModelMeta palm_meta;
    HandModelMeta hand_meta;

    ~SessionState() {
        if (!ort) return;
        if (hand_sess) ort->ReleaseSession(hand_sess);
        if (palm_sess) ort->ReleaseSession(palm_sess);
        if (mem) ort->ReleaseMemoryInfo(mem);
        if (env) ort->ReleaseEnv(env);
    }
};

OnnxHandEngine::OnnxHandEngine() : anchors_(generate_palm_anchors()) {}

OnnxHandEngine::~OnnxHandEngine() {
    delete state_;
    state_ = nullptr;
}

bool OnnxHandEngine::initialize(
    const std::string& palm_model_path,
    const std::string& hand_model_path,
    bool prefer_gpu_directml) {
    ready_ = false;
    last_error_.clear();
    model_summary_.clear();
    if (!file_exists_h(palm_model_path)) {
        last_error_ = "Missing palm model: " + palm_model_path;
        return false;
    }
    if (!file_exists_h(hand_model_path)) {
        last_error_ = "Missing hand model: " + hand_model_path;
        return false;
    }

    delete state_;
    state_ = new SessionState();
    state_->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!state_->ort) {
        last_error_ = "Failed to get ONNX Runtime C API.";
        return false;
    }
    const OrtApi* ort = state_->ort;
    if (OrtStatus* s = ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "JAWHand", &state_->env)) {
        last_error_ = ort->GetErrorMessage(s); ort->ReleaseStatus(s); return false;
    }
    if (OrtStatus* s = ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &state_->mem)) {
        last_error_ = ort->GetErrorMessage(s); ort->ReleaseStatus(s); return false;
    }

    auto make_sess = [&](const std::string& path, bool dml, std::string& ep, OrtSession** out, std::string& err) -> bool {
        OrtSessionOptions* opts = nullptr;
        OrtStatus* s = ort->CreateSessionOptions(&opts);
        if (s) { err = ort->GetErrorMessage(s); ort->ReleaseStatus(s); return false; }
        if (OrtStatus* s2 = ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL)) ort->ReleaseStatus(s2);
        if (OrtStatus* s3 = ort->SetIntraOpNumThreads(opts, 4)) ort->ReleaseStatus(s3);
        ep = "CPU";
        if (dml && !try_dml_h(ort, opts, ep)) ep = "CPU (DirectML unavailable)";
        const std::wstring wp = utf8_to_wide_h(path);
        s = ort->CreateSession(state_->env, wp.c_str(), opts, out);
        ort->ReleaseSessionOptions(opts);
        if (s) { err = ort->GetErrorMessage(s); ort->ReleaseStatus(s); return false; }
        return true;
    };

    std::string ep, err;
    bool ok = make_sess(palm_model_path, prefer_gpu_directml, ep, &state_->palm_sess, err) &&
              make_sess(hand_model_path, prefer_gpu_directml, ep, &state_->hand_sess, err);
    if (!ok && prefer_gpu_directml) {
        if (state_->palm_sess) { ort->ReleaseSession(state_->palm_sess); state_->palm_sess = nullptr; }
        if (state_->hand_sess) { ort->ReleaseSession(state_->hand_sess); state_->hand_sess = nullptr; }
        err.clear();
        ok = make_sess(palm_model_path, false, ep, &state_->palm_sess, err) &&
             make_sess(hand_model_path, false, ep, &state_->hand_sess, err);
        if (ok) ep = "CPU (DirectML fallback)";
    }
    if (!ok) {
        last_error_ = "Failed to load hand models: " + err;
        return false;
    }

    if (!query_meta_h(ort, state_->palm_sess, state_->palm_meta, err) ||
        !query_meta_h(ort, state_->hand_sess, state_->hand_meta, err)) {
        last_error_ = "Failed to inspect hand model metadata: " + err;
        return false;
    }

    std::ostringstream oss;
    oss << "EP=" << ep << " | Palm in=" << state_->palm_meta.input_names[0]
        << shape_str(state_->palm_meta.input_shapes[0]) << " out=";
    for (size_t i = 0; i < state_->palm_meta.output_names.size(); ++i) {
        if (i) oss << ",";
        oss << state_->palm_meta.output_names[i] << shape_str(state_->palm_meta.output_shapes[i]);
    }
    oss << " | Hand in=" << state_->hand_meta.input_names[0]
        << shape_str(state_->hand_meta.input_shapes[0]) << " out=";
    for (size_t i = 0; i < state_->hand_meta.output_names.size(); ++i) {
        if (i) oss << ",";
        oss << state_->hand_meta.output_names[i] << shape_str(state_->hand_meta.output_shapes[i]);
    }
    model_summary_ = oss.str();
    ep_name_ = ep;
    ready_ = true;
    return true;
}

std::vector<PalmDetection> OnnxHandEngine::run_palm_detector(
    const uint8_t* rgb24,
    int width,
    int height,
    float& out_ms) {
    out_ms = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();

    const LetterboxResult lb = letterbox_rgb_nchw_normalized(rgb24, width, height, 192, 192, false);
    std::vector<float> buf;
    std::vector<int64_t> shape;
    if (state_->palm_meta.input_is_nchw) {
        buf = lb.data;
        shape = {1, 3, 192, 192};
    } else {
        buf = nchw_to_nhwc_h(lb.data, 192, 192);
        shape = {1, 192, 192, 3};
    }

    const OrtApi* ort = state_->ort;
    OrtValue* in_t = nullptr;
    OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(
        state_->mem, buf.data(), buf.size() * sizeof(float),
        shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t);
    if (st) { last_error_ = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return {}; }

    std::vector<const char*> in_n, out_n;
    for (const auto& s : state_->palm_meta.input_names) in_n.push_back(s.c_str());
    for (const auto& s : state_->palm_meta.output_names) out_n.push_back(s.c_str());
    std::vector<OrtValue*> outs(out_n.size(), nullptr);
    st = ort->Run(state_->palm_sess, nullptr, in_n.data(), &in_t, 1, out_n.data(), out_n.size(), outs.data());
    ort->ReleaseValue(in_t);

    out_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        for (auto* v : outs) if (v) ort->ReleaseValue(v);
        return {};
    }

    const float* regs = nullptr;
    const float* scores = nullptr;
    for (size_t i = 0; i < outs.size(); ++i) {
        if (!outs[i]) continue;
        float* ptr = nullptr;
        if (OrtStatus* s2 = ort->GetTensorMutableData(outs[i], reinterpret_cast<void**>(&ptr))) {
            ort->ReleaseStatus(s2); continue;
        }
        const int64_t cnt = count_elems(state_->palm_meta.output_shapes[i]);
        if (cnt == 2016 * 18) regs = ptr;
        else if (cnt == 2016) scores = ptr;
    }

    std::vector<PalmDetection> dets;
    if (regs && scores) {
        dets = decode_palm_detections(regs, scores, 2016, width, height, lb.pad_x, lb.pad_y, 0.50f, 0.30f, anchors_);
    }
    for (auto* v : outs) if (v) ort->ReleaseValue(v);
    return dets;
}

HandPoseEstimate OnnxHandEngine::run_hand_estimator(
    const uint8_t* rgb24,
    int width,
    int height,
    const PoseRoi& roi,
    float& out_ms) {
    out_ms = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> nhwc = warp_affine_crop_rgb_nhwc(
        rgb24, width, height, roi.cx, roi.cy, roi.size_px, roi.angle_rad, 224, 224);
    if (nhwc.empty()) return {};

    std::vector<float> buf;
    std::vector<int64_t> shape;
    if (state_->hand_meta.input_is_nchw) {
        buf = nhwc_to_nchw_h(nhwc, 224, 224);
        shape = {1, 3, 224, 224};
    } else {
        buf = std::move(nhwc);
        shape = {1, 224, 224, 3};
    }

    const OrtApi* ort = state_->ort;
    OrtValue* in_t = nullptr;
    OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(
        state_->mem, buf.data(), buf.size() * sizeof(float),
        shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_t);
    if (st) { last_error_ = ort->GetErrorMessage(st); ort->ReleaseStatus(st); return {}; }

    std::vector<const char*> in_n, out_n;
    for (const auto& s : state_->hand_meta.input_names) in_n.push_back(s.c_str());
    for (const auto& s : state_->hand_meta.output_names) out_n.push_back(s.c_str());
    std::vector<OrtValue*> outs(out_n.size(), nullptr);
    st = ort->Run(state_->hand_sess, nullptr, in_n.data(), &in_t, 1, out_n.data(), out_n.size(), outs.data());
    ort->ReleaseValue(in_t);

    out_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (st) {
        last_error_ = ort->GetErrorMessage(st);
        ort->ReleaseStatus(st);
        for (auto* v : outs) if (v) ort->ReleaseValue(v);
        return {};
    }

    // opencv_zoo mp_handpose.py order: [landmarks(63), conf(1), handedness(1), world(63)]
    const float* lm63 = nullptr;
    const float* world63 = nullptr;
    const float* conf_p = nullptr;
    const float* hand_p = nullptr;
    int idx63 = 0;
    int idx1 = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        if (!outs[i]) continue;
        float* ptr = nullptr;
        if (OrtStatus* s2 = ort->GetTensorMutableData(outs[i], reinterpret_cast<void**>(&ptr))) {
            ort->ReleaseStatus(s2); continue;
        }
        const int64_t cnt = count_elems(state_->hand_meta.output_shapes[i]);
        if (cnt == 63) {
            if (idx63 == 0) lm63 = ptr;
            else world63 = ptr;
            ++idx63;
        } else if (cnt == 1) {
            if (idx1 == 0) conf_p = ptr;
            else hand_p = ptr;
            ++idx1;
        }
    }

    HandPoseEstimate est;
    if (lm63 && world63 && conf_p && hand_p) {
        est = decode_hand_landmarks(lm63, conf_p[0], hand_p[0], world63, roi, 0.55f);
    }
    for (auto* v : outs) if (v) ort->ReleaseValue(v);
    return est;
}

void OnnxHandEngine::probe_models(const uint8_t* rgb24, int width, int height, HandInferStats& out_stats) {
    if (!ready_ || !rgb24) return;
    (void)run_palm_detector(rgb24, width, height, out_stats.detect_ms);
    (void)run_hand_estimator(rgb24, width, height, PoseRoi{width * 0.5f, height * 0.5f, 224.0f, 0.0f}, out_stats.hand_ms);
}

std::array<HandPoseEstimate, 2> OnnxHandEngine::infer(
    const uint8_t* rgb24,
    int width,
    int height,
    HandInferStats* out_stats) {
    std::array<HandPoseEstimate, 2> result{};
    HandInferStats stats{};
    if (!ready_ || !rgb24 || width <= 0 || height <= 0) {
        if (out_stats) *out_stats = stats;
        return result;
    }

    const auto palms = run_palm_detector(rgb24, width, height, stats.detect_ms);
    for (const auto& palm : palms) {
        float hms = 0.0f;
        HandPoseEstimate h = run_hand_estimator(rgb24, width, height, hand_roi_from_palm(palm), hms);
        stats.hand_ms += hms;
        if (!h.valid) continue;
        const size_t slot = h.is_right ? 1u : 0u;
        if (!result[slot].valid || h.confidence > result[slot].confidence) {
            result[slot] = h;
        }
    }

    for (size_t i = 0; i < 2; ++i) {
        grab_detectors_[i].update(result[i]);
        if (result[i].valid) ++stats.hands_found;
    }
    if (out_stats) *out_stats = stats;
    return result;
}

} // namespace jaw
