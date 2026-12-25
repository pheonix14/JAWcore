#include "app/renderer_gdi.hpp"
#include "core/logger.hpp"
#include "engine/camera_mf.hpp"
#include "engine/onnx_hand_engine.hpp"
#include "engine/onnx_pose_engine.hpp"
#include "engine/onnx_rtmo_engine.hpp"
#include "engine/tracking_pipeline.hpp"

#include <commctrl.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kSidePanelWidth = 356;
constexpr int kTimerId = 1;
constexpr int kIdCamCombo = 101;
constexpr int kIdBtnStart = 102;
constexpr int kIdBtnCalib = 103;
constexpr int kIdChkMirror = 104;
constexpr int kIdChkJson = 105;
constexpr int kIdEditHost = 106;
constexpr int kIdEditPort = 107;
constexpr int kIdBtnApply = 108;
constexpr int kIdBtnOpenLog = 109;
constexpr int kIdBtnClearLog = 110;
constexpr int kIdLogBox = 111;
constexpr int kIdHandCombo = 112;
constexpr int kIdChkMic = 113;
constexpr int kIdChkDepth = 114;
constexpr int kIdBtnJawsTest = 115;
constexpr int kIdChkRunEnter = 116;
constexpr int kIdBtnRingDec = 117;
constexpr int kIdBtnRingInc = 118;
constexpr int kIdBtnScanRoom = 119;
constexpr int kIdChkHideCam = 120;
constexpr int kIdOregionCombo = 121;

struct AppState {
    jaw::TrackingPipeline pipeline;
    jaw::RendererGDI renderer;
    std::vector<jaw::CameraInfo> cameras;
    std::string exe_dir;
    std::string log_file_path;
    uint64_t last_log_version = 0;
    bool last_btn_running = false;
    std::chrono::steady_clock::time_point last_paint_tp = std::chrono::steady_clock::now();

    HWND hwnd_cam = nullptr;
    HWND hwnd_hand = nullptr;
    HWND hwnd_start = nullptr;
    HWND hwnd_calib = nullptr;
    HWND hwnd_ring_dec = nullptr;
    HWND hwnd_ring_lbl = nullptr;
    HWND hwnd_ring_inc = nullptr;
    HWND hwnd_scan_room = nullptr;
    HWND hwnd_mirror = nullptr;
    HWND hwnd_mic = nullptr;
    HWND hwnd_depth = nullptr;
    HWND hwnd_json = nullptr;
    HWND hwnd_hide_cam = nullptr;
    HWND hwnd_run_enter = nullptr;
    HWND hwnd_oregion = nullptr;
    HWND hwnd_host = nullptr;
    HWND hwnd_port = nullptr;
    HWND hwnd_apply = nullptr;
    HWND hwnd_jaws_test = nullptr;
    HWND hwnd_lbl_cam = nullptr;
    HWND hwnd_lbl_hand = nullptr;
    HWND hwnd_lbl_udp = nullptr;
    HWND hwnd_lbl_log = nullptr;
    HWND hwnd_btn_open_log = nullptr;
    HWND hwnd_btn_clear_log = nullptr;
    HWND hwnd_log_box = nullptr;
    HFONT ui_font = nullptr;
    HFONT mono_font = nullptr;
};

AppState* g_app = nullptr;

std::string get_exe_dir() {
    wchar_t buf[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring path(buf, n);
    const size_t pos = path.find_last_of(L"\\/");
    if (pos != std::wstring::npos) {
        path = path.substr(0, pos);
    }
    const int utf8_len = WideCharToMultiByte(CP_UTF8, 0, path.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (utf8_len <= 1) return ".";
    std::string out(static_cast<size_t>(utf8_len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, path.c_str(), -1, out.data(), utf8_len, nullptr, nullptr);
    return out;
}

bool file_exists_a(const std::string& p) {
    const DWORD attr = GetFileAttributesA(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::string resolve_model_path(const std::string& exe_dir, const std::string& filename) {
    const std::vector<std::string> candidates = {
        exe_dir + "\\models\\" + filename,
        exe_dir + "\\..\\models\\" + filename,
        exe_dir + "\\..\\..\\models\\" + filename,
        "models\\" + filename
    };
    for (const auto& c : candidates) {
        if (file_exists_a(c)) return c;
    }
    return candidates[0];
}

std::string get_window_text_utf8(HWND hwnd) {
    wchar_t buf[256]{};
    GetWindowTextW(hwnd, buf, 255);
    const int n = WideCharToMultiByte(CP_UTF8, 0, buf, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, buf, -1, out.data(), n, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

void refresh_log_box() {
    if (!g_app || !g_app->hwnd_log_box) return;
    const uint64_t ver = jaw::Logger::instance().version();
    if (ver == g_app->last_log_version) return;
    g_app->last_log_version = ver;

    const auto lines = jaw::Logger::instance().recent_lines(80);
    std::string joined;
    for (const auto& l : lines) {
        joined += l;
        joined += "\r\n";
    }
    const std::wstring w = utf8_to_wide(joined);
    SetWindowTextW(g_app->hwnd_log_box, w.c_str());
    const int len = static_cast<int>(w.size());
    SendMessageW(g_app->hwnd_log_box, EM_SETSEL, len, len);
    SendMessageW(g_app->hwnd_log_box, EM_SCROLLCARET, 0, 0);
}

int run_model_self_test(const std::string& exe_dir) {
    const std::string rtmo = resolve_model_path(exe_dir, "rtmo-s.onnx");
    const std::string person = resolve_model_path(exe_dir, "person_detection_mediapipe_2023mar.onnx");
    const std::string pose = resolve_model_path(exe_dir, "pose_estimation_mediapipe_2023mar.onnx");
    const std::string palm = resolve_model_path(exe_dir, "palm_detection_mediapipe_2023feb.onnx");
    const std::string hand = resolve_model_path(exe_dir, "handpose_estimation_mediapipe_2023feb.onnx");
    std::printf("JAWcore v2 self-test:\n  rtmo_model=%s\n  person_model=%s\n  pose_model=%s\n  palm_model=%s\n  hand_model=%s\n",
                rtmo.c_str(), person.c_str(), pose.c_str(), palm.c_str(), hand.c_str());

    std::vector<uint8_t> img(640 * 480 * 3, 24);
    jaw::OnnxRtmoEngine rtmo_engine;
    if (!rtmo_engine.initialize(rtmo, true)) {
        std::printf("SELF-TEST FAIL (rtmo): %s\n", rtmo_engine.last_error().c_str());
        return 1;
    }
    jaw::RtmoStats rstats{};
    (void)rtmo_engine.infer(img.data(), 640, 480, 1.0f / 30.0f, &rstats);
    std::printf("  rtmo=%s rtmo_infer_ms=%.2f\n", rtmo_engine.model_summary().c_str(), rstats.infer_ms);

    jaw::OnnxPoseEngine engine;
    if (!engine.initialize(person, pose, true)) {
        std::printf("SELF-TEST FAIL (body): %s\n", engine.last_error().c_str());
        return 1;
    }
    std::printf("  body=%s\n", engine.describe_models().c_str());

    jaw::InferenceStats stats{};
    (void)engine.infer(img.data(), 640, 480, &stats);
    float pose_probe_ms = 0.0f;
    (void)engine.probe_pose_roi(img.data(), 640, 480, jaw::PoseRoi{320.0f, 240.0f, 256.0f, 0.0f}, pose_probe_ms);
    if (!engine.last_error().empty()) {
        std::printf("SELF-TEST FAIL (body infer): %s\n", engine.last_error().c_str());
        return 1;
    }
    std::printf("  body_detect_ms=%.2f body_pose_probe_ms=%.2f\n", stats.detect_ms, pose_probe_ms);

    jaw::OnnxHandEngine hand_engine;
    if (!hand_engine.initialize(palm, hand, true)) {
        std::printf("SELF-TEST FAIL (hand): %s\n", hand_engine.last_error().c_str());
        return 1;
    }
    std::printf("  hand=%s\n", hand_engine.describe_models().c_str());
    jaw::HandInferStats hstats{};
    hand_engine.probe_models(img.data(), 640, 480, hstats);
    if (!hand_engine.last_error().empty()) {
        std::printf("SELF-TEST FAIL (hand infer): %s\n", hand_engine.last_error().c_str());
        return 1;
    }
    std::printf("  hand_palm_ms=%.2f hand_pose_probe_ms=%.2f\n", hstats.detect_ms, hstats.hand_ms);

    const auto cams = jaw::CameraMF::enumerate_cameras();
    std::printf("  cameras_found=%zu\n", cams.size());
    for (const auto& c : cams) {
        std::printf("    [%d] %s\n", c.index, c.name.c_str());
    }
    std::printf("SELF-TEST PASS\n");
    return 0;
}

void layout_controls(int cw, int ch) {
    if (!g_app || cw < kSidePanelWidth + 200) return;
    const int x = (cw - kSidePanelWidth) + 14;
    const int w = kSidePanelWidth - 28;

    MoveWindow(g_app->hwnd_lbl_cam, x, 208, w, 16, TRUE);
    MoveWindow(g_app->hwnd_cam, x, 226, w, 160, TRUE);
    MoveWindow(g_app->hwnd_lbl_hand, x, 256, w, 16, TRUE);
    MoveWindow(g_app->hwnd_hand, x, 274, w, 120, TRUE);
    MoveWindow(g_app->hwnd_start, x, 306, w, 30, TRUE);
    MoveWindow(g_app->hwnd_calib, x, 340, w, 26, TRUE);
    MoveWindow(g_app->hwnd_ring_dec, x, 370, 58, 24, TRUE);
    MoveWindow(g_app->hwnd_ring_lbl, x + 62, 373, 56, 20, TRUE);
    MoveWindow(g_app->hwnd_ring_inc, x + 122, 370, 58, 24, TRUE);
    MoveWindow(g_app->hwnd_scan_room, x + 186, 370, w - 186, 24, TRUE);
    MoveWindow(g_app->hwnd_mirror, x, 398, 60, 22, TRUE);
    MoveWindow(g_app->hwnd_mic, x + 62, 398, 48, 22, TRUE);
    MoveWindow(g_app->hwnd_depth, x + 112, 398, 86, 22, TRUE);
    MoveWindow(g_app->hwnd_hide_cam, x + 200, 398, 78, 22, TRUE);
    MoveWindow(g_app->hwnd_json, x + 280, 398, w - 280, 22, TRUE);
    MoveWindow(g_app->hwnd_lbl_udp, x, 424, w, 16, TRUE);
    MoveWindow(g_app->hwnd_host, x, 442, w - 86, 24, TRUE);
    MoveWindow(g_app->hwnd_port, x + w - 80, 442, 80, 24, TRUE);
    MoveWindow(g_app->hwnd_apply, x, 470, w, 24, TRUE);
    MoveWindow(g_app->hwnd_oregion, x, 498, w - 96, 120, TRUE);
    MoveWindow(g_app->hwnd_run_enter, x + w - 90, 500, 90, 22, TRUE);
    MoveWindow(g_app->hwnd_jaws_test, x, 526, w, 26, TRUE);

    const int log_header_y = 558;
    MoveWindow(g_app->hwnd_lbl_log, x, log_header_y + 4, 96, 18, TRUE);
    MoveWindow(g_app->hwnd_btn_open_log, x + w - 150, log_header_y, 72, 22, TRUE);
    MoveWindow(g_app->hwnd_btn_clear_log, x + w - 72, log_header_y, 72, 22, TRUE);
    const int log_y = log_header_y + 26;
    const int log_h = std::max(72, ch - log_y - 32);
    MoveWindow(g_app->hwnd_log_box, x, log_y, w, log_h, TRUE);
}

void start_tracking_from_ui() {
    if (!g_app) return;
    int cam_idx = static_cast<int>(SendMessageW(g_app->hwnd_cam, CB_GETCURSEL, 0, 0));
    if (cam_idx < 0) cam_idx = 0;
    int hand_idx = static_cast<int>(SendMessageW(g_app->hwnd_hand, CB_GETCURSEL, 0, 0));
    if (hand_idx < 0 || hand_idx > 2) hand_idx = 1;

    std::string host = get_window_text_utf8(g_app->hwnd_host);
    if (host.empty()) host = "127.0.0.1";
    const int port_i = std::atoi(get_window_text_utf8(g_app->hwnd_port).c_str());
    const uint16_t port = (port_i > 0 && port_i <= 65535) ? static_cast<uint16_t>(port_i) : jaw::kDefaultUdpPort;

    jaw::PipelineConfig cfg;
    cfg.camera_index = cam_idx;
    cfg.rtmo_model_path = resolve_model_path(g_app->exe_dir, "rtmo-s.onnx");
    cfg.person_model_path = resolve_model_path(g_app->exe_dir, "person_detection_mediapipe_2023mar.onnx");
    cfg.pose_model_path = resolve_model_path(g_app->exe_dir, "pose_estimation_mediapipe_2023mar.onnx");
    cfg.palm_model_path = resolve_model_path(g_app->exe_dir, "palm_detection_mediapipe_2023feb.onnx");
    cfg.hand_model_path = resolve_model_path(g_app->exe_dir, "handpose_estimation_mediapipe_2023feb.onnx");
    cfg.udp_host = host;
    cfg.udp_port = port;
    cfg.prefer_gpu_directml = true;
    cfg.enable_mic = (SendMessageW(g_app->hwnd_mic, BM_GETCHECK, 0, 0) == BST_CHECKED);
    cfg.enable_depth_fb = (SendMessageW(g_app->hwnd_depth, BM_GETCHECK, 0, 0) == BST_CHECKED);
    cfg.hand_mode = static_cast<jaw::HandInputMode>(hand_idx);

    g_app->pipeline.set_mirror(SendMessageW(g_app->hwnd_mirror, BM_GETCHECK, 0, 0) == BST_CHECKED);
    g_app->pipeline.set_debug_json(SendMessageW(g_app->hwnd_json, BM_GETCHECK, 0, 0) == BST_CHECKED);
    g_app->pipeline.start(cfg);
    g_app->last_btn_running = true;
    SetWindowTextW(g_app->hwnd_start, L"STOP TRACKING");
}

LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            g_app->ui_font = CreateFontW(14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                         CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
            g_app->mono_font = CreateFontW(12, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                           DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                           CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
            auto make = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int id, HFONT font) -> HWND {
                HWND h = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
                                         0, 0, 10, 10, hwnd,
                                         reinterpret_cast<HMENU>(static_cast<intptr_t>(id)),
                                         GetModuleHandleW(nullptr), nullptr);
                SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
                return h;
            };

            g_app->hwnd_lbl_cam = make(L"STATIC", L"Body Camera", 0, 0, g_app->ui_font);
            g_app->hwnd_cam = make(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, kIdCamCombo, g_app->ui_font);
            g_app->hwnd_lbl_hand = make(L"STATIC", L"Hand/Grab Input (GPU)", 0, 0, g_app->ui_font);
            g_app->hwnd_hand = make(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, kIdHandCombo, g_app->ui_font);
            SendMessageW(g_app->hwnd_hand, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off"));
            SendMessageW(g_app->hwnd_hand, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Phone Cam (TCP :11237)"));
            SendMessageW(g_app->hwnd_hand, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Laptop Webcam (Local Test)"));
            SendMessageW(g_app->hwnd_hand, CB_SETCURSEL, 1, 0);

            g_app->hwnd_start = make(L"BUTTON", L"START TRACKING", BS_PUSHBUTTON, kIdBtnStart, g_app->ui_font);
            g_app->hwnd_calib = make(L"BUTTON", L"CALIBRATE NEUTRAL POSE", BS_PUSHBUTTON, kIdBtnCalib, g_app->ui_font);
            g_app->hwnd_ring_dec = make(L"BUTTON", L"RING -", BS_PUSHBUTTON, kIdBtnRingDec, g_app->ui_font);
            g_app->hwnd_ring_lbl = make(L"STATIC", L"1.00x", SS_CENTER, 0, g_app->ui_font);
            g_app->hwnd_ring_inc = make(L"BUTTON", L"RING +", BS_PUSHBUTTON, kIdBtnRingInc, g_app->ui_font);
            g_app->hwnd_scan_room = make(L"BUTTON", L"SCAN ROOM", BS_PUSHBUTTON, kIdBtnScanRoom, g_app->ui_font);
            g_app->hwnd_mirror = make(L"BUTTON", L"Mirror", BS_AUTOCHECKBOX, kIdChkMirror, g_app->ui_font);
            g_app->hwnd_mic = make(L"BUTTON", L"Mic", BS_AUTOCHECKBOX, kIdChkMic, g_app->ui_font);
            g_app->hwnd_depth = make(L"BUTTON", L"Depth F/B", BS_AUTOCHECKBOX, kIdChkDepth, g_app->ui_font);
            g_app->hwnd_hide_cam = make(L"BUTTON", L"Hide Cam", BS_AUTOCHECKBOX, kIdChkHideCam, g_app->ui_font);
            g_app->hwnd_json = make(L"BUTTON", L"JSON", BS_AUTOCHECKBOX, kIdChkJson, g_app->ui_font);
            g_app->hwnd_lbl_udp = make(L"STATIC", L"UDP Target (Host / Port)", 0, 0, g_app->ui_font);
            g_app->hwnd_host = make(L"EDIT", L"127.0.0.1", WS_BORDER | ES_AUTOHSCROLL, kIdEditHost, g_app->ui_font);
            g_app->hwnd_port = make(L"EDIT", L"11236", WS_BORDER | ES_NUMBER | ES_CENTER, kIdEditPort, g_app->ui_font);
            g_app->hwnd_apply = make(L"BUTTON", L"APPLY UDP TARGET", BS_PUSHBUTTON, kIdBtnApply, g_app->ui_font);
            g_app->hwnd_oregion = make(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, kIdOregionCombo, g_app->ui_font);
            SendMessageW(g_app->hwnd_oregion, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"OREGION 1 (South Iceland)"));
            SendMessageW(g_app->hwnd_oregion, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"OREGION 2 (Vision Pro XR)"));
            SendMessageW(g_app->hwnd_oregion, CB_SETCURSEL, 1, 0);
            g_app->hwnd_jaws_test = make(L"BUTTON", L"LAUNCH SELECTED OREGION", BS_PUSHBUTTON, kIdBtnJawsTest, g_app->ui_font);
            g_app->hwnd_run_enter = make(L"BUTTON", L"Run->Enter", BS_AUTOCHECKBOX, kIdChkRunEnter, g_app->ui_font);
            SendMessageW(g_app->hwnd_run_enter, BM_SETCHECK, BST_CHECKED, 0);
            g_app->hwnd_lbl_log = make(L"STATIC", L"Live Logger", 0, 0, g_app->ui_font);
            g_app->hwnd_btn_open_log = make(L"BUTTON", L"Open Log", BS_PUSHBUTTON, kIdBtnOpenLog, g_app->ui_font);
            g_app->hwnd_btn_clear_log = make(L"BUTTON", L"Clear", BS_PUSHBUTTON, kIdBtnClearLog, g_app->ui_font);
            g_app->hwnd_log_box = make(
                L"EDIT", L"",
                WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
                kIdLogBox, g_app->mono_font);

            SendMessageW(g_app->hwnd_mirror, BM_SETCHECK, BST_CHECKED, 0);
            SendMessageW(g_app->hwnd_mic, BM_SETCHECK, BST_CHECKED, 0);
            SendMessageW(g_app->hwnd_depth, BM_SETCHECK, BST_CHECKED, 0);

            g_app->cameras = jaw::CameraMF::enumerate_cameras();
            if (g_app->cameras.empty()) {
                SendMessageW(g_app->hwnd_cam, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"No camera detected"));
                jaw::Logger::instance().warn("CAMERA", "No webcam devices found during startup");
            } else {
                for (const auto& cam : g_app->cameras) {
                    const std::wstring label = utf8_to_wide(std::to_string(cam.index) + ": " + cam.name);
                    SendMessageW(g_app->hwnd_cam, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
                    jaw::Logger::instance().info("CAMERA", "Detected [" + std::to_string(cam.index) + "] " + cam.name);
                }
            }
            SendMessageW(g_app->hwnd_cam, CB_SETCURSEL, 0, 0);

            BOOL dark = TRUE;
            DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));

            RECT rc{};
            GetClientRect(hwnd, &rc);
            layout_controls(rc.right - rc.left, rc.bottom - rc.top);
            refresh_log_box();
            SetTimer(hwnd, kTimerId, 33, nullptr);
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wp);
            if (reinterpret_cast<HWND>(lp) == g_app->hwnd_log_box) {
                SetTextColor(hdc, RGB(186, 202, 232));
                SetBkColor(hdc, RGB(12, 15, 22));
                static HBRUSH log_br = CreateSolidBrush(RGB(12, 15, 22));
                return reinterpret_cast<LRESULT>(log_br);
            }
            SetTextColor(hdc, RGB(220, 224, 236));
            SetBkColor(hdc, RGB(22, 26, 38));
            static HBRUSH panel_br = CreateSolidBrush(RGB(22, 26, 38));
            return reinterpret_cast<LRESULT>(panel_br);
        }
        case WM_SIZE:
            layout_controls(LOWORD(lp), HIWORD(lp));
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_LBUTTONDOWN: {
            const int mx = static_cast<int>(static_cast<short>(LOWORD(lp)));
            const int my = static_cast<int>(static_cast<short>(HIWORD(lp)));
            g_app->renderer.viewport3d().on_mouse_down(mx, my, g_app->renderer.last_viewport3d_rect());
            if (g_app->renderer.viewport3d().is_dragging()) {
                SetCapture(hwnd);
            }
            return 0;
        }
        case WM_MOUSEMOVE: {
            if (g_app->renderer.viewport3d().is_dragging()) {
                const int mx = static_cast<int>(static_cast<short>(LOWORD(lp)));
                const int my = static_cast<int>(static_cast<short>(HIWORD(lp)));
                g_app->renderer.viewport3d().on_mouse_move(mx, my);
            }
            return 0;
        }
        case WM_LBUTTONUP:
            if (g_app->renderer.viewport3d().is_dragging()) {
                g_app->renderer.viewport3d().on_mouse_up();
                ReleaseCapture();
            }
            return 0;
        case WM_LBUTTONDBLCLK: {
            POINT pt{static_cast<int>(static_cast<short>(LOWORD(lp))),
                     static_cast<int>(static_cast<short>(HIWORD(lp)))};
            const RECT r = g_app->renderer.last_viewport3d_rect();
            if (PtInRect(&r, pt)) {
                g_app->renderer.viewport3d().reset_camera();
            }
            return 0;
        }
        case WM_MOUSEWHEEL: {
            POINT pt{static_cast<int>(static_cast<short>(LOWORD(lp))),
                     static_cast<int>(static_cast<short>(HIWORD(lp)))};
            ScreenToClient(hwnd, &pt);
            const RECT r = g_app->renderer.last_viewport3d_rect();
            if (PtInRect(&r, pt)) {
                g_app->renderer.viewport3d().on_mouse_wheel(GET_WHEEL_DELTA_WPARAM(wp));
            }
            return 0;
        }
        case WM_COMMAND: {
            const int id = LOWORD(wp);
            if (id == kIdBtnStart) {
                if (g_app->pipeline.is_running()) {
                    g_app->pipeline.stop();
                    SetWindowTextW(g_app->hwnd_start, L"START TRACKING");
                } else {
                    start_tracking_from_ui();
                }
            } else if (id == kIdBtnCalib) {
                g_app->pipeline.request_calibrate();
            } else if (id == kIdBtnRingDec || id == kIdBtnRingInc) {
                const float delta = (id == kIdBtnRingInc) ? 0.15f : -0.15f;
                g_app->pipeline.set_ring_scale(g_app->pipeline.get_ring_scale() + delta);
                const float sc = g_app->pipeline.get_ring_scale();
                wchar_t rbuf[32];
                std::swprintf(rbuf, 32, L"%.2fx", sc);
                SetWindowTextW(g_app->hwnd_ring_lbl, rbuf);
                char lbuf[96];
                std::snprintf(lbuf, sizeof(lbuf), "Ring Manager scale=%.2fx (walk=%.2fm run=%.2fm edge=%.2fm)",
                              sc, 0.18f * sc, 0.42f * sc, 0.72f * sc);
                jaw::Logger::instance().info("RING", lbuf);
            } else if (id == kIdBtnScanRoom) {
                g_app->pipeline.request_room_scan();
            } else if (id == kIdChkMirror) {
                g_app->pipeline.set_mirror(
                    SendMessageW(g_app->hwnd_mirror, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdChkMic) {
                g_app->pipeline.set_mic_enabled(
                    SendMessageW(g_app->hwnd_mic, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdChkDepth) {
                g_app->pipeline.set_depth_fb_enabled(
                    SendMessageW(g_app->hwnd_depth, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdChkHideCam) {
                const bool hide = (SendMessageW(g_app->hwnd_hide_cam, BM_GETCHECK, 0, 0) == BST_CHECKED);
                g_app->renderer.set_hide_camera(hide);
                jaw::Logger::instance().info("UI", hide ? "Camera preview hidden (tracking continues)" : "Camera preview visible");
            } else if (id == kIdChkRunEnter) {
                g_app->pipeline.set_run_enter_enabled(
                    SendMessageW(g_app->hwnd_run_enter, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdHandCombo && HIWORD(wp) == CBN_SELCHANGE) {
                const int sel = static_cast<int>(SendMessageW(g_app->hwnd_hand, CB_GETCURSEL, 0, 0));
                if (sel >= 0 && sel <= 2) {
                    g_app->pipeline.set_hand_mode(static_cast<jaw::HandInputMode>(sel));
                }
            } else if (id == kIdChkJson) {
                g_app->pipeline.set_debug_json(
                    SendMessageW(g_app->hwnd_json, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdBtnApply) {
                const std::string host = get_window_text_utf8(g_app->hwnd_host);
                const int port_i = std::atoi(get_window_text_utf8(g_app->hwnd_port).c_str());
                if (port_i > 0 && port_i <= 65535 && !host.empty()) {
                    g_app->pipeline.update_udp_target(host, static_cast<uint16_t>(port_i));
                }
            } else if (id == kIdBtnJawsTest) {
                // Launch JAWS central server + selected Unreal Engine 5.8 target (OREGION 1 or OREGION 2)
                const int target_sel = static_cast<int>(SendMessageW(g_app->hwnd_oregion, CB_GETCURSEL, 0, 0));
                const bool is_oregion2 = (target_sel == 1);
                const char* jaws_exe = "F:\\JAWP\\JAWS_server\\jaws_server.exe";
                const char* jaws_dir = "F:\\JAWP\\JAWS_server";
                const char* ue_exe = "E:\\UE_5.8\\Engine\\Binaries\\Win64\\UnrealEditor.exe";
                const char* ue_proj = is_oregion2 ? "F:\\JAWP\\oregion2\\Oregion2.uproject"
                                                  : "F:\\JAWP\\JAW_UE\\JAW.uproject";
                const char* ue_args = is_oregion2 ? "\"F:\\JAWP\\oregion2\\Oregion2.uproject\""
                                                  : "\"F:\\JAWP\\JAW_UE\\JAW.uproject\"";
                const char* ue_dir  = is_oregion2 ? "F:\\JAWP\\oregion2"
                                                  : "F:\\JAWP\\JAW_UE";
                if (file_exists_a(jaws_exe)) {
                    ShellExecuteA(hwnd, "open", jaws_exe, nullptr, jaws_dir, SW_SHOWMINNOACTIVE);
                    jaw::Logger::instance().info("JAWS", "Started JAWS server (TCP :11239 ctrl, :11240 stream, UDP :11238 gyro)");
                } else {
                    jaw::Logger::instance().warn("JAWS", "Missing F:\\JAWP\\JAWS_server\\jaws_server.exe");
                }
                if (is_oregion2 && file_exists_a("F:\\JAWP\\oregion2\\server\\oregion2_service.py")) {
                    ShellExecuteA(hwnd, "open", "python",
                                  "\"F:\\JAWP\\oregion2\\server\\oregion2_service.py\"",
                                  "F:\\JAWP\\oregion2\\server", SW_SHOWMINNOACTIVE);
                    jaw::Logger::instance().info("OREGION2", "Started oregion2_service.py on port :11245");
                }
                if (file_exists_a(ue_exe) && file_exists_a(ue_proj)) {
                    ShellExecuteA(hwnd, "open", ue_exe, ue_args, ue_dir, SW_SHOWNORMAL);
                    jaw::Logger::instance().info(
                        is_oregion2 ? "OREGION2" : "OREGION1",
                        is_oregion2 ? "Launching OREGION 2 Vision Pro XR (UE 5.8)"
                                    : "Launching OREGION 1 South Iceland (UE 5.8)");
                } else {
                    jaw::Logger::instance().warn("JAWS", std::string("Missing UE 5.8 or ") + ue_proj);
                }
                if (!g_app->pipeline.is_running()) {
                    start_tracking_from_ui();
                }
            } else if (id == kIdBtnOpenLog) {
                if (!g_app->log_file_path.empty()) {
                    ShellExecuteW(hwnd, L"open", utf8_to_wide(g_app->log_file_path).c_str(),
                                  nullptr, nullptr, SW_SHOWNORMAL);
                }
            } else if (id == kIdBtnClearLog) {
                jaw::Logger::instance().clear_recent();
                refresh_log_box();
            }
            return 0;
        }
        case WM_TIMER:
            if (wp == kTimerId) {
                const bool running_now = g_app->pipeline.is_running();
                if (running_now != g_app->last_btn_running) {
                    g_app->last_btn_running = running_now;
                    SetWindowTextW(g_app->hwnd_start, running_now ? L"STOP TRACKING" : L"START TRACKING");
                }
                refresh_log_box();
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc{};
            GetClientRect(hwnd, &rc);
            const auto now = std::chrono::steady_clock::now();
            const float dt = std::chrono::duration<float>(now - g_app->last_paint_tp).count();
            g_app->last_paint_tp = now;
            const jaw::UiSnapshot snap = g_app->pipeline.snapshot();
            g_app->renderer.render(hdc, rc, snap, kSidePanelWidth, dt);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
            mmi->ptMinTrackSize.x = 1120;
            mmi->ptMinTrackSize.y = 660;
            return 0;
        }
        case WM_DESTROY:
            KillTimer(hwnd, kTimerId);
            g_app->pipeline.stop();
            jaw::Logger::instance().info("APP", "JAW Body Tracker closed");
            if (g_app->ui_font) {
                DeleteObject(g_app->ui_font);
                g_app->ui_font = nullptr;
            }
            if (g_app->mono_font) {
                DeleteObject(g_app->mono_font);
                g_app->mono_font = nullptr;
            }
            PostQuitMessage(0);
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wp, lp);
    }
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int nCmdShow) {
    const std::string exe_dir = get_exe_dir();

    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    bool auto_start = false;
    bool self_test = false;
    if (argv) {
        for (int i = 1; i < argc; ++i) {
            if (wcscmp(argv[i], L"--self-test-models") == 0) self_test = true;
            if (wcscmp(argv[i], L"--auto-start") == 0) auto_start = true;
        }
        LocalFree(argv);
    }

    if (self_test) {
        const HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        if (!hOut || hOut == INVALID_HANDLE_VALUE || GetFileType(hOut) == FILE_TYPE_UNKNOWN) {
            if (AttachConsole(ATTACH_PARENT_PROCESS)) {
                FILE* fp = nullptr;
                freopen_s(&fp, "CONOUT$", "w", stdout);
                freopen_s(&fp, "CONOUT$", "w", stderr);
            }
        }
        const int rc = run_model_self_test(exe_dir);
        std::fflush(stdout);
        return rc;
    }

    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_STANDARD_CLASSES};
    InitCommonControlsEx(&icc);

    AppState app;
    app.exe_dir = exe_dir;
    app.log_file_path = exe_dir + "\\logs\\jaw.log";
    jaw::Logger::instance().configure_file(app.log_file_path);
    jaw::Logger::instance().info("APP", "JAW Body Tracker starting (log=" + app.log_file_path + ")");
    g_app = &app;

    HICON hIconBig = static_cast<HICON>(
        LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON,
                   GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
    HICON hIconSmall = static_cast<HICON>(
        LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON,
                   GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_DBLCLKS;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512) /* IDC_ARROW */);
    wc.hIcon = hIconBig ? hIconBig : LoadIconW(nullptr, MAKEINTRESOURCEW(32512) /* IDI_APPLICATION */);
    wc.hIconSm = hIconSmall ? hIconSmall : LoadIconW(nullptr, MAKEINTRESOURCEW(32512) /* IDI_APPLICATION */);
    wc.lpszClassName = L"JAWBodyTrackerWindow";
    wc.hbrBackground = nullptr;
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(
        0,
        wc.lpszClassName,
        L"JAW Body Tracker",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT,
        1360, 720,
        nullptr, nullptr, hInst, nullptr);
    if (!hwnd) return 1;

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);
    if (auto_start) {
        start_tracking_from_ui();
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    g_app = nullptr;
    return static_cast<int>(msg.wParam);
}
