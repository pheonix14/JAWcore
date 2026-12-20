#include "app/renderer_gdi.hpp"
#include "engine/camera_mf.hpp"
#include "engine/onnx_pose_engine.hpp"
#include "engine/tracking_pipeline.hpp"

#include <commctrl.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kSidePanelWidth = 310;
constexpr int kTimerId = 1;
constexpr int kIdCamCombo = 101;
constexpr int kIdBtnStart = 102;
constexpr int kIdBtnCalib = 103;
constexpr int kIdChkMirror = 104;
constexpr int kIdChkJson = 105;
constexpr int kIdEditHost = 106;
constexpr int kIdEditPort = 107;
constexpr int kIdBtnApply = 108;

struct AppState {
    jaw::TrackingPipeline pipeline;
    jaw::RendererGDI renderer;
    std::vector<jaw::CameraInfo> cameras;
    std::string exe_dir;

    HWND hwnd_cam = nullptr;
    HWND hwnd_start = nullptr;
    HWND hwnd_calib = nullptr;
    HWND hwnd_mirror = nullptr;
    HWND hwnd_json = nullptr;
    HWND hwnd_host = nullptr;
    HWND hwnd_port = nullptr;
    HWND hwnd_apply = nullptr;
    HWND hwnd_lbl_cam = nullptr;
    HWND hwnd_lbl_udp = nullptr;
    HFONT ui_font = nullptr;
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

int run_model_self_test(const std::string& exe_dir) {
    const std::string person = resolve_model_path(exe_dir, "person_detection_mediapipe_2023mar.onnx");
    const std::string pose = resolve_model_path(exe_dir, "pose_estimation_mediapipe_2023mar.onnx");
    std::printf("JAW self-test:\n  person_model=%s\n  pose_model=%s\n", person.c_str(), pose.c_str());

    jaw::OnnxPoseEngine engine;
    if (!engine.initialize(person, pose, true)) {
        std::printf("SELF-TEST FAIL: %s\n", engine.last_error().c_str());
        return 1;
    }
    std::printf("  models=%s\n", engine.describe_models().c_str());

    // Synthetic 640x480 test image exercising BOTH detector and pose estimator on the active EP
    std::vector<uint8_t> img(640 * 480 * 3, 24);
    jaw::InferenceStats stats{};
    (void)engine.infer(img.data(), 640, 480, &stats);
    float pose_probe_ms = 0.0f;
    (void)engine.probe_pose_roi(img.data(), 640, 480, jaw::PoseRoi{320.0f, 240.0f, 256.0f, 0.0f}, pose_probe_ms);
    if (!engine.last_error().empty()) {
        std::printf("SELF-TEST FAIL: %s\n", engine.last_error().c_str());
        return 1;
    }
    std::printf("  infer_detect_ms=%.2f infer_pose_probe_ms=%.2f used_detector=%d\n",
                stats.detect_ms, pose_probe_ms, stats.used_detector ? 1 : 0);

    const auto cams = jaw::CameraMF::enumerate_cameras();
    std::printf("  cameras_found=%zu\n", cams.size());
    for (const auto& c : cams) {
        std::printf("    [%d] %s\n", c.index, c.name.c_str());
    }
    std::printf("SELF-TEST PASS\n");
    return 0;
}

void layout_controls(HWND hwnd, int cw, int ch) {
    if (!g_app || cw < kSidePanelWidth + 100) return;
    const int x = (cw - kSidePanelWidth) + 16;
    const int w = kSidePanelWidth - 32;
    (void)hwnd;
    (void)ch;

    MoveWindow(g_app->hwnd_lbl_cam, x, 224, w, 18, TRUE);
    MoveWindow(g_app->hwnd_cam, x, 244, w, 200, TRUE);
    MoveWindow(g_app->hwnd_start, x, 280, w, 34, TRUE);
    MoveWindow(g_app->hwnd_calib, x, 322, w, 32, TRUE);
    MoveWindow(g_app->hwnd_mirror, x, 364, w / 2, 24, TRUE);
    MoveWindow(g_app->hwnd_json, x + w / 2, 364, w / 2, 24, TRUE);
    MoveWindow(g_app->hwnd_lbl_udp, x, 400, w, 18, TRUE);
    MoveWindow(g_app->hwnd_host, x, 420, w - 82, 26, TRUE);
    MoveWindow(g_app->hwnd_port, x + w - 76, 420, 76, 26, TRUE);
    MoveWindow(g_app->hwnd_apply, x, 454, w, 28, TRUE);
}

void start_tracking_from_ui() {
    if (!g_app) return;
    int cam_idx = static_cast<int>(SendMessageW(g_app->hwnd_cam, CB_GETCURSEL, 0, 0));
    if (cam_idx < 0) cam_idx = 0;

    std::string host = get_window_text_utf8(g_app->hwnd_host);
    if (host.empty()) host = "127.0.0.1";
    const int port_i = std::atoi(get_window_text_utf8(g_app->hwnd_port).c_str());
    const uint16_t port = (port_i > 0 && port_i <= 65535) ? static_cast<uint16_t>(port_i) : jaw::kDefaultUdpPort;

    jaw::PipelineConfig cfg;
    cfg.camera_index = cam_idx;
    cfg.person_model_path = resolve_model_path(g_app->exe_dir, "person_detection_mediapipe_2023mar.onnx");
    cfg.pose_model_path = resolve_model_path(g_app->exe_dir, "pose_estimation_mediapipe_2023mar.onnx");
    cfg.udp_host = host;
    cfg.udp_port = port;
    cfg.prefer_gpu_directml = true;

    g_app->pipeline.set_mirror(SendMessageW(g_app->hwnd_mirror, BM_GETCHECK, 0, 0) == BST_CHECKED);
    g_app->pipeline.set_debug_json(SendMessageW(g_app->hwnd_json, BM_GETCHECK, 0, 0) == BST_CHECKED);
    g_app->pipeline.start(cfg);
    SetWindowTextW(g_app->hwnd_start, L"STOP TRACKING");
}

LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            g_app->ui_font = CreateFontW(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                         CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
            auto make = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int id) -> HWND {
                HWND h = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
                                         0, 0, 10, 10, hwnd,
                                         reinterpret_cast<HMENU>(static_cast<intptr_t>(id)),
                                         GetModuleHandleW(nullptr), nullptr);
                SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(g_app->ui_font), TRUE);
                return h;
            };

            g_app->hwnd_lbl_cam = make(L"STATIC", L"Camera Device", 0, 0);
            g_app->hwnd_cam = make(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, kIdCamCombo);
            g_app->hwnd_start = make(L"BUTTON", L"START TRACKING", BS_PUSHBUTTON, kIdBtnStart);
            g_app->hwnd_calib = make(L"BUTTON", L"CALIBRATE NEUTRAL POSE", BS_PUSHBUTTON, kIdBtnCalib);
            g_app->hwnd_mirror = make(L"BUTTON", L"Mirror Preview", BS_AUTOCHECKBOX, kIdChkMirror);
            g_app->hwnd_json = make(L"BUTTON", L"Show JSON", BS_AUTOCHECKBOX, kIdChkJson);
            g_app->hwnd_lbl_udp = make(L"STATIC", L"UDP Target (Host / Port)", 0, 0);
            g_app->hwnd_host = make(L"EDIT", L"127.0.0.1", WS_BORDER | ES_AUTOHSCROLL, kIdEditHost);
            g_app->hwnd_port = make(L"EDIT", L"11236", WS_BORDER | ES_NUMBER | ES_CENTER, kIdEditPort);
            g_app->hwnd_apply = make(L"BUTTON", L"APPLY UDP TARGET", BS_PUSHBUTTON, kIdBtnApply);

            SendMessageW(g_app->hwnd_mirror, BM_SETCHECK, BST_CHECKED, 0);

            g_app->cameras = jaw::CameraMF::enumerate_cameras();
            if (g_app->cameras.empty()) {
                SendMessageW(g_app->hwnd_cam, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"No camera detected"));
            } else {
                for (const auto& cam : g_app->cameras) {
                    const std::wstring label = utf8_to_wide(std::to_string(cam.index) + ": " + cam.name);
                    SendMessageW(g_app->hwnd_cam, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
                }
            }
            SendMessageW(g_app->hwnd_cam, CB_SETCURSEL, 0, 0);

            // Enable dark mode titlebar on Windows 10/11
            BOOL dark = TRUE;
            DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));

            RECT rc{};
            GetClientRect(hwnd, &rc);
            layout_controls(hwnd, rc.right - rc.left, rc.bottom - rc.top);
            SetTimer(hwnd, kTimerId, 33, nullptr);
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wp);
            SetTextColor(hdc, RGB(220, 224, 236));
            SetBkColor(hdc, RGB(22, 26, 38));
            static HBRUSH panel_br = CreateSolidBrush(RGB(22, 26, 38));
            return reinterpret_cast<LRESULT>(panel_br);
        }
        case WM_SIZE:
            layout_controls(hwnd, LOWORD(lp), HIWORD(lp));
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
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
            } else if (id == kIdChkMirror) {
                g_app->pipeline.set_mirror(
                    SendMessageW(g_app->hwnd_mirror, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdChkJson) {
                g_app->pipeline.set_debug_json(
                    SendMessageW(g_app->hwnd_json, BM_GETCHECK, 0, 0) == BST_CHECKED);
            } else if (id == kIdBtnApply) {
                const std::string host = get_window_text_utf8(g_app->hwnd_host);
                const int port_i = std::atoi(get_window_text_utf8(g_app->hwnd_port).c_str());
                if (port_i > 0 && port_i <= 65535 && !host.empty()) {
                    g_app->pipeline.update_udp_target(host, static_cast<uint16_t>(port_i));
                }
            }
            return 0;
        }
        case WM_TIMER:
            if (wp == kTimerId) {
                if (!g_app->pipeline.is_running()) {
                    SetWindowTextW(g_app->hwnd_start, L"START TRACKING");
                }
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
            const jaw::UiSnapshot snap = g_app->pipeline.snapshot();
            g_app->renderer.render(hdc, rc, snap, kSidePanelWidth);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
            mmi->ptMinTrackSize.x = 900;
            mmi->ptMinTrackSize.y = 560;
            return 0;
        }
        case WM_DESTROY:
            KillTimer(hwnd, kTimerId);
            g_app->pipeline.stop();
            if (g_app->ui_font) {
                DeleteObject(g_app->ui_font);
                g_app->ui_font = nullptr;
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
    g_app = &app;

    HICON hIconBig = static_cast<HICON>(
        LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, 256, 256, LR_DEFAULTCOLOR));
    HICON hIconSmall = static_cast<HICON>(
        LoadImageW(hInst, MAKEINTRESOURCEW(1), IMAGE_ICON, 16, 16, LR_DEFAULTCOLOR));

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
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
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT,
        1120, 660,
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
