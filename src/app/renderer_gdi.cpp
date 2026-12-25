#include "app/renderer_gdi.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace jaw {

namespace {

constexpr COLORREF kBgCanvas = RGB(14, 16, 24);
constexpr COLORREF kBgPanel = RGB(22, 26, 38);
constexpr COLORREF kBorder = RGB(48, 56, 78);
constexpr COLORREF kAccent = RGB(52, 82, 255);
constexpr COLORREF kTextMain = RGB(236, 238, 245);
constexpr COLORREF kTextMuted = RGB(154, 163, 184);
constexpr COLORREF kGreen = RGB(53, 208, 127);
constexpr COLORREF kAmber = RGB(245, 176, 65);
constexpr COLORREF kRed = RGB(224, 82, 82);

std::wstring to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

COLORREF confidence_color(float vis) {
    if (vis >= 0.70f) return kGreen;
    if (vis >= 0.45f) return kAmber;
    return kRed;
}

const char* track_state_label(TrackStatus s) {
    switch (s) {
        case TrackStatus::Searching: return "SEARCH";
        case TrackStatus::Acquired: return "ACQUIRED";
        case TrackStatus::Tracking: return "LOCKED";
        case TrackStatus::GraceHold: return "HOLD";
        case TrackStatus::Lost: return "LOST";
    }
    return "SEARCH";
}

void fill_solid(HDC dc, const RECT& r, COLORREF c) {
    HBRUSH br = CreateSolidBrush(c);
    FillRect(dc, &r, br);
    DeleteObject(br);
}

void draw_round_box(HDC dc, const RECT& r, int radius, COLORREF fill, COLORREF border) {
    HBRUSH br = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_br = SelectObject(dc, br);
    HGDIOBJ old_pen = SelectObject(dc, pen);
    RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
    SelectObject(dc, old_br);
    SelectObject(dc, old_pen);
    DeleteObject(br);
    DeleteObject(pen);
}

void draw_text_w(HDC dc, const std::wstring& txt, RECT r, COLORREF color, HFONT font, UINT flags) {
    HGDIOBJ old_font = SelectObject(dc, font);
    SetTextColor(dc, color);
    SetBkMode(dc, TRANSPARENT);
    DrawTextW(dc, txt.c_str(), -1, &r, flags);
    SelectObject(dc, old_font);
}

} // namespace

RendererGDI::RendererGDI() {
    font_title_ = CreateFontW(21, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                              DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    font_body_ = CreateFontW(14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    font_badge_ = CreateFontW(17, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                              DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    font_mono_ = CreateFontW(12, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             FIXED_PITCH | FF_MODERN, L"Consolas");
}

RendererGDI::~RendererGDI() {
    release_backbuffer();
    if (font_title_) DeleteObject(font_title_);
    if (font_body_) DeleteObject(font_body_);
    if (font_badge_) DeleteObject(font_badge_);
    if (font_mono_) DeleteObject(font_mono_);
}

void RendererGDI::release_backbuffer() {
    if (mem_dc_) {
        if (old_bmp_) {
            SelectObject(mem_dc_, old_bmp_);
            old_bmp_ = nullptr;
        }
        DeleteDC(mem_dc_);
        mem_dc_ = nullptr;
    }
    if (mem_bmp_) {
        DeleteObject(mem_bmp_);
        mem_bmp_ = nullptr;
    }
    buf_w_ = 0;
    buf_h_ = 0;
}

void RendererGDI::ensure_backbuffer(HDC ref_dc, int width, int height) {
    if (width <= 0 || height <= 0) return;
    if (mem_dc_ && width == buf_w_ && height == buf_h_) return;
    release_backbuffer();
    mem_dc_ = CreateCompatibleDC(ref_dc);
    mem_bmp_ = CreateCompatibleBitmap(ref_dc, width, height);
    old_bmp_ = static_cast<HBITMAP>(SelectObject(mem_dc_, mem_bmp_));
    buf_w_ = width;
    buf_h_ = height;
}

void RendererGDI::render(HDC target_dc, const RECT& client_rect, const UiSnapshot& snap, int side_panel_width, float dt_sec) {
    const int cw = client_rect.right - client_rect.left;
    const int ch = client_rect.bottom - client_rect.top;
    if (cw <= 0 || ch <= 0) return;

    ensure_backbuffer(target_dc, cw, ch);
    HDC dc = mem_dc_;

    // Background split: [ Webcam | 3D Mannequin ] on left, controls + live logger on right
    const int view_w = std::max(240, cw - side_panel_width);
    RECT r_view{0, 0, view_w, ch};
    RECT r_panel{view_w, 0, cw, ch};
    fill_solid(dc, r_view, kBgCanvas);
    fill_solid(dc, r_panel, kBgPanel);

    HPEN div_pen = CreatePen(PS_SOLID, 1, kBorder);
    HGDIOBJ old_pen = SelectObject(dc, div_pen);
    MoveToEx(dc, view_w, 0, nullptr);
    LineTo(dc, view_w, ch);
    SelectObject(dc, old_pen);
    DeleteObject(div_pen);

    const int pad = 12;
    const int gap = 10;
    const int inner_w = std::max(120, view_w - pad * 2 - gap);
    const int cam_w = static_cast<int>(inner_w * 0.56f);
    const int rig_w = inner_w - cam_w;
    const int stage_top = pad;
    const int stage_bot = ch - pad;
    const int stage_h = std::max(80, stage_bot - stage_top);

    const RECT cam_box{pad, stage_top, pad + cam_w, stage_bot};
    const RECT rig_box{cam_box.right + gap, stage_top, cam_box.right + gap + rig_w, stage_bot};
    last_vp3d_rect_ = rig_box;

    // 1. Webcam 2D skeleton pane (clipped so off-screen landmarks never draw over 3D/panel)
    const int saved_cam_clip = SaveDC(dc);
    IntersectClipRect(dc, cam_box.left, cam_box.top, cam_box.right, cam_box.bottom);
    if (snap.width > 0 && snap.height > 0 &&
        snap.rgb24.size() == static_cast<size_t>(snap.width * snap.height * 3)) {
        fill_solid(dc, cam_box, RGB(10, 12, 18));
        const float scale = std::min(static_cast<float>(cam_w) / static_cast<float>(snap.width),
                                     static_cast<float>(stage_h) / static_cast<float>(snap.height));
        const int draw_w = std::max(1, static_cast<int>(snap.width * scale));
        const int draw_h = std::max(1, static_cast<int>(snap.height * scale));
        const int ox = cam_box.left + (cam_w - draw_w) / 2;
        const int oy = cam_box.top + (stage_h - draw_h) / 2;

        if (!hide_camera_) {
            const int row_bytes = ((snap.width * 3 + 3) / 4) * 4;
            std::vector<uint8_t> dib(static_cast<size_t>(row_bytes * snap.height), 0);
            for (int y = 0; y < snap.height; ++y) {
                const uint8_t* src = snap.rgb24.data() + static_cast<size_t>(y * snap.width * 3);
                uint8_t* dst = dib.data() + static_cast<size_t>(y * row_bytes);
                for (int x = 0; x < snap.width; ++x) {
                    dst[x * 3 + 0] = src[x * 3 + 2];
                    dst[x * 3 + 1] = src[x * 3 + 1];
                    dst[x * 3 + 2] = src[x * 3 + 0];
                }
            }

            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = snap.width;
            bmi.bmiHeader.biHeight = -snap.height;
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 24;
            bmi.bmiHeader.biCompression = BI_RGB;

            SetStretchBltMode(dc, HALFTONE);
            SetBrushOrgEx(dc, 0, 0, nullptr);
            StretchDIBits(dc, ox, oy, draw_w, draw_h, 0, 0, snap.width, snap.height,
                          dib.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
        } else {
            draw_text_w(dc, L"Camera hidden (tracking live)",
                        {cam_box.left + 10, cam_box.top + 6, cam_box.right - 12, cam_box.top + 26},
                        kTextMuted, font_mono_, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
        }

        auto to_px = [&](float lx, float ly) -> POINT {
            return {ox + static_cast<int>(lx * scale), oy + static_cast<int>(ly * scale)};
        };

        if (snap.raw_pose.valid) {
            const POINT p1 = to_px(snap.raw_pose.bbox_x1, snap.raw_pose.bbox_y1);
            const POINT p2 = to_px(snap.raw_pose.bbox_x2, snap.raw_pose.bbox_y2);
            const COLORREF box_col = (snap.track_status == TrackStatus::GraceHold) ? kAmber : kAccent;
            HPEN box_pen = CreatePen(PS_DASH, 1, box_col);
            HGDIOBJ op = SelectObject(dc, box_pen);
            HGDIOBJ ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
            Rectangle(dc, p1.x, p1.y, p2.x, p2.y);
            SelectObject(dc, op);
            SelectObject(dc, ob);
            DeleteObject(box_pen);

            for (const auto& edge : kSkeletonEdges) {
                const auto& a = snap.raw_pose.screen[static_cast<size_t>(edge.first)];
                const auto& b = snap.raw_pose.screen[static_cast<size_t>(edge.second)];
                const float min_vis = std::min(a.visibility, b.visibility);
                if (min_vis < 0.25f) continue;

                const POINT pa = to_px(a.x, a.y);
                const POINT pb = to_px(b.x, b.y);
                HPEN bone_pen = CreatePen(PS_SOLID, 3, confidence_color(min_vis));
                HGDIOBJ op2 = SelectObject(dc, bone_pen);
                MoveToEx(dc, pa.x, pa.y, nullptr);
                LineTo(dc, pb.x, pb.y);
                SelectObject(dc, op2);
                DeleteObject(bone_pen);
            }

            for (int i = 0; i < kNumPoseLandmarks; ++i) {
                if (is_face_detail_landmark(i)) continue;
                const auto& lm = snap.raw_pose.screen[static_cast<size_t>(i)];
                if (lm.visibility < 0.25f) continue;
                const POINT pt = to_px(lm.x, lm.y);
                const int r = (i == LM_NOSE || i == LM_LEFT_HIP || i == LM_RIGHT_HIP) ? 5 : 4;
                HBRUSH jbr = CreateSolidBrush(confidence_color(lm.visibility));
                HPEN jpen = CreatePen(PS_SOLID, 1, RGB(255, 255, 255));
                HGDIOBJ ob2 = SelectObject(dc, jbr);
                HGDIOBJ op3 = SelectObject(dc, jpen);
                Ellipse(dc, pt.x - r, pt.y - r, pt.x + r, pt.y + r);
                SelectObject(dc, ob2);
                SelectObject(dc, op3);
                DeleteObject(jbr);
                DeleteObject(jpen);
            }
        }

        // Overlay 21-point hand skeletons + GRAB ring when hand tracking runs on webcam
        if (snap.hands_from_webcam) {
            for (size_t hi = 0; hi < 2; ++hi) {
                const auto& h = snap.hands[hi];
                if (!h.valid) continue;
                const COLORREF hcol = h.is_grabbing ? RGB(245, 176, 65) : RGB(66, 214, 245);
                HPEN hpen = CreatePen(PS_SOLID, 2, hcol);
                HGDIOBJ op = SelectObject(dc, hpen);
                for (const auto& e : kHandEdges) {
                    const POINT pa = to_px(h.screen[static_cast<size_t>(e.first)].x,
                                           h.screen[static_cast<size_t>(e.first)].y);
                    const POINT pb = to_px(h.screen[static_cast<size_t>(e.second)].x,
                                           h.screen[static_cast<size_t>(e.second)].y);
                    MoveToEx(dc, pa.x, pa.y, nullptr);
                    LineTo(dc, pb.x, pb.y);
                }
                SelectObject(dc, op);
                DeleteObject(hpen);
                if (h.is_grabbing) {
                    const POINT tip = to_px(h.screen[HLM_INDEX_TIP].x, h.screen[HLM_INDEX_TIP].y);
                    HBRUSH gbr = CreateSolidBrush(RGB(245, 176, 65));
                    HPEN gp = CreatePen(PS_SOLID, 1, RGB(255, 255, 255));
                    HGDIOBJ ob = SelectObject(dc, gbr);
                    HGDIOBJ op2 = SelectObject(dc, gp);
                    Ellipse(dc, tip.x - 8, tip.y - 8, tip.x + 8, tip.y + 8);
                    SelectObject(dc, ob);
                    SelectObject(dc, op2);
                    DeleteObject(gbr);
                    DeleteObject(gp);
                }
            }
        }
        HPEN bp = CreatePen(PS_SOLID, 1, kBorder);
        HGDIOBJ op = SelectObject(dc, bp);
        HGDIOBJ ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
        Rectangle(dc, cam_box.left, cam_box.top, cam_box.right, cam_box.bottom);
        SelectObject(dc, op);
        SelectObject(dc, ob);
        DeleteObject(bp);

        draw_text_w(dc, hide_camera_ ? L"2D Skeleton (Cam Hidden)" : L"Webcam 2D Skeleton",
                    {cam_box.left + 10, cam_box.top + 6, cam_box.right - 10, cam_box.top + 26},
                    kTextMain, font_body_, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        // JAWS OREGION Room-Plane Concentric Zone Radar (IDLE / WALK / RUN / EDGE)
        const int rsz = 128;
        const RECT rad_box{cam_box.left + 10, cam_box.bottom - rsz - 10, cam_box.left + 10 + rsz, cam_box.bottom - 10};
        draw_round_box(dc, rad_box, 10, RGB(12, 16, 26), kBorder);
        const int rcx = (rad_box.left + rad_box.right) / 2;
        const int rcy = (rad_box.top + rad_box.bottom) / 2 + 4;
        const float r_sc = (snap.ring_scale >= 0.40f) ? snap.ring_scale : 1.0f;
        const float r_max = 1.25f * std::max(1.0f, r_sc * 0.85f);
        auto ring_px = [&](float meters) { return std::clamp(static_cast<int>(meters / r_max * 50.0f), 4, 52); };
        auto draw_ring = [&](float meters, COLORREF col, int width_px) {
            const int rr = ring_px(meters);
            HPEN rp = CreatePen(PS_SOLID, width_px, col);
            HGDIOBJ op_r = SelectObject(dc, rp);
            HGDIOBJ ob_r = SelectObject(dc, GetStockObject(NULL_BRUSH));
            Ellipse(dc, rcx - rr, rcy - rr, rcx + rr, rcy + rr);
            SelectObject(dc, op_r);
            SelectObject(dc, ob_r);
            DeleteObject(rp);
        };
        const COLORREF col_idle = RGB(68, 224, 134);  // GREEN = close / normal safe standing zone
        const COLORREF col_walk = RGB(74, 212, 255);  // CYAN = stepping back (walk)
        const COLORREF col_run  = RGB(248, 168, 52);  // ORANGE = far from camera (run)
        const COLORREF col_edge = RGB(236, 86, 86);   // RED = very far edge warning
        const COLORREF dim_walk = RGB(28, 52, 66);
        const COLORREF dim_run  = RGB(64, 46, 22);
        const COLORREF dim_edge = RGB(62, 28, 30);
        draw_ring(0.72f * r_sc, (snap.room_zone == 3) ? col_edge : dim_edge, (snap.room_zone == 3) ? 2 : 1);
        draw_ring(0.42f * r_sc, (snap.room_zone == 2) ? col_run  : dim_run,  (snap.room_zone == 2) ? 2 : 1);
        draw_ring(0.18f * r_sc, (snap.room_zone == 1) ? col_walk : (snap.room_zone == 0 ? col_idle : dim_walk), (snap.room_zone <= 1) ? 2 : 1);
        HPEN xhp = CreatePen(PS_SOLID, 1, RGB(44, 54, 74));
        HGDIOBJ op_x = SelectObject(dc, xhp);
        MoveToEx(dc, rcx - 50, rcy, nullptr); LineTo(dc, rcx + 50, rcy);
        MoveToEx(dc, rcx, rcy - 50, nullptr); LineTo(dc, rcx, rcy + 50);
        SelectObject(dc, op_x);
        DeleteObject(xhp);
        const float px_off = std::clamp(snap.room_lat_m / 1.0f, -1.0f, 1.0f) * 50.0f;
        const float py_off = -std::clamp(snap.room_depth_m / (0.85f * r_sc), -1.0f, 1.0f) * 50.0f;
        const int dpx = rcx + static_cast<int>(px_off);
        const int dpy = rcy + static_cast<int>(py_off);
        const COLORREF zcol = (snap.room_zone == 3) ? col_edge : ((snap.room_zone == 2) ? col_run : ((snap.room_zone == 1) ? col_walk : col_idle));
        HBRUSH dbr = CreateSolidBrush(zcol);
        HPEN dp = CreatePen(PS_SOLID, 1, RGB(255, 255, 255));
        HGDIOBJ ob_d = SelectObject(dc, dbr);
        HGDIOBJ op_d = SelectObject(dc, dp);
        Ellipse(dc, dpx - 5, dpy - 5, dpx + 5, dpy + 5);
        SelectObject(dc, ob_d);
        SelectObject(dc, op_d);
        DeleteObject(dbr);
        DeleteObject(dp);
        const char* zname = (snap.room_zone == 3) ? "EDGE" : ((snap.room_zone == 2) ? "RUN" : ((snap.room_zone == 1) ? "WALK" : "SAFE"));
        char zbuf[64];
        if (snap.room_scan_pct > 0 && snap.room_scan_pct < 100) {
            std::snprintf(zbuf, sizeof(zbuf), "SCAN %u%%", static_cast<unsigned>(snap.room_scan_pct));
        } else {
            std::snprintf(zbuf, sizeof(zbuf), "%s %.2fx %+.2fm", zname, r_sc, snap.room_depth_m);
        }
        draw_text_w(dc, to_wide(zbuf), {rad_box.left + 6, rad_box.top + 3, rad_box.right - 4, rad_box.top + 18},
                    zcol, font_mono_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    } else {
        draw_round_box(dc, cam_box, 8, RGB(18, 21, 32), kBorder);
        draw_text_w(dc,
                    snap.running ? L"Waiting for camera frames..." : L"Press START to begin tracking",
                    cam_box, kTextMuted, font_title_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
    RestoreDC(dc, saved_cam_clip);

    // 2. Interactive 3D mannequin pane (driven by outgoing JawPosePacketV2 bone quaternions)
    viewport3d_.render(dc, rig_box, snap.solved, dt_sec, font_body_, font_mono_);

    // 3. Right panel header & stats (controls sit y=200..480, live logger sits below)
    const int px = view_w + 14;
    const int pw = side_panel_width - 28;
    draw_text_w(dc, L"JAW Body Tracker", {px, 12, px + pw, 36}, kTextMain, font_title_,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    const bool is_err = snap.status_text.find("error") != std::string::npos ||
                        snap.status_text.find("Missing") != std::string::npos ||
                        snap.status_text.find("Failed") != std::string::npos ||
                        snap.status_text.find("Invalid") != std::string::npos;
    const COLORREF st_col = is_err ? kRed : (snap.track_status == TrackStatus::GraceHold ? kAmber : (snap.raw_pose.valid ? kGreen : kAmber));
    draw_text_w(dc, to_wide("Status: " + snap.status_text), {px, 38, px + pw, 62}, st_col, font_body_,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

    const RECT stats_box{px, 64, px + pw, 200};
    draw_round_box(dc, stats_box, 8, RGB(16, 19, 28), kBorder);

    const char* hl_str = snap.hands[0].valid ? (snap.hands[0].is_grabbing ? "GRAB" : "OPEN") : "--";
    const char* hr_str = snap.hands[1].valid ? (snap.hands[1].is_grabbing ? "GRAB" : "OPEN") : "--";
    char stats_buf[512];
    std::snprintf(stats_buf, sizeof(stats_buf),
                  "FPS:      %.1f  |  Infer: %.1f ms\n"
                  "Depth/Yaw:%+.2fm | %+.0f deg\n"
                  "Track:    %s  (raw %.2f)\n"
                  "Hands:    L=%s R=%s (Phone:%s)\n"
                  "Mic/Spk:  %.0f%% (%s)\n"
                  "UDP Sent: %llu (err %llu)\n"
                  "Calib:    %s  |  JAW2 + JAWH",
                  snap.fps,
                  snap.infer_ms,
                  snap.solved.depth_offset_m,
                  snap.solved.body_yaw_deg,
                  track_state_label(snap.track_status),
                  snap.raw_pose_conf,
                  hl_str, hr_str,
                  snap.phone_connected ? "ON" : "WAIT",
                  snap.speaking_level * 100.0f,
                  snap.mic_active ? "LIVE" : "OFF",
                  static_cast<unsigned long long>(snap.packets_sent),
                  static_cast<unsigned long long>(snap.send_errors),
                  snap.calibrated ? "YES" : "NO");
    draw_text_w(dc, to_wide(stats_buf), {stats_box.left + 10, stats_box.top + 8, stats_box.right - 10, stats_box.bottom - 8},
                kTextMain, font_mono_, DT_LEFT | DT_TOP | DT_END_ELLIPSIS);

    draw_text_w(dc, L"i was created to create.", {px, ch - 26, px + pw, ch - 8},
                kTextMuted, font_body_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    BitBlt(target_dc, 0, 0, cw, ch, dc, 0, 0, SRCCOPY);
}

} // namespace jaw
