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

COLORREF action_color(ActionState act) {
    switch (act) {
        case ActionState::Idle: return RGB(72, 80, 102);
        case ActionState::Walk: return RGB(42, 132, 255);
        case ActionState::Run: return RGB(34, 197, 94);
        case ActionState::Crouch: return RGB(245, 158, 11);
        case ActionState::Jump: return RGB(168, 85, 247);
    }
    return RGB(72, 80, 102);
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
    font_title_ = CreateFontW(22, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                              DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    font_body_ = CreateFontW(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    font_badge_ = CreateFontW(18, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                              DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    font_mono_ = CreateFontW(13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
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

void RendererGDI::render(HDC target_dc, const RECT& client_rect, const UiSnapshot& snap, int side_panel_width) {
    const int cw = client_rect.right - client_rect.left;
    const int ch = client_rect.bottom - client_rect.top;
    if (cw <= 0 || ch <= 0) return;

    ensure_backbuffer(target_dc, cw, ch);
    HDC dc = mem_dc_;

    // Background split: video canvas on left, control panel on right
    const int view_w = std::max(100, cw - side_panel_width);
    RECT r_view{0, 0, view_w, ch};
    RECT r_panel{view_w, 0, cw, ch};
    fill_solid(dc, r_view, kBgCanvas);
    fill_solid(dc, r_panel, kBgPanel);

    // Subtle divider line
    HPEN div_pen = CreatePen(PS_SOLID, 1, kBorder);
    HGDIOBJ old_pen = SelectObject(dc, div_pen);
    MoveToEx(dc, view_w, 0, nullptr);
    LineTo(dc, view_w, ch);
    SelectObject(dc, old_pen);
    DeleteObject(div_pen);

    // Aspect-fit video region inside viewport
    const int pad = 16;
    const int avail_w = std::max(64, view_w - pad * 2);
    const int avail_h = std::max(64, ch - pad * 2 - 58);

    RECT vid_rect{pad, pad, pad + avail_w, pad + avail_h};
    if (snap.width > 0 && snap.height > 0 &&
        snap.rgb24.size() == static_cast<size_t>(snap.width * snap.height * 3)) {
        const float scale = std::min(static_cast<float>(avail_w) / static_cast<float>(snap.width),
                                     static_cast<float>(avail_h) / static_cast<float>(snap.height));
        const int draw_w = std::max(1, static_cast<int>(snap.width * scale));
        const int draw_h = std::max(1, static_cast<int>(snap.height * scale));
        const int ox = pad + (avail_w - draw_w) / 2;
        const int oy = pad + (avail_h - draw_h) / 2;
        vid_rect = {ox, oy, ox + draw_w, oy + draw_h};

        // Convert RGB24 -> BGR24 top-down DIB for StretchDIBits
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
        bmi.bmiHeader.biHeight = -snap.height; // top-down
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 24;
        bmi.bmiHeader.biCompression = BI_RGB;

        SetStretchBltMode(dc, HALFTONE);
        StretchDIBits(dc, ox, oy, draw_w, draw_h, 0, 0, snap.width, snap.height,
                      dib.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);

        auto to_px = [&](float lx, float ly) -> POINT {
            return {
                ox + static_cast<int>(lx * scale),
                oy + static_cast<int>(ly * scale)
            };
        };

        // Overlay person bounding box
        if (snap.raw_pose.valid) {
            const POINT p1 = to_px(snap.raw_pose.bbox_x1, snap.raw_pose.bbox_y1);
            const POINT p2 = to_px(snap.raw_pose.bbox_x2, snap.raw_pose.bbox_y2);
            HPEN box_pen = CreatePen(PS_DASH, 1, kAccent);
            HGDIOBJ op = SelectObject(dc, box_pen);
            HGDIOBJ ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
            Rectangle(dc, p1.x, p1.y, p2.x, p2.y);
            SelectObject(dc, op);
            SelectObject(dc, ob);
            DeleteObject(box_pen);

            // Overlay skeleton bones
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

            // Overlay joints
            for (int i = 0; i < kNumPoseLandmarks; ++i) {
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
    } else {
        draw_round_box(dc, vid_rect, 10, RGB(18, 21, 32), kBorder);
        draw_text_w(dc,
                    snap.running ? L"Waiting for camera frames..." : L"Press START to begin real-time body tracking",
                    vid_rect, kTextMuted, font_title_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }

    // Bottom live motion / speed strip inside video area
    const RECT strip{pad, ch - 52, view_w - pad, ch - 12};
    draw_round_box(dc, strip, 8, RGB(20, 24, 36), kBorder);

    const ActionState act = snap.solved.gait.action;
    const RECT badge{strip.left + 8, strip.top + 7, strip.left + 114, strip.bottom - 7};
    draw_round_box(dc, badge, 6, action_color(act), action_color(act));
    draw_text_w(dc, to_wide(action_name(act)), badge, RGB(255, 255, 255), font_badge_,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    // Speed progress bar
    const int bar_left = badge.right + 14;
    const int bar_right = std::min(bar_left + 210, static_cast<int>(strip.right) - 210);
    if (bar_right > bar_left + 30) {
        const RECT bar_bg{bar_left, strip.top + 13, bar_right, strip.bottom - 13};
        draw_round_box(dc, bar_bg, 6, RGB(34, 40, 58), kBorder);
        const float spd = std::clamp(snap.solved.gait.speed, 0.0f, 1.0f);
        if (spd > 0.01f) {
            const int fill_r = bar_left + static_cast<int>((bar_right - bar_left) * spd);
            const RECT bar_fg{bar_left + 1, strip.top + 14, std::max(bar_left + 6, fill_r), strip.bottom - 14};
            draw_round_box(dc, bar_fg, 5, action_color(act), action_color(act));
        }
    }

    char hud_buf[160];
    std::snprintf(hud_buf, sizeof(hud_buf),
                  "Speed: %.2f   Cadence: %.1f Hz   Lean: %.0f deg   Yaw: %.0f deg   Conf: %.0f%%",
                  snap.solved.gait.speed,
                  snap.solved.gait.cadence_hz,
                  snap.solved.gait.torso_lean_deg,
                  snap.solved.gait.facing_yaw_deg,
                  snap.raw_pose.confidence * 100.0f);
    const RECT hud_rect{std::max<LONG>(bar_right + 14, badge.right + 14), strip.top, strip.right - 12, strip.bottom};
    draw_text_w(dc, to_wide(hud_buf), hud_rect, kTextMain, font_body_,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

    // Side panel header and live telemetry (native controls sit below y=215)
    const int px = view_w + 16;
    const int pw = side_panel_width - 32;
    draw_text_w(dc, L"JAW Body Tracker", {px, 14, px + pw, 42}, kTextMain, font_title_,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    const bool is_err = snap.status_text.find("error") != std::string::npos ||
                        snap.status_text.find("Missing") != std::string::npos ||
                        snap.status_text.find("Failed") != std::string::npos ||
                        snap.status_text.find("Invalid") != std::string::npos;
    const COLORREF st_col = is_err ? kRed : (snap.raw_pose.valid ? kGreen : kAmber);
    draw_text_w(dc, to_wide("Status: " + snap.status_text), {px, 44, px + pw, 82}, st_col, font_body_,
                DT_LEFT | DT_TOP | DT_WORDBREAK);

    const RECT stats_box{px, 88, px + pw, 210};
    draw_round_box(dc, stats_box, 8, RGB(16, 19, 28), kBorder);

    char stats_buf[384];
    std::snprintf(stats_buf, sizeof(stats_buf),
                  "FPS:        %.1f\n"
                  "Inference:  %.1f ms (%s)\n"
                  "Provider:   %s\n"
                  "UDP Sent:   %llu (err %llu)\n"
                  "Calibrated: %s\n"
                  "Protocol:   JAW1 v1 (binary)",
                  snap.fps,
                  snap.infer_ms,
                  snap.used_detector ? "detect+pose" : "track",
                  snap.ep_name.empty() ? "Pending" : snap.ep_name.c_str(),
                  static_cast<unsigned long long>(snap.packets_sent),
                  static_cast<unsigned long long>(snap.send_errors),
                  snap.calibrated ? "YES" : "NO");
    draw_text_w(dc, to_wide(stats_buf), {stats_box.left + 10, stats_box.top + 8, stats_box.right - 10, stats_box.bottom - 8},
                kTextMain, font_mono_, DT_LEFT | DT_TOP);

    if (!snap.last_json.empty()) {
        const RECT jbox{px, ch - 134, px + pw, ch - 46};
        draw_round_box(dc, jbox, 6, RGB(14, 16, 24), kBorder);
        draw_text_w(dc, to_wide(snap.last_json), {jbox.left + 8, jbox.top + 6, jbox.right - 8, jbox.bottom - 6},
                    kTextMuted, font_mono_, DT_LEFT | DT_TOP | DT_WORDBREAK);
    }

    draw_text_w(dc, L"i was created to create.  |  Phase 1: Native C++", {px, ch - 34, px + pw, ch - 10},
                kTextMuted, font_body_, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    BitBlt(target_dc, 0, 0, cw, ch, dc, 0, 0, SRCCOPY);
}

} // namespace jaw
