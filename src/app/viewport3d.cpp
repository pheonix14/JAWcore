#include "app/viewport3d.hpp"

#include "core/math_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace jaw {

namespace {

struct ProjPt {
    float sx = 0.0f;
    float sy = 0.0f;
    float depth = 0.0f;
    bool visible = false;
};

struct DrawCmd {
    float depth = 0.0f;
    bool is_sphere = false;
    POINT p0{};
    POINT p1{};
    int radius = 4;
    COLORREF fill = RGB(120, 140, 200);
    COLORREF rim = RGB(220, 230, 255);
};

COLORREF shade_color(COLORREF base, float brightness) {
    const float k = std::clamp(brightness, 0.25f, 1.35f);
    const int r = std::clamp(static_cast<int>(GetRValue(base) * k), 0, 255);
    const int g = std::clamp(static_cast<int>(GetGValue(base) * k), 0, 255);
    const int b = std::clamp(static_cast<int>(GetBValue(base) * k), 0, 255);
    return RGB(r, g, b);
}

COLORREF action_accent(ActionState act) {
    switch (act) {
        case ActionState::Idle: return RGB(82, 114, 255);
        case ActionState::Walk: return RGB(42, 152, 255);
        case ActionState::Run: return RGB(40, 208, 116);
        case ActionState::Crouch: return RGB(245, 166, 35);
        case ActionState::Jump: return RGB(178, 98, 255);
    }
    return RGB(82, 114, 255);
}

void draw_capsule(HDC dc, POINT a, POINT b, int width, COLORREF fill, COLORREF outline) {
    HPEN pen_out = CreatePen(PS_SOLID, width + 2, outline);
    HGDIOBJ op = SelectObject(dc, pen_out);
    MoveToEx(dc, a.x, a.y, nullptr);
    LineTo(dc, b.x, b.y);
    SelectObject(dc, op);
    DeleteObject(pen_out);

    HPEN pen_in = CreatePen(PS_SOLID, width, fill);
    op = SelectObject(dc, pen_in);
    MoveToEx(dc, a.x, a.y, nullptr);
    LineTo(dc, b.x, b.y);
    SelectObject(dc, op);
    DeleteObject(pen_in);
}

void draw_sphere(HDC dc, POINT p, int r, COLORREF fill, COLORREF rim) {
    HBRUSH br = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, rim);
    HGDIOBJ ob = SelectObject(dc, br);
    HGDIOBJ op = SelectObject(dc, pen);
    Ellipse(dc, p.x - r, p.y - r, p.x + r, p.y + r);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(br);
    DeleteObject(pen);
}

} // namespace

void Viewport3D::reset_camera() {
    yaw_rad_ = 0.42f;
    pitch_rad_ = 0.20f;
    distance_ = 3.15f;
}

void Viewport3D::on_mouse_down(int x, int y, const RECT& viewport_rect) {
    POINT pt{x, y};
    if (PtInRect(&viewport_rect, pt)) {
        dragging_ = true;
        last_x_ = x;
        last_y_ = y;
    }
}

void Viewport3D::on_mouse_move(int x, int y) {
    if (!dragging_) return;
    const int dx = x - last_x_;
    const int dy = y - last_y_;
    last_x_ = x;
    last_y_ = y;
    yaw_rad_ -= static_cast<float>(dx) * 0.010f;
    pitch_rad_ = std::clamp(pitch_rad_ + static_cast<float>(dy) * 0.008f, -0.15f, 1.15f);
}

void Viewport3D::on_mouse_up() {
    dragging_ = false;
}

void Viewport3D::on_mouse_wheel(int delta) {
    distance_ = std::clamp(distance_ - static_cast<float>(delta) / 600.0f, 1.6f, 6.0f);
}

void Viewport3D::render(HDC dc, const RECT& rect, const SolvedPose& pose, float dt_sec, HFONT font_body, HFONT font_mono) {
    const int w = rect.right - rect.left;
    const int h = rect.bottom - rect.top;
    if (w < 64 || h < 64) return;

    // Clip all drawing cleanly to the 3D viewport box
    const int saved = SaveDC(dc);
    IntersectClipRect(dc, rect.left, rect.top, rect.right, rect.bottom);

    HBRUSH bg_br = CreateSolidBrush(RGB(12, 15, 24));
    FillRect(dc, &rect, bg_br);
    DeleteObject(bg_br);

    HPEN border_pen = CreatePen(PS_SOLID, 1, RGB(46, 56, 82));
    HGDIOBJ obp = SelectObject(dc, border_pen);
    HGDIOBJ obb = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, rect.left, rect.top, rect.right, rect.bottom);
    SelectObject(dc, obp);
    SelectObject(dc, obb);
    DeleteObject(border_pen);

    // Advance scrolling treadmill floor proportional to detected walk/run speed
    if (pose.valid && pose.gait.speed > 0.02f) {
        scroll_x_ += pose.gait.speed * 3.2f * std::clamp(dt_sec, 0.0f, 0.1f);
        if (scroll_x_ >= 1.0f) scroll_x_ -= std::floor(scroll_x_);
    }

    const Vec3 target{0.0f, 0.0f, 0.90f};
    const Vec3 cam_pos{
        target.x + distance_ * std::cos(pitch_rad_) * std::cos(yaw_rad_),
        target.y + distance_ * std::cos(pitch_rad_) * std::sin(yaw_rad_),
        target.z + distance_ * std::sin(pitch_rad_)
    };
    const Vec3 cam_fwd = normalize(target - cam_pos);
    const Vec3 cam_right = normalize(cross(cam_fwd, Vec3{0.0f, 0.0f, 1.0f}));
    const Vec3 cam_up = normalize(cross(cam_right, cam_fwd));

    const float cx = static_cast<float>(rect.left) + static_cast<float>(w) * 0.5f;
    const float cy = static_cast<float>(rect.top) + static_cast<float>(h) * 0.53f;
    const float focal = static_cast<float>(std::min(w, h)) * 1.18f;

    auto project = [&](const Vec3& p) -> ProjPt {
        const Vec3 rel = p - cam_pos;
        const float z = dot(rel, cam_fwd);
        if (z < 0.15f) return {};
        const float x = dot(rel, cam_right);
        const float y = dot(rel, cam_up);
        return {cx + (x / z) * focal, cy - (y / z) * focal, z, true};
    };

    // Draw perspective ground grid (scrolls backward along -X when running/walking)
    const float grid_half = 2.0f;
    const float step = 0.5f;
    const float offset_x = std::fmod(scroll_x_, step);
    HPEN grid_pen = CreatePen(PS_SOLID, 1, RGB(32, 40, 62));
    HPEN grid_axis_pen = CreatePen(PS_SOLID, 1, RGB(60, 82, 138));
    for (float y = -grid_half; y <= grid_half + 0.01f; y += step) {
        const ProjPt a = project({-grid_half, y, 0.0f});
        const ProjPt b = project({grid_half, y, 0.0f});
        if (!a.visible || !b.visible) continue;
        HGDIOBJ op = SelectObject(dc, std::fabs(y) < 0.01f ? grid_axis_pen : grid_pen);
        MoveToEx(dc, static_cast<int>(a.sx), static_cast<int>(a.sy), nullptr);
        LineTo(dc, static_cast<int>(b.sx), static_cast<int>(b.sy));
        SelectObject(dc, op);
    }
    for (float x = -grid_half; x <= grid_half + 0.01f; x += step) {
        const float gx = x - offset_x;
        if (gx < -grid_half || gx > grid_half) continue;
        const ProjPt a = project({gx, -grid_half, 0.0f});
        const ProjPt b = project({gx, grid_half, 0.0f});
        if (!a.visible || !b.visible) continue;
        HGDIOBJ op = SelectObject(dc, grid_pen);
        MoveToEx(dc, static_cast<int>(a.sx), static_cast<int>(a.sy), nullptr);
        LineTo(dc, static_cast<int>(b.sx), static_cast<int>(b.sy));
        SelectObject(dc, op);
    }
    DeleteObject(grid_pen);
    DeleteObject(grid_axis_pen);

    // Build mannequin joints from the EXACT outgoing bone_rotations[15] quaternions
    const Vec3 kDown{0.0f, 0.0f, -1.0f};
    const Vec3 kUp{0.0f, 0.0f, 1.0f};
    const Vec3 kForward{1.0f, 0.0f, 0.0f};
    const Vec3 kRight{0.0f, 1.0f, 0.0f};

    auto q_of = [&](BoneId id) -> Quat {
        return pose.valid ? normalize(pose.bone_rotations[static_cast<size_t>(id)]) : identity_quat();
    };

    const Vec3 q_pelvis_right = normalize(rotate_vec(q_of(BONE_PELVIS), kRight));
    const Vec3 q_pelvis_fwd = normalize(rotate_vec(q_of(BONE_PELVIS), kForward));
    const Vec3 spine_dir = normalize(rotate_vec(q_of(BONE_SPINE), kUp));
    const Vec3 head_dir = normalize(rotate_vec(q_of(BONE_HEAD), kUp));

    // Dynamic pelvis height: reacts to leg bend/crouch and subtle jump lift
    float leg_reach_l = -rotate_vec(q_of(BONE_THIGH_L), kDown).z * 0.42f -
                        rotate_vec(q_of(BONE_CALF_L), kDown).z * 0.41f;
    float leg_reach_r = -rotate_vec(q_of(BONE_THIGH_R), kDown).z * 0.42f -
                        rotate_vec(q_of(BONE_CALF_R), kDown).z * 0.41f;
    float pelvis_z = std::clamp(std::max(leg_reach_l, leg_reach_r) + 0.05f, 0.45f, 1.05f);
    if (pose.valid && pose.gait.action == ActionState::Jump) {
        pelvis_z += 0.16f;
    }

    const Vec3 pelvis{0.0f, 0.0f, pelvis_z};
    const Vec3 chest = pelvis + spine_dir * 0.47f;
    const Vec3 neck = chest + spine_dir * 0.06f;
    const Vec3 head = neck + head_dir * 0.17f;
    const Vec3 visor = head + normalize(rotate_vec(q_of(BONE_HEAD), kForward)) * 0.11f;

    const Vec3 shoulder_l = chest - q_pelvis_right * 0.19f;
    const Vec3 shoulder_r = chest + q_pelvis_right * 0.19f;
    const Vec3 elbow_l = shoulder_l + normalize(rotate_vec(q_of(BONE_UPPER_ARM_L), kDown)) * 0.28f;
    const Vec3 wrist_l = elbow_l + normalize(rotate_vec(q_of(BONE_LOWER_ARM_L), kDown)) * 0.25f;
    const Vec3 hand_l = wrist_l + normalize(rotate_vec(q_of(BONE_HAND_L), kDown)) * 0.09f;
    const Vec3 elbow_r = shoulder_r + normalize(rotate_vec(q_of(BONE_UPPER_ARM_R), kDown)) * 0.28f;
    const Vec3 wrist_r = elbow_r + normalize(rotate_vec(q_of(BONE_LOWER_ARM_R), kDown)) * 0.25f;
    const Vec3 hand_r = wrist_r + normalize(rotate_vec(q_of(BONE_HAND_R), kDown)) * 0.09f;

    const Vec3 hip_l = pelvis - q_pelvis_right * 0.105f;
    const Vec3 hip_r = pelvis + q_pelvis_right * 0.105f;
    const Vec3 knee_l = hip_l + normalize(rotate_vec(q_of(BONE_THIGH_L), kDown)) * 0.42f;
    const Vec3 ankle_l = knee_l + normalize(rotate_vec(q_of(BONE_CALF_L), kDown)) * 0.41f;
    const Vec3 foot_l = ankle_l + normalize(rotate_vec(q_of(BONE_FOOT_L), kForward)) * 0.14f;
    const Vec3 knee_r = hip_r + normalize(rotate_vec(q_of(BONE_THIGH_R), kDown)) * 0.42f;
    const Vec3 ankle_r = knee_r + normalize(rotate_vec(q_of(BONE_CALF_R), kDown)) * 0.41f;
    const Vec3 foot_r = ankle_r + normalize(rotate_vec(q_of(BONE_FOOT_R), kForward)) * 0.14f;

    // Ground drop shadow under pelvis
    const ProjPt sh = project({0.0f, 0.0f, 0.005f});
    if (sh.visible) {
        const int rx = static_cast<int>(0.28f * focal / sh.depth);
        const int ry = static_cast<int>(0.10f * focal / sh.depth);
        HBRUSH sbr = CreateSolidBrush(RGB(6, 8, 14));
        HPEN spen = CreatePen(PS_SOLID, 1, RGB(6, 8, 14));
        HGDIOBJ ob = SelectObject(dc, sbr);
        HGDIOBJ op = SelectObject(dc, spen);
        Ellipse(dc, static_cast<int>(sh.sx) - rx, static_cast<int>(sh.sy) - ry,
                static_cast<int>(sh.sx) + rx, static_cast<int>(sh.sy) + ry);
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(sbr);
        DeleteObject(spen);
    }

    const COLORREF accent = pose.valid ? action_accent(pose.gait.action) : RGB(84, 92, 118);
    const COLORREF body_col = pose.valid ? RGB(68, 92, 232) : RGB(76, 84, 108);
    const COLORREF limb_l_col = pose.valid ? RGB(58, 178, 224) : RGB(90, 98, 122);
    const COLORREF limb_r_col = pose.valid ? accent : RGB(90, 98, 122);
    const COLORREF outline = RGB(18, 22, 34);
    const Vec3 light_dir = normalize(Vec3{0.55f, 0.35f, 0.85f});

    std::vector<DrawCmd> cmds;
    cmds.reserve(32);

    auto add_seg = [&](const Vec3& a, const Vec3& b, float radius_m, COLORREF col) {
        const ProjPt pa = project(a);
        const ProjPt pb = project(b);
        if (!pa.visible || !pb.visible) return;
        const float avg_d = 0.5f * (pa.depth + pb.depth);
        const int px_w = std::max(3, static_cast<int>(radius_m * 2.0f * focal / avg_d));
        const Vec3 dir = normalize(b - a);
        const float lit = 0.72f + 0.38f * std::fabs(dot(dir, light_dir));
        cmds.push_back({avg_d, false,
                        {static_cast<LONG>(pa.sx), static_cast<LONG>(pa.sy)},
                        {static_cast<LONG>(pb.sx), static_cast<LONG>(pb.sy)},
                        px_w, shade_color(col, lit), outline});
    };

    auto add_joint = [&](const Vec3& p, float radius_m, COLORREF col, COLORREF rim) {
        const ProjPt pp = project(p);
        if (!pp.visible) return;
        const int px_r = std::max(3, static_cast<int>(radius_m * focal / pp.depth));
        cmds.push_back({pp.depth - 0.005f, true,
                        {static_cast<LONG>(pp.sx), static_cast<LONG>(pp.sy)},
                        {}, px_r, col, rim});
    };

    // Torso, pelvis, neck
    add_seg(hip_l, hip_r, 0.055f, body_col);
    add_seg(shoulder_l, shoulder_r, 0.060f, body_col);
    add_seg(pelvis, chest, 0.092f, body_col);
    add_seg(chest, neck, 0.042f, body_col);
    // Subtle forward chest arrow line showing pelvis facing direction
    add_seg(pelvis + q_pelvis_fwd * 0.02f, pelvis + q_pelvis_fwd * 0.22f, 0.012f, RGB(245, 176, 65));

    // Arms
    add_seg(shoulder_l, elbow_l, 0.042f, limb_l_col);
    add_seg(elbow_l, wrist_l, 0.036f, limb_l_col);
    add_seg(wrist_l, hand_l, 0.026f, limb_l_col);
    add_seg(shoulder_r, elbow_r, 0.042f, limb_r_col);
    add_seg(elbow_r, wrist_r, 0.036f, limb_r_col);
    add_seg(wrist_r, hand_r, 0.026f, limb_r_col);

    // Legs
    add_seg(hip_l, knee_l, 0.055f, limb_l_col);
    add_seg(knee_l, ankle_l, 0.046f, limb_l_col);
    add_seg(ankle_l, foot_l, 0.032f, limb_l_col);
    add_seg(hip_r, knee_r, 0.055f, limb_r_col);
    add_seg(knee_r, ankle_r, 0.046f, limb_r_col);
    add_seg(ankle_r, foot_r, 0.032f, limb_r_col);

    // Joints + Head + Forward visor strip
    add_joint(shoulder_l, 0.044f, RGB(230, 236, 250), outline);
    add_joint(shoulder_r, 0.044f, RGB(230, 236, 250), outline);
    add_joint(elbow_l, 0.034f, RGB(220, 228, 246), outline);
    add_joint(elbow_r, 0.034f, RGB(220, 228, 246), outline);
    add_joint(knee_l, 0.042f, RGB(220, 228, 246), outline);
    add_joint(knee_r, 0.042f, RGB(220, 228, 246), outline);
    add_joint(head, 0.115f, shade_color(body_col, 1.15f), RGB(220, 230, 255));
    add_joint(visor, 0.034f, RGB(240, 246, 255), accent);

    // Painter's algorithm: farthest first
    std::sort(cmds.begin(), cmds.end(),
              [](const DrawCmd& a, const DrawCmd& b) { return a.depth > b.depth; });

    for (const auto& c : cmds) {
        if (c.is_sphere) {
            draw_sphere(dc, c.p0, c.radius, c.fill, c.rim);
        } else {
            draw_capsule(dc, c.p0, c.p1, c.radius, c.fill, c.rim);
        }
    }

    // Mini XYZ axis gizmo in bottom-right corner (UE left-handed Z-up)
    const int gx = rect.right - 46;
    const int gy = rect.bottom - 42;
    auto draw_axis = [&](const Vec3& axis, COLORREF col, const wchar_t* lbl) {
        const float ax = dot(axis, cam_right) * 24.0f;
        const float ay = -dot(axis, cam_up) * 24.0f;
        HPEN ap = CreatePen(PS_SOLID, 2, col);
        HGDIOBJ op = SelectObject(dc, ap);
        MoveToEx(dc, gx, gy, nullptr);
        LineTo(dc, gx + static_cast<int>(ax), gy + static_cast<int>(ay));
        SelectObject(dc, op);
        DeleteObject(ap);
        HGDIOBJ of = SelectObject(dc, font_mono);
        SetTextColor(dc, col);
        SetBkMode(dc, TRANSPARENT);
        RECT lr{gx + static_cast<int>(ax * 1.25f) - 8, gy + static_cast<int>(ay * 1.25f) - 8,
                gx + static_cast<int>(ax * 1.25f) + 12, gy + static_cast<int>(ay * 1.25f) + 12};
        DrawTextW(dc, lbl, -1, &lr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        SelectObject(dc, of);
    };
    draw_axis({1.0f, 0.0f, 0.0f}, RGB(239, 68, 68), L"X");
    draw_axis({0.0f, 1.0f, 0.0f}, RGB(52, 211, 153), L"Y");
    draw_axis({0.0f, 0.0f, 1.0f}, RGB(96, 165, 250), L"Z");

    // Labels
    HGDIOBJ of = SelectObject(dc, font_body);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(230, 234, 245));
    RECT title_r{rect.left + 12, rect.top + 8, rect.right - 12, rect.top + 28};
    DrawTextW(dc, L"3D Mannequin (FK Bone Signal)", -1, &title_r, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    SetTextColor(dc, pose.valid ? accent : RGB(154, 163, 184));
    RECT sub_r{rect.left + 12, rect.top + 26, rect.right - 12, rect.top + 44};
    DrawTextW(dc, pose.valid ? L"Live rig active | Drag to orbit | Dbl-click reset"
                             : L"Idle rig | Start tracking to drive model",
              -1, &sub_r, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    SelectObject(dc, of);

    RestoreDC(dc, saved);
}

} // namespace jaw
