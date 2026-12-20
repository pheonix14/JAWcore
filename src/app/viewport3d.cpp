#include "app/viewport3d.hpp"

#include "core/math_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cwchar>

namespace jaw {

namespace {

struct RGBf {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

struct Vert {
    Vec3 p{};
    Vec3 n{};
    RGBf base{};
    float sx = 0.0f;
    float sy = 0.0f;
    float cz = 0.0f;
    bool vis = false;
};

struct Tri {
    int a = 0;
    int b = 0;
    int c = 0;
    float spec = 0.12f;
    float rim = 0.25f;
    bool is_ink = false;
    bool is_cel = true;
};

struct ProjPt {
    float sx = 0.0f;
    float sy = 0.0f;
    float cz = 0.0f;
    bool vis = false;
};

inline uint32_t pack_bgra(float r, float g, float b) {
    const uint32_t ir = static_cast<uint32_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
    const uint32_t ig = static_cast<uint32_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
    const uint32_t ib = static_cast<uint32_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
    return (0xFFu << 24) | (ir << 16) | (ig << 8) | ib;
}

void build_basis(const Vec3& axis_dir, Vec3& out_u, Vec3& out_v, Vec3& out_w) {
    out_w = normalize(axis_dir);
    if (length_sq(out_w) < 1e-6f) out_w = {0.0f, 0.0f, 1.0f};
    const Vec3 ref = (std::fabs(out_w.x) < 0.85f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
    out_v = normalize(cross(out_w, ref));
    out_u = normalize(cross(out_v, out_w));
}

// Sculpted elliptical tapered loft (smooth anatomical segment between a and b)
void add_loft_segment(
    std::vector<Vert>& verts,
    std::vector<Tri>& tris,
    const Vec3& a,
    const Vec3& b,
    float rx0, float ry0,
    float rx1, float ry1,
    float mid_bulge,
    const RGBf& color,
    const Vec3* hint_fwd = nullptr,
    int segs = 12,
    int rings = 5,
    float spec = 0.14f,
    float rim = 0.25f,
    bool is_ink = false) {
    Vec3 axis = b - a;
    if (length_sq(axis) < 1e-7f) return;
    Vec3 w = normalize(axis);
    Vec3 u, v;
    if (hint_fwd && length_sq(*hint_fwd) > 1e-5f) {
        v = normalize(cross(w, *hint_fwd));
        if (length_sq(v) < 1e-5f) {
            build_basis(w, u, v, w);
        } else {
            u = normalize(cross(v, w));
        }
    } else {
        build_basis(w, u, v, w);
    }

    const int base_idx = static_cast<int>(verts.size());
    for (int ri = 0; ri <= rings; ++ri) {
        const float t = static_cast<float>(ri) / static_cast<float>(rings);
        const Vec3 center = a + axis * t;
        const float bulge = 1.0f + mid_bulge * std::sin(kPi * t);
        const float cap = (ri == 0 || ri == rings) ? 0.68f : 1.0f;
        const float rx = (rx0 + (rx1 - rx0) * t) * bulge * cap;
        const float ry = (ry0 + (ry1 - ry0) * t) * bulge * cap;
        const float nz_bias = (ri == 0) ? -0.35f : ((ri == rings) ? 0.35f : 0.0f);

        for (int si = 0; si < segs; ++si) {
            const float ang = (2.0f * kPi * static_cast<float>(si)) / static_cast<float>(segs);
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            const Vec3 p = center + u * (ca * rx) + v * (sa * ry);
            const Vec3 n = normalize(u * (ca / std::max(0.004f, rx)) +
                                     v * (sa / std::max(0.004f, ry)) +
                                     w * nz_bias);
            verts.push_back({p, n, color});
        }
    }

    for (int ri = 0; ri < rings; ++ri) {
        const int r0 = base_idx + ri * segs;
        const int r1 = base_idx + (ri + 1) * segs;
        for (int si = 0; si < segs; ++si) {
            const int sn = (si + 1) % segs;
            tris.push_back({r0 + si, r0 + sn, r1 + si, spec, rim, is_ink, !is_ink});
            tris.push_back({r0 + sn, r1 + sn, r1 + si, spec, rim, is_ink, !is_ink});
        }
    }

    const int bot_c = static_cast<int>(verts.size());
    verts.push_back({a, w * -1.0f, color});
    const int top_c = static_cast<int>(verts.size());
    verts.push_back({b, w, color});
    for (int si = 0; si < segs; ++si) {
        const int sn = (si + 1) % segs;
        tris.push_back({bot_c, base_idx + sn, base_idx + si, spec, rim, is_ink, !is_ink});
        const int top_r = base_idx + rings * segs;
        tris.push_back({top_c, top_r + si, top_r + sn, spec, rim, is_ink, !is_ink});
    }
}

void add_ellipsoid(
    std::vector<Vert>& verts,
    std::vector<Tri>& tris,
    const Vec3& center,
    const Vec3& ax,
    const Vec3& ay,
    const Vec3& az,
    float rx, float ry, float rz,
    const RGBf& color,
    float jaw_taper = 0.0f,
    int lat = 10,
    int lon = 14,
    float spec = 0.14f,
    float rim = 0.25f,
    bool is_ink = false) {
    const int base = static_cast<int>(verts.size());
    for (int i = 0; i <= lat; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(lat);
        const float phi = (v - 0.5f) * kPi;
        const float cp = std::cos(phi);
        const float sp = std::sin(phi);
        // Sharp anime V-jaw taper on lower hemisphere of the head
        const float taper = (jaw_taper > 0.0f && sp < 0.0f) ? std::max(0.28f, 1.0f + jaw_taper * sp) : 1.0f;
        const float chin_fwd = (jaw_taper > 0.0f && sp < 0.0f && sp > -0.85f) ? (-sp * 0.024f) : 0.0f;
        for (int j = 0; j < lon; ++j) {
            const float th = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(lon);
            const float ct = std::cos(th);
            const float st = std::sin(th);
            const float lx = (cp * ct) * rx * taper + (ct > 0.0f ? chin_fwd * ct : 0.0f);
            const float ly = (cp * st) * ry * taper;
            const float lz = sp * rz;
            const Vec3 p = center + ax * lx + ay * ly + az * lz;
            const Vec3 n = normalize(ax * (cp * ct / rx) + ay * (cp * st / ry) + az * (sp / rz));
            verts.push_back({p, n, color});
        }
    }
    for (int i = 0; i < lat; ++i) {
        for (int j = 0; j < lon; ++j) {
            const int jn = (j + 1) % lon;
            const int a = base + i * lon + j;
            const int b = base + i * lon + jn;
            const int c = base + (i + 1) * lon + j;
            const int d = base + (i + 1) * lon + jn;
            tris.push_back({a, b, c, spec, rim, is_ink, !is_ink});
            tris.push_back({b, d, c, spec, rim, is_ink, !is_ink});
        }
    }
}

// Sharp tapered hair lock (root -> point) matching messy jet-black anime bangs & side locks
void add_hair_spike(
    std::vector<Vert>& verts,
    std::vector<Tri>& tris,
    const Vec3& root,
    const Vec3& tip,
    const Vec3& head_f,
    float w_root,
    float d_root,
    const RGBf& color) {
    Vec3 axis = tip - root;
    if (length_sq(axis) < 1e-6f) return;
    Vec3 w = normalize(axis);
    Vec3 side = normalize(cross(w, head_f));
    if (length_sq(side) < 1e-5f) side = normalize(cross(w, Vec3{0.0f, 1.0f, 0.0f}));
    Vec3 thick = normalize(cross(side, w));

    const int base = static_cast<int>(verts.size());
    const Vec3 mid = root + axis * 0.48f + head_f * 0.008f;
    const Vec3 n0 = normalize(thick);
    verts.push_back({root + side * w_root + thick * d_root, n0, color});
    verts.push_back({root - side * w_root + thick * d_root, n0, color});
    verts.push_back({root - thick * d_root, thick * -1.0f, color});

    verts.push_back({mid + side * (w_root * 0.65f) + thick * (d_root * 0.7f), n0, color});
    verts.push_back({mid - side * (w_root * 0.65f) + thick * (d_root * 0.7f), n0, color});
    verts.push_back({mid - thick * (d_root * 0.6f), thick * -1.0f, color});

    const int tip_i = static_cast<int>(verts.size());
    verts.push_back({tip, normalize(w + thick * 0.35f), color});

    for (int i = 0; i < 3; ++i) {
        const int ni = (i + 1) % 3;
        tris.push_back({base + i, base + ni, base + 3 + i, 0.25f, 0.35f, false, true});
        tris.push_back({base + ni, base + 3 + ni, base + 3 + i, 0.25f, 0.35f, false, true});
        tris.push_back({base + 3 + i, base + 3 + ni, tip_i, 0.25f, 0.35f, false, true});
    }
}

void draw_line_buf(std::vector<uint32_t>& buf, int w, int h, int x0, int y0, int x1, int y1, uint32_t col) {
    int dx = std::abs(x1 - x0);
    int dy = -std::abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1;
    int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (int steps = 0; steps < w + h + 4; ++steps) {
        if (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h) {
            buf[static_cast<size_t>(y0) * w + x0] = col;
        }
        if (x0 == x1 && y0 == y1) break;
        const int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

} // namespace

void Viewport3D::reset_camera() {
    yaw_rad_ = 0.22f;
    pitch_rad_ = 0.10f;
    distance_ = 2.85f;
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
    distance_ = std::clamp(distance_ - static_cast<float>(delta) / 600.0f, 1.4f, 6.0f);
}

void Viewport3D::render(HDC dc, const RECT& rect, const SolvedPose& pose, float dt_sec, HFONT font_body, HFONT font_mono) {
    const int w = rect.right - rect.left;
    const int h = rect.bottom - rect.top;
    if (w < 64 || h < 64) return;

    if (fb_w_ != w || fb_h_ != h) {
        fb_w_ = w;
        fb_h_ = h;
        color_buf_.assign(static_cast<size_t>(w * h), 0);
        z_buf_.assign(static_cast<size_t>(w * h), 1e9f);
    }

    // Soft bright-to-slate studio backdrop so jet-black hair & manhwa contours pop clearly
    for (int y = 0; y < h; ++y) {
        const float t = static_cast<float>(y) / static_cast<float>(h);
        const uint32_t bg = pack_bgra(0.11f + 0.04f * t, 0.13f + 0.05f * t, 0.19f + 0.06f * t);
        std::fill(color_buf_.begin() + static_cast<size_t>(y) * w,
                  color_buf_.begin() + static_cast<size_t>(y + 1) * w, bg);
    }
    std::fill(z_buf_.begin(), z_buf_.end(), 1e9f);

    scroll_x_ = 0.0f;
    const float safe_dt = std::isfinite(dt_sec) ? std::clamp(dt_sec, 0.001f, 0.10f) : (1.0f / 30.0f);

    const float root_x_target = pose.valid ? std::clamp(pose.depth_offset_m, -0.80f, 0.80f) : 0.0f;
    root_x_smoothed_ += (root_x_target - root_x_smoothed_) * (1.0f - std::exp(-8.0f * safe_dt));

    const Vec3 target{0.0f, 0.0f, 1.00f};
    const Vec3 cam_pos{
        target.x + distance_ * std::cos(pitch_rad_) * std::cos(yaw_rad_),
        target.y + distance_ * std::cos(pitch_rad_) * std::sin(yaw_rad_),
        target.z + distance_ * std::sin(pitch_rad_)
    };
    const Vec3 cam_fwd = normalize(target - cam_pos);
    // UE left-handed Z-up screen basis: +Y (character right) maps to viewer-LEFT when facing +X front
    const Vec3 cam_right = normalize(cross(Vec3{0.0f, 0.0f, 1.0f}, cam_fwd));
    const Vec3 cam_up = normalize(cross(cam_fwd, cam_right));

    const float cx = static_cast<float>(w) * 0.5f;
    const float cy = static_cast<float>(h) * 0.52f;
    const float focal = static_cast<float>(std::min(w, h)) * 1.22f;

    auto project = [&](const Vec3& p) -> ProjPt {
        const Vec3 rel = p - cam_pos;
        const float cz = dot(rel, cam_fwd);
        if (cz < 0.18f) return {};
        return {cx + (dot(rel, cam_right) / cz) * focal,
                cy - (dot(rel, cam_up) / cz) * focal,
                cz, true};
    };

    // Studio floor grid with depth markers
    const float grid_half = 1.75f;
    const float step = 0.5f;
    for (float y = -grid_half; y <= grid_half + 0.01f; y += step) {
        const ProjPt a = project({-grid_half, y, 0.0f});
        const ProjPt b = project({grid_half, y, 0.0f});
        if (!a.vis || !b.vis) continue;
        draw_line_buf(color_buf_, w, h,
                      static_cast<int>(a.sx), static_cast<int>(a.sy),
                      static_cast<int>(b.sx), static_cast<int>(b.sy),
                      std::fabs(y) < 0.01f ? pack_bgra(0.32f, 0.42f, 0.68f) : pack_bgra(0.18f, 0.22f, 0.33f));
    }
    for (float x = -grid_half; x <= grid_half + 0.01f; x += step) {
        const ProjPt a = project({x, -grid_half, 0.0f});
        const ProjPt b = project({x, grid_half, 0.0f});
        if (!a.vis || !b.vis) continue;
        draw_line_buf(color_buf_, w, h,
                      static_cast<int>(a.sx), static_cast<int>(a.sy),
                      static_cast<int>(b.sx), static_cast<int>(b.sy),
                      std::fabs(x) < 0.01f ? pack_bgra(0.28f, 0.34f, 0.54f) : pack_bgra(0.18f, 0.22f, 0.33f));
    }

    // Ground contact shadow
    const ProjPt sh_c = project({root_x_smoothed_, 0.0f, 0.002f});
    if (sh_c.vis) {
        const float rx_px = std::max(8.0f, 0.30f * focal / sh_c.cz);
        const float ry_px = std::max(4.0f, 0.11f * focal / sh_c.cz);
        const int x0 = std::max(0, static_cast<int>(sh_c.sx - rx_px));
        const int x1 = std::min(w - 1, static_cast<int>(sh_c.sx + rx_px));
        const int y0 = std::max(0, static_cast<int>(sh_c.sy - ry_px));
        const int y1 = std::min(h - 1, static_cast<int>(sh_c.sy + ry_px));
        for (int py = y0; py <= y1; ++py) {
            const float ny = (static_cast<float>(py) - sh_c.sy) / ry_px;
            for (int px = x0; px <= x1; ++px) {
                const float nx = (static_cast<float>(px) - sh_c.sx) / rx_px;
                const float d2 = nx * nx + ny * ny;
                if (d2 >= 1.0f) continue;
                const float shade = 0.42f + 0.58f * d2;
                uint32_t& dst = color_buf_[static_cast<size_t>(py) * w + px];
                dst = pack_bgra(((dst >> 16) & 0xFF) * shade / 255.0f,
                                ((dst >> 8) & 0xFF) * shade / 255.0f,
                                (dst & 0xFF) * shade / 255.0f);
            }
        }
    }

    // Exact bone frame from outgoing quaternions
    const Vec3 kDown{0.0f, 0.0f, -1.0f};
    const Vec3 kUp{0.0f, 0.0f, 1.0f};
    const Vec3 kForward{1.0f, 0.0f, 0.0f};
    const Vec3 kRight{0.0f, 1.0f, 0.0f};

    auto q_of = [&](BoneId id) -> Quat {
        return pose.valid ? normalize(pose.bone_rotations[static_cast<size_t>(id)]) : identity_quat();
    };

    const Vec3 pelvis_r = normalize(rotate_vec(q_of(BONE_PELVIS), kRight));
    const Vec3 pelvis_f = normalize(rotate_vec(q_of(BONE_PELVIS), kForward));
    const Vec3 spine_up = normalize(rotate_vec(q_of(BONE_SPINE), kUp));
    const Vec3 spine_f = normalize(rotate_vec(q_of(BONE_SPINE), kForward));
    const Vec3 head_up = normalize(rotate_vec(q_of(BONE_HEAD), kUp));
    const Vec3 head_f = normalize(rotate_vec(q_of(BONE_HEAD), kForward));
    const Vec3 head_r = normalize(cross(head_up, head_f));

    // Tall athletic manhwa proportions (~1.84m)
    float leg_reach_l = -rotate_vec(q_of(BONE_THIGH_L), kDown).z * 0.46f -
                        rotate_vec(q_of(BONE_CALF_L), kDown).z * 0.44f;
    float leg_reach_r = -rotate_vec(q_of(BONE_THIGH_R), kDown).z * 0.46f -
                        rotate_vec(q_of(BONE_CALF_R), kDown).z * 0.44f;
    const float pelvis_z_target = std::clamp(std::max(leg_reach_l, leg_reach_r) + 0.06f, 0.50f, 1.04f);
    pelvis_z_smoothed_ += (pelvis_z_target - pelvis_z_smoothed_) * (1.0f - std::exp(-10.0f * safe_dt));

    const Vec3 pelvis{root_x_smoothed_, 0.0f, pelvis_z_smoothed_};
    const Vec3 waist = pelvis + spine_up * 0.14f;
    const Vec3 chest = pelvis + spine_up * 0.44f;
    const Vec3 neck_base = chest + spine_up * 0.055f;
    const Vec3 neck_top = neck_base + head_up * 0.10f;
    const Vec3 head_c = neck_top + head_up * 0.098f;

    const Vec3 shoulder_l = chest - pelvis_r * 0.225f;
    const Vec3 shoulder_r = chest + pelvis_r * 0.225f;
    const Vec3 elbow_l = shoulder_l + normalize(rotate_vec(q_of(BONE_UPPER_ARM_L), kDown)) * 0.30f;
    const Vec3 wrist_l = elbow_l + normalize(rotate_vec(q_of(BONE_LOWER_ARM_L), kDown)) * 0.27f;
    const Vec3 hand_l = wrist_l + normalize(rotate_vec(q_of(BONE_HAND_L), kDown)) * 0.10f;
    const Vec3 elbow_r = shoulder_r + normalize(rotate_vec(q_of(BONE_UPPER_ARM_R), kDown)) * 0.30f;
    const Vec3 wrist_r = elbow_r + normalize(rotate_vec(q_of(BONE_LOWER_ARM_R), kDown)) * 0.27f;
    const Vec3 hand_r = wrist_r + normalize(rotate_vec(q_of(BONE_HAND_R), kDown)) * 0.10f;

    const Vec3 hip_l = pelvis - pelvis_r * 0.105f;
    const Vec3 hip_r = pelvis + pelvis_r * 0.105f;
    const Vec3 knee_l = hip_l + normalize(rotate_vec(q_of(BONE_THIGH_L), kDown)) * 0.46f;
    const Vec3 ankle_l = knee_l + normalize(rotate_vec(q_of(BONE_CALF_L), kDown)) * 0.44f;
    const Vec3 foot_l_fwd = normalize(rotate_vec(q_of(BONE_FOOT_L), kForward));
    const Vec3 knee_r = hip_r + normalize(rotate_vec(q_of(BONE_THIGH_R), kDown)) * 0.46f;
    const Vec3 ankle_r = knee_r + normalize(rotate_vec(q_of(BONE_CALF_R), kDown)) * 0.44f;
    const Vec3 foot_r_fwd = normalize(rotate_vec(q_of(BONE_FOOT_R), kForward));

    // Exact palette matched to user's manhwa reference image:
    // fair warm peach skin, jet-black messy hair, dark charcoal denim jeans, subtle ink line art
    const RGBf col_skin{0.94f, 0.80f, 0.72f};
    const RGBf col_skin_shade{0.82f, 0.65f, 0.56f};
    const RGBf col_hair{0.07f, 0.07f, 0.09f};
    const RGBf col_jeans{0.23f, 0.26f, 0.29f};
    const RGBf col_jeans_band{0.18f, 0.21f, 0.24f};
    const RGBf col_ink{0.08f, 0.06f, 0.07f};
    const RGBf col_eye_white{0.97f, 0.96f, 0.96f};
    const RGBf col_iris{0.28f, 0.22f, 0.18f};
    const RGBf col_button{0.10f, 0.12f, 0.14f};

    std::vector<Vert> verts;
    std::vector<Tri> tris;
    verts.reserve(2400);
    tris.reserve(4200);

    // --- Dark charcoal denim jeans (pelvis, waistband, button, pockets, legs) ---
    add_ellipsoid(verts, tris, pelvis - spine_up * 0.01f, pelvis_f, pelvis_r, spine_up, 0.118f, 0.158f, 0.115f, col_jeans, 0.0f, 9, 14, 0.06f, 0.18f);
    // Jeans waistband belt strip + center front button
    add_loft_segment(verts, tris, pelvis + spine_up * 0.055f, pelvis + spine_up * 0.102f, 0.114f, 0.154f, 0.110f, 0.148f, 0.0f, col_jeans_band, &pelvis_f, 14, 2, 0.08f, 0.20f);
    add_ellipsoid(verts, tris, pelvis + spine_up * 0.078f + pelvis_f * 0.112f, pelvis_f, pelvis_r, spine_up, 0.011f, 0.013f, 0.013f, col_button, 0.0f, 5, 8, 0.35f, 0.20f, true);
    // Subtle fly seam line
    add_loft_segment(verts, tris, pelvis + spine_up * 0.065f + pelvis_f * 0.115f, pelvis - spine_up * 0.05f + pelvis_f * 0.112f, 0.004f, 0.004f, 0.004f, 0.004f, 0.0f, col_ink, &pelvis_f, 4, 2, 0.0f, 0.0f, true);

    // --- Shirtless muscular athletic torso (broad V-taper, pecs, abs, collarbones, obliques) ---
    add_loft_segment(verts, tris, pelvis + spine_up * 0.095f, waist + spine_up * 0.08f, 0.104f, 0.138f, 0.106f, 0.142f, 0.0f, col_skin, &spine_f, 14, 4, 0.16f, 0.28f);
    add_loft_segment(verts, tris, waist + spine_up * 0.06f, chest + spine_up * 0.03f, 0.106f, 0.146f, 0.128f, 0.215f, 0.07f, col_skin, &spine_f, 16, 6, 0.18f, 0.30f);

    // Sculpted left & right pectorals (broad chest definition matching reference)
    add_ellipsoid(verts, tris, chest - pelvis_r * 0.092f + spine_f * 0.088f - spine_up * 0.025f, spine_f, pelvis_r, spine_up, 0.060f, 0.095f, 0.072f, col_skin, 0.0f, 8, 10, 0.22f, 0.26f);
    add_ellipsoid(verts, tris, chest + pelvis_r * 0.092f + spine_f * 0.088f - spine_up * 0.025f, spine_f, pelvis_r, spine_up, 0.060f, 0.095f, 0.072f, col_skin, 0.0f, 8, 10, 0.22f, 0.26f);
    // Subtle sternum / pec contour lines + clavicles
    add_loft_segment(verts, tris, chest + spine_f * 0.132f - spine_up * 0.005f, chest + spine_f * 0.130f - spine_up * 0.090f, 0.003f, 0.003f, 0.003f, 0.003f, 0.0f, col_ink, &spine_f, 4, 2, 0.0f, 0.0f, true);
    add_loft_segment(verts, tris, chest + spine_f * 0.115f + spine_up * 0.032f - pelvis_r * 0.015f, shoulder_l + spine_f * 0.060f + spine_up * 0.028f, 0.003f, 0.003f, 0.003f, 0.003f, 0.0f, col_skin_shade, &spine_f, 4, 2, 0.0f, 0.0f, true);
    add_loft_segment(verts, tris, chest + spine_f * 0.115f + spine_up * 0.032f + pelvis_r * 0.015f, shoulder_r + spine_f * 0.060f + spine_up * 0.028f, 0.003f, 0.003f, 0.003f, 0.003f, 0.0f, col_skin_shade, &spine_f, 4, 2, 0.0f, 0.0f, true);

    // Sculpted 6-pack abs relief pads
    for (int row = 0; row < 3; ++row) {
        const float az = -0.11f - static_cast<float>(row) * 0.072f;
        const float scale = 1.0f - static_cast<float>(row) * 0.08f;
        add_ellipsoid(verts, tris, chest + spine_up * az + spine_f * 0.096f - pelvis_r * 0.038f, spine_f, pelvis_r, spine_up, 0.028f, 0.038f * scale, 0.030f, col_skin, 0.0f, 5, 7, 0.18f, 0.15f);
        add_ellipsoid(verts, tris, chest + spine_up * az + spine_f * 0.096f + pelvis_r * 0.038f, spine_f, pelvis_r, spine_up, 0.028f, 0.038f * scale, 0.030f, col_skin, 0.0f, 5, 7, 0.18f, 0.15f);
    }

    // Athletic traps + broad deltoid shoulder caps
    add_loft_segment(verts, tris, shoulder_l + spine_up * 0.02f, neck_base - pelvis_r * 0.045f + spine_up * 0.01f, 0.045f, 0.048f, 0.036f, 0.040f, 0.05f, col_skin, &spine_f, 8, 3, 0.14f, 0.20f);
    add_loft_segment(verts, tris, shoulder_r + spine_up * 0.02f, neck_base + pelvis_r * 0.045f + spine_up * 0.01f, 0.045f, 0.048f, 0.036f, 0.040f, 0.05f, col_skin, &spine_f, 8, 3, 0.14f, 0.20f);
    add_ellipsoid(verts, tris, shoulder_l, spine_f, pelvis_r, spine_up, 0.068f, 0.072f, 0.068f, col_skin, 0.0f, 8, 10, 0.18f, 0.26f);
    add_ellipsoid(verts, tris, shoulder_r, spine_f, pelvis_r, spine_up, 0.068f, 0.072f, 0.068f, col_skin, 0.0f, 8, 10, 0.18f, 0.26f);

    // --- Athletic neck + Sharp manhwa jawline head ---
    add_loft_segment(verts, tris, neck_base, neck_top, 0.060f, 0.062f, 0.052f, 0.052f, -0.04f, col_skin, &head_f, 12, 3, 0.14f, 0.22f);
    add_ellipsoid(verts, tris, head_c, head_f, head_r, head_up, 0.098f, 0.084f, 0.114f, col_skin, 0.42f, 12, 16, 0.14f, 0.24f);
    // Ears
    add_ellipsoid(verts, tris, head_c - head_r * 0.084f, head_f, head_r, head_up, 0.015f, 0.012f, 0.026f, col_skin, 0.0f, 5, 6, 0.08f, 0.16f);
    add_ellipsoid(verts, tris, head_c + head_r * 0.084f, head_f, head_r, head_up, 0.015f, 0.012f, 0.026f, col_skin, 0.0f, 5, 6, 0.08f, 0.16f);

    // Minimal manhwa facial features (neutral mouth, sharp brows, eyes, nose bridge - not face-tracked)
    for (float side : {-1.0f, 1.0f}) {
        const Vec3 eye_c = head_c + head_f * 0.090f + head_r * (side * 0.030f) + head_up * 0.008f;
        add_ellipsoid(verts, tris, eye_c, head_f, head_r, head_up, 0.010f, 0.018f, 0.008f, col_eye_white, 0.0f, 4, 6, 0.0f, 0.0f, true);
        add_ellipsoid(verts, tris, eye_c + head_f * 0.006f, head_f, head_r, head_up, 0.008f, 0.009f, 0.008f, col_iris, 0.0f, 4, 6, 0.1f, 0.0f, true);
        // Dark brow line
        add_loft_segment(verts, tris,
                         eye_c + head_up * 0.019f - head_r * (side * 0.016f),
                         eye_c + head_up * 0.022f + head_r * (side * 0.018f),
                         0.004f, 0.004f, 0.003f, 0.003f, 0.0f, col_hair, &head_f, 4, 2, 0.0f, 0.0f, true);
    }
    // Nose bridge + neutral mouth line
    add_loft_segment(verts, tris,
                     head_c + head_f * 0.098f + head_up * 0.002f,
                     head_c + head_f * 0.106f - head_up * 0.024f,
                     0.004f, 0.004f, 0.003f, 0.003f, 0.0f, col_skin_shade, &head_f, 4, 2, 0.0f, 0.0f, true);
    add_loft_segment(verts, tris,
                     head_c + head_f * 0.094f - head_up * 0.048f - head_r * 0.017f,
                     head_c + head_f * 0.094f - head_up * 0.048f + head_r * 0.017f,
                     0.003f, 0.003f, 0.003f, 0.003f, 0.0f, col_ink, &head_f, 4, 2, 0.0f, 0.0f, true);

    // --- Messy layered jet-black manhwa hair (crown + back + bangs + side framing locks) ---
    add_ellipsoid(verts, tris, head_c + head_up * 0.036f - head_f * 0.016f, head_f, head_r, head_up, 0.112f, 0.102f, 0.096f, col_hair, 0.0f, 10, 14, 0.25f, 0.35f);
    add_ellipsoid(verts, tris, head_c - head_f * 0.048f - head_up * 0.010f, head_f, head_r, head_up, 0.072f, 0.094f, 0.092f, col_hair, 0.0f, 8, 12, 0.22f, 0.30f);

    // Front bangs sweeping over eyebrows
    const Vec3 crown = head_c + head_up * 0.112f + head_f * 0.020f;
    for (int bi = -3; bi <= 3; ++bi) {
        const float f = static_cast<float>(bi) / 3.0f;
        const float drop = (bi % 2 == 0) ? 0.092f : 0.106f;
        const Vec3 root = crown + head_r * (f * 0.058f) + head_f * 0.048f;
        const Vec3 tip = root + head_f * (0.042f - std::fabs(f) * 0.016f) - head_up * drop + head_r * (f * 0.022f);
        add_hair_spike(verts, tris, root, tip, head_f, 0.022f, 0.014f, col_hair);
    }
    // Framing side locks + nape spikes
    for (float side : {-1.0f, 1.0f}) {
        add_hair_spike(verts, tris,
                       head_c + head_up * 0.068f + head_r * (side * 0.078f) + head_f * 0.024f,
                       head_c - head_up * 0.058f + head_r * (side * 0.092f) + head_f * 0.042f,
                       head_f, 0.024f, 0.018f, col_hair);
        add_hair_spike(verts, tris,
                       head_c + head_up * 0.055f + head_r * (side * 0.088f) - head_f * 0.010f,
                       head_c - head_up * 0.068f + head_r * (side * 0.095f) - head_f * 0.008f,
                       head_f, 0.026f, 0.020f, col_hair);
    }

    // --- Muscular bare arms & sculpted hands ---
    add_loft_segment(verts, tris, shoulder_l, elbow_l, 0.056f, 0.054f, 0.044f, 0.044f, 0.14f, col_skin, nullptr, 12, 5, 0.18f, 0.28f);
    add_loft_segment(verts, tris, elbow_l, wrist_l, 0.043f, 0.042f, 0.031f, 0.028f, 0.11f, col_skin, nullptr, 10, 4, 0.18f, 0.26f);
    add_loft_segment(verts, tris, wrist_l, hand_l, 0.030f, 0.018f, 0.024f, 0.014f, 0.16f, col_skin, &spine_f, 8, 3, 0.16f, 0.24f);

    add_loft_segment(verts, tris, shoulder_r, elbow_r, 0.056f, 0.054f, 0.044f, 0.044f, 0.14f, col_skin, nullptr, 12, 5, 0.18f, 0.28f);
    add_loft_segment(verts, tris, elbow_r, wrist_r, 0.043f, 0.042f, 0.031f, 0.028f, 0.11f, col_skin, nullptr, 10, 4, 0.18f, 0.26f);
    add_loft_segment(verts, tris, wrist_r, hand_r, 0.030f, 0.018f, 0.024f, 0.014f, 0.16f, col_skin, &spine_f, 8, 3, 0.16f, 0.24f);

    // --- Dark charcoal denim jeans legs & barefoot/dark boots ---
    add_loft_segment(verts, tris, hip_l, knee_l, 0.082f, 0.078f, 0.058f, 0.056f, 0.08f, col_jeans, nullptr, 12, 5, 0.06f, 0.20f);
    add_loft_segment(verts, tris, knee_l, ankle_l, 0.056f, 0.055f, 0.042f, 0.040f, 0.08f, col_jeans, nullptr, 12, 4, 0.06f, 0.20f);
    add_loft_segment(verts, tris, ankle_l - foot_l_fwd * 0.035f - kUp * 0.028f, ankle_l + foot_l_fwd * 0.145f - kUp * 0.034f,
                     0.034f, 0.040f, 0.022f, 0.044f, 0.05f, col_skin, &kUp, 10, 3, 0.14f, 0.20f);

    add_loft_segment(verts, tris, hip_r, knee_r, 0.082f, 0.078f, 0.058f, 0.056f, 0.08f, col_jeans, nullptr, 12, 5, 0.06f, 0.20f);
    add_loft_segment(verts, tris, knee_r, ankle_r, 0.056f, 0.055f, 0.042f, 0.040f, 0.08f, col_jeans, nullptr, 12, 4, 0.06f, 0.20f);
    add_loft_segment(verts, tris, ankle_r - foot_r_fwd * 0.035f - kUp * 0.028f, ankle_r + foot_r_fwd * 0.145f - kUp * 0.034f,
                     0.034f, 0.040f, 0.022f, 0.044f, 0.05f, col_skin, &kUp, 10, 3, 0.14f, 0.20f);

    for (auto& vt : verts) {
        const ProjPt pp = project(vt.p);
        vt.sx = pp.sx;
        vt.sy = pp.sy;
        vt.cz = pp.cz;
        vt.vis = pp.vis;
    }

    // Cel-shaded manhwa lighting (clean 2-band key + subtle cool shadow + crisp silhouette ink rim)
    const Vec3 key_dir = normalize(Vec3{0.58f, 0.30f, 0.72f});
    const Vec3 view_dir = normalize(cam_pos - target);
    const Vec3 half_vec = normalize(key_dir + view_dir);

    auto shade_vert = [&](const Vert& vt, float spec_k, float rim_k, bool is_ink, bool is_cel) -> RGBf {
        if (is_ink) return vt.base;
        const Vec3 n = normalize(vt.n);
        const float ndl = std::max(0.0f, dot(n, key_dir));
        const float ndv = std::max(0.0f, dot(n, view_dir));
        // Subtle manhwa dark contour ink edge at grazing silhouette angles
        if (ndv < 0.20f) {
            return {vt.base.r * 0.24f, vt.base.g * 0.20f, vt.base.b * 0.22f};
        }
        float lit = 0.72f + 0.34f * ndl;
        if (is_cel) {
            lit = (ndl > 0.58f) ? 1.05f : ((ndl > 0.22f) ? 0.90f : 0.74f);
        }
        const float spec = std::pow(std::max(0.0f, dot(n, half_vec)), 20.0f) * spec_k;
        const float rim = std::pow(1.0f - ndv, 3.2f) * rim_k * 0.45f;
        return {vt.base.r * lit + spec + rim * 0.85f,
                vt.base.g * lit + spec + rim * 0.90f,
                vt.base.b * lit + spec + rim * 1.00f};
    };

    for (const auto& t : tris) {
        const Vert& v0 = verts[static_cast<size_t>(t.a)];
        const Vert& v1 = verts[static_cast<size_t>(t.b)];
        const Vert& v2 = verts[static_cast<size_t>(t.c)];
        if (!v0.vis || !v1.vis || !v2.vis) continue;

        const float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v2.sx - v0.sx) * (v1.sy - v0.sy);
        if (std::fabs(area) < 0.25f) continue;

        const int min_x = std::max(0, static_cast<int>(std::floor(std::min({v0.sx, v1.sx, v2.sx}))));
        const int max_x = std::min(w - 1, static_cast<int>(std::ceil(std::max({v0.sx, v1.sx, v2.sx}))));
        const int min_y = std::max(0, static_cast<int>(std::floor(std::min({v0.sy, v1.sy, v2.sy}))));
        const int max_y = std::min(h - 1, static_cast<int>(std::ceil(std::max({v0.sy, v1.sy, v2.sy}))));
        if (min_x > max_x || min_y > max_y) continue;

        const RGBf c0 = shade_vert(v0, t.spec, t.rim, t.is_ink, t.is_cel);
        const RGBf c1 = shade_vert(v1, t.spec, t.rim, t.is_ink, t.is_cel);
        const RGBf c2 = shade_vert(v2, t.spec, t.rim, t.is_ink, t.is_cel);
        const float inv_area = 1.0f / area;

        for (int py = min_y; py <= max_y; ++py) {
            const float fpy = static_cast<float>(py) + 0.5f;
            for (int px = min_x; px <= max_x; ++px) {
                const float fpx = static_cast<float>(px) + 0.5f;
                const float w0 = ((v1.sx - fpx) * (v2.sy - fpy) - (v2.sx - fpx) * (v1.sy - fpy)) * inv_area;
                const float w1 = ((v2.sx - fpx) * (v0.sy - fpy) - (v0.sx - fpx) * (v2.sy - fpy)) * inv_area;
                const float w2 = 1.0f - w0 - w1;
                if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
                const float cz = w0 * v0.cz + w1 * v1.cz + w2 * v2.cz;
                const size_t idx = static_cast<size_t>(py) * w + px;
                if (cz < z_buf_[idx]) {
                    z_buf_[idx] = cz;
                    color_buf_[idx] = pack_bgra(
                        w0 * c0.r + w1 * c1.r + w2 * c2.r,
                        w0 * c0.g + w1 * c1.g + w2 * c2.g,
                        w0 * c0.b + w1 * c1.b + w2 * c2.b);
                }
            }
        }
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    StretchDIBits(dc, rect.left, rect.top, w, h, 0, 0, w, h,
                  color_buf_.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);

    const int saved = SaveDC(dc);
    IntersectClipRect(dc, rect.left, rect.top, rect.right, rect.bottom);
    HPEN bpen = CreatePen(PS_SOLID, 1, RGB(46, 56, 82));
    HGDIOBJ op = SelectObject(dc, bpen);
    HGDIOBJ ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, rect.left, rect.top, rect.right, rect.bottom);
    SelectObject(dc, op);
    SelectObject(dc, ob);
    DeleteObject(bpen);

    const int gx = rect.right - 46;
    const int gy = rect.bottom - 42;
    auto draw_axis = [&](const Vec3& axis, COLORREF col, const wchar_t* lbl) {
        const float ax = dot(axis, cam_right) * 24.0f;
        const float ay = -dot(axis, cam_up) * 24.0f;
        HPEN ap = CreatePen(PS_SOLID, 2, col);
        HGDIOBJ op2 = SelectObject(dc, ap);
        MoveToEx(dc, gx, gy, nullptr);
        LineTo(dc, gx + static_cast<int>(ax), gy + static_cast<int>(ay));
        SelectObject(dc, op2);
        DeleteObject(ap);
        HGDIOBJ of2 = SelectObject(dc, font_mono);
        SetTextColor(dc, col);
        SetBkMode(dc, TRANSPARENT);
        RECT lr{gx + static_cast<int>(ax * 1.25f) - 8, gy + static_cast<int>(ay * 1.25f) - 8,
                gx + static_cast<int>(ax * 1.25f) + 12, gy + static_cast<int>(ay * 1.25f) + 12};
        DrawTextW(dc, lbl, -1, &lr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        SelectObject(dc, of2);
    };
    draw_axis({1.0f, 0.0f, 0.0f}, RGB(239, 68, 68), L"X");
    draw_axis({0.0f, 1.0f, 0.0f}, RGB(52, 211, 153), L"Y");
    draw_axis({0.0f, 0.0f, 1.0f}, RGB(96, 165, 250), L"Z");

    HGDIOBJ of = SelectObject(dc, font_body);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(236, 240, 250));
    RECT title_r{rect.left + 12, rect.top + 8, rect.right - 12, rect.top + 28};
    DrawTextW(dc, L"3D Hero Character (Custom Manhwa Rig)", -1, &title_r, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    wchar_t sub[128];
    if (pose.valid) {
        std::swprintf(sub, 128, L"Depth: %+.2fm  |  Turn: %+.0f deg  |  Drag to orbit",
                      pose.depth_offset_m, pose.body_yaw_deg);
    } else {
        std::swprintf(sub, 128, L"Idle hero rig | Start tracking to drive model");
    }
    SetTextColor(dc, pose.valid ? RGB(108, 192, 255) : RGB(170, 180, 200));
    RECT sub_r{rect.left + 12, rect.top + 26, rect.right - 12, rect.top + 44};
    DrawTextW(dc, sub, -1, &sub_r, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    SelectObject(dc, of);

    RestoreDC(dc, saved);
}

} // namespace jaw
