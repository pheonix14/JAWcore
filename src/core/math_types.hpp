#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace jaw {

constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Quat {
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

inline bool is_finite(float v) { return std::isfinite(v); }
inline bool is_finite(const Vec2& v) { return std::isfinite(v.x) && std::isfinite(v.y); }
inline bool is_finite(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline bool is_finite(const Quat& q) {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}

inline Vec2 operator+(const Vec2& a, const Vec2& b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(const Vec2& a, const Vec2& b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(const Vec2& a, float s) { return {a.x * s, a.y * s}; }

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator/(const Vec3& a, float s) {
    return (std::fabs(s) > 1e-8f) ? Vec3{a.x / s, a.y / s, a.z / s} : Vec3{};
}

inline float dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float length(const Vec2& v) { return std::sqrt(dot(v, v)); }

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
inline float length_sq(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return std::sqrt(length_sq(v)); }

inline Vec3 normalize(const Vec3& v) {
    if (!is_finite(v)) return Vec3{};
    const float len = length(v);
    if (len < 1e-7f) return Vec3{};
    return {v.x / len, v.y / len, v.z / len};
}

inline Quat identity_quat() { return {1.0f, 0.0f, 0.0f, 0.0f}; }

inline Quat conjugate(const Quat& q) { return {q.w, -q.x, -q.y, -q.z}; }

inline Quat normalize(const Quat& q) {
    if (!is_finite(q)) return identity_quat();
    const float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 1e-7f) return identity_quat();
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

inline Quat mul(const Quat& a, const Quat& b) {
    return normalize(Quat{
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    });
}

inline Vec3 rotate_vec(const Quat& q_raw, const Vec3& v) {
    const Quat q = normalize(q_raw);
    const Vec3 u{q.x, q.y, q.z};
    const float s = q.w;
    const Vec3 uv = cross(u, v);
    const Vec3 uuv = cross(u, uv);
    return v + (uv * (2.0f * s)) + (uuv * 2.0f);
}

inline Quat quat_from_axis_angle(const Vec3& axis_raw, float radians) {
    if (!std::isfinite(radians)) return identity_quat();
    const Vec3 axis = normalize(axis_raw);
    if (length_sq(axis) < 1e-7f) return identity_quat();
    const float half = 0.5f * radians;
    const float s = std::sin(half);
    return normalize(Quat{std::cos(half), axis.x * s, axis.y * s, axis.z * s});
}

inline Quat quat_from_two_vectors(const Vec3& from_raw, const Vec3& to_raw) {
    const Vec3 f = normalize(from_raw);
    const Vec3 t = normalize(to_raw);
    if (length_sq(f) < 1e-7f || length_sq(t) < 1e-7f) {
        return identity_quat();
    }
    const float d = std::clamp(dot(f, t), -1.0f, 1.0f);
    if (d > 0.99999f) {
        return identity_quat();
    }
    if (d < -0.99999f) {
        Vec3 ortho = cross(Vec3{1.0f, 0.0f, 0.0f}, f);
        if (length_sq(ortho) < 1e-5f) {
            ortho = cross(Vec3{0.0f, 1.0f, 0.0f}, f);
        }
        return quat_from_axis_angle(ortho, kPi);
    }
    const Vec3 c = cross(f, t);
    return normalize(Quat{1.0f + d, c.x, c.y, c.z});
}

inline Quat quat_from_basis(const Vec3& x_axis_raw, const Vec3& y_axis_raw, const Vec3& z_axis_raw) {
    const Vec3 x = normalize(x_axis_raw);
    const Vec3 y = normalize(y_axis_raw);
    const Vec3 z = normalize(z_axis_raw);
    if (length_sq(x) < 1e-7f || length_sq(y) < 1e-7f || length_sq(z) < 1e-7f) {
        return identity_quat();
    }
    // Columns are x, y, z (m[row][col])
    const float m00 = x.x, m01 = y.x, m02 = z.x;
    const float m10 = x.y, m11 = y.y, m12 = z.y;
    const float m20 = x.z, m21 = y.z, m22 = z.z;
    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return normalize(q);
}

inline Quat quat_nlerp(const Quat& a_raw, const Quat& b_raw, float t) {
    const float alpha = std::clamp(t, 0.0f, 1.0f);
    Quat a = normalize(a_raw);
    Quat b = normalize(b_raw);
    const float d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    if (d < 0.0f) {
        b = {-b.w, -b.x, -b.y, -b.z};
    }
    return normalize(Quat{
        a.w + (b.w - a.w) * alpha,
        a.x + (b.x - a.x) * alpha,
        a.y + (b.y - a.y) * alpha,
        a.z + (b.z - a.z) * alpha
    });
}

// Converts MediaPipe right-handed Y-down (x=viewer-right, y=down, z=away-from-camera)
// into Unreal Engine left-handed Z-up (X=forward-toward-camera, Y=character-right, Z=up).
// Determinant is -1, matching the right-handed to left-handed basis change.
inline Vec3 mp_to_ue(const Vec3& p) {
    if (!is_finite(p)) return Vec3{};
    return {-p.z, -p.x, -p.y};
}

} // namespace jaw
