#include "core/image_ops.hpp"

#include <algorithm>
#include <cmath>

namespace jaw {

namespace {

inline float sample_bilinear_zero(const uint8_t* rgb, int w, int h, float x, float y, int c) {
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return 0.0f;
    }
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(w - 1) || y > static_cast<float>(h - 1)) {
        if (x < -0.5f || y < -0.5f || x > static_cast<float>(w) - 0.5f ||
            y > static_cast<float>(h) - 0.5f) {
            return 0.0f;
        }
        x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
        y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float v00 = static_cast<float>(rgb[(y0 * w + x0) * 3 + c]);
    const float v10 = static_cast<float>(rgb[(y0 * w + x1) * 3 + c]);
    const float v01 = static_cast<float>(rgb[(y1 * w + x0) * 3 + c]);
    const float v11 = static_cast<float>(rgb[(y1 * w + x1) * 3 + c]);

    const float top = v00 + (v10 - v00) * fx;
    const float bot = v01 + (v11 - v01) * fx;
    return top + (bot - top) * fy;
}

} // namespace

LetterboxResult letterbox_rgb_nchw_normalized(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    bool signed_range) {
    LetterboxResult out;
    if (!rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return out;
    }

    const float scale = std::min(static_cast<float>(dst_w) / static_cast<float>(src_w),
                                 static_cast<float>(dst_h) / static_cast<float>(src_h));
    const int resized_w = std::max(1, static_cast<int>(std::lround(static_cast<float>(src_w) * scale)));
    const int resized_h = std::max(1, static_cast<int>(std::lround(static_cast<float>(src_h) * scale)));
    const int pad_left = (dst_w - resized_w) / 2;
    const int pad_top = (dst_h - resized_h) / 2;

    const size_t plane_size = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
    out.scale = scale;
    out.pad_x = static_cast<float>(pad_left) / scale;
    out.pad_y = static_cast<float>(pad_top) / scale;
    // Matches opencv_zoo mp_persondet.py: shift to [-1,1] first, then pad borders with constant 0.0f.
    out.data.assign(plane_size * 3u, 0.0f);
    const float inv_255 = 1.0f / 255.0f;

    for (int dy = 0; dy < resized_h; ++dy) {
        const float sy = ((static_cast<float>(dy) + 0.5f) / static_cast<float>(resized_h)) *
                             static_cast<float>(src_h) -
                         0.5f;
        const int oy = dy + pad_top;
        for (int dx = 0; dx < resized_w; ++dx) {
            const float sx = ((static_cast<float>(dx) + 0.5f) / static_cast<float>(resized_w)) *
                                 static_cast<float>(src_w) -
                             0.5f;
            const int ox = dx + pad_left;
            const size_t idx = static_cast<size_t>(oy * dst_w + ox);
            for (int c = 0; c < 3; ++c) {
                float v = sample_bilinear_zero(rgb, src_w, src_h, sx, sy, c) * inv_255;
                if (signed_range) {
                    v = (v - 0.5f) * 2.0f;
                }
                out.data[static_cast<size_t>(c) * plane_size + idx] = v;
            }
        }
    }
    return out;
}

std::vector<float> warp_affine_crop_rgb_nhwc(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    float cx,
    float cy,
    float size_px,
    float angle_rad,
    int dst_w,
    int dst_h) {
    if (!rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 ||
        !std::isfinite(size_px) || size_px <= 1e-3f || !std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(angle_rad)) {
        return {};
    }

    std::vector<float> out(static_cast<size_t>(dst_w * dst_h * 3), 0.0f);
    const float cos_a = std::cos(angle_rad);
    const float sin_a = std::sin(angle_rad);
    const float inv_255 = 1.0f / 255.0f;

    for (int dy = 0; dy < dst_h; ++dy) {
        const float uy = ((static_cast<float>(dy) + 0.5f) / static_cast<float>(dst_h) - 0.5f) * size_px;
        for (int dx = 0; dx < dst_w; ++dx) {
            const float ux = ((static_cast<float>(dx) + 0.5f) / static_cast<float>(dst_w) - 0.5f) * size_px;
            const float sx = cx + cos_a * ux - sin_a * uy;
            const float sy = cy + sin_a * ux + cos_a * uy;
            const size_t base = static_cast<size_t>((dy * dst_w + dx) * 3);
            if (sx < -0.5f || sy < -0.5f || sx > static_cast<float>(src_w) - 0.5f ||
                sy > static_cast<float>(src_h) - 0.5f) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                out[base + static_cast<size_t>(c)] =
                    sample_bilinear_zero(rgb, src_w, src_h, sx, sy, c) * inv_255;
            }
        }
    }
    return out;
}

} // namespace jaw
