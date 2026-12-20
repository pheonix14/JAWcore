#pragma once

#include <cstdint>
#include <vector>

namespace jaw {

struct LetterboxResult {
    std::vector<float> data; // NCHW float32 [1, 3, dst_h, dst_w]
    float scale = 1.0f;
    float pad_x = 0.0f; // pad in source-image pixel space
    float pad_y = 0.0f; // pad in source-image pixel space
};

// Resizes RGB24 preserving aspect ratio, pads borders with 0 (black before norm).
// If signed_range is true, normalizes to [-1, 1]; otherwise [0, 1].
LetterboxResult letterbox_rgb_nchw_normalized(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    bool signed_range);

// Extracts a rotated square ROI centered at (cx, cy) with side size_px rotated
// by angle_rad (same sign convention as BlazePose: rotates image by angle_rad so
// person stands upright) and resizes to (dst_w, dst_h) NHWC float32 in [0, 1].
// Pixels outside the source image are zero-padded.
std::vector<float> warp_affine_crop_rgb_nhwc(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    float cx,
    float cy,
    float size_px,
    float angle_rad,
    int dst_w,
    int dst_h);

} // namespace jaw
