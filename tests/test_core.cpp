#include "test_framework.hpp"

#include "core/image_ops.hpp"
#include "core/math_types.hpp"
#include "core/one_euro_filter.hpp"
#include "core/pose_types.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace jaw;

JAW_TEST(math_vec3_normalize_zero_and_nan) {
    Vec3 z = normalize(Vec3{0.0f, 0.0f, 0.0f});
    JAW_NEAR(z.x, 0.0f, 1e-6f);
    JAW_NEAR(z.y, 0.0f, 1e-6f);
    JAW_NEAR(z.z, 0.0f, 1e-6f);

    Vec3 n = normalize(Vec3{3.0f, 4.0f, 0.0f});
    JAW_NEAR(n.x, 0.6f, 1e-5f);
    JAW_NEAR(n.y, 0.8f, 1e-5f);

    Vec3 nan_v{std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f};
    JAW_CHECK(!is_finite(nan_v));
}

JAW_TEST(math_quat_from_two_vectors_and_inverse) {
    Quat q_id = quat_from_two_vectors(Vec3{0.0f, 0.0f, 1.0f}, Vec3{0.0f, 0.0f, 1.0f});
    JAW_NEAR(q_id.w, 1.0f, 1e-5f);
    JAW_NEAR(q_id.x, 0.0f, 1e-5f);

    Quat q_90 = quat_from_two_vectors(Vec3{1.0f, 0.0f, 0.0f}, Vec3{0.0f, 1.0f, 0.0f});
    Vec3 r = rotate_vec(q_90, Vec3{1.0f, 0.0f, 0.0f});
    JAW_NEAR(r.x, 0.0f, 1e-4f);
    JAW_NEAR(r.y, 1.0f, 1e-4f);
    JAW_NEAR(r.z, 0.0f, 1e-4f);

    Quat q_opp = quat_from_two_vectors(Vec3{0.0f, 0.0f, 1.0f}, Vec3{0.0f, 0.0f, -1.0f});
    Vec3 ro = rotate_vec(q_opp, Vec3{0.0f, 0.0f, 1.0f});
    JAW_NEAR(ro.z, -1.0f, 1e-4f);
    JAW_CHECK(is_finite(q_opp));

    Quat q_zero = quat_from_two_vectors(Vec3{0.0f, 0.0f, 0.0f}, Vec3{1.0f, 0.0f, 0.0f});
    JAW_NEAR(q_zero.w, 1.0f, 1e-5f);

    Quat round = mul(q_90, conjugate(q_90));
    JAW_NEAR(round.w, 1.0f, 1e-5f);
}

JAW_TEST(math_mp_to_ue_coordinate_mapping) {
    // MediaPipe right-handed Y-down (x=right, y=down, z=toward camera/away)
    // Unreal left-handed Z-up (X=forward=-z_mp, Y=right=x_mp, Z=up=-y_mp)
    Vec3 ue = mp_to_ue(Vec3{0.2f, -0.5f, -0.3f});
    JAW_NEAR(ue.x, 0.3f, 1e-5f);
    JAW_NEAR(ue.y, 0.2f, 1e-5f);
    JAW_NEAR(ue.z, 0.5f, 1e-5f);
}

JAW_TEST(one_euro_filter_suppresses_jitter_and_rejects_nan) {
    OneEuroFilter filter(1.0f, 0.05f, 1.0f);
    float max_dev = 0.0f;
    for (int i = 0; i < 60; ++i) {
        const float noisy = (i % 2 == 0) ? 0.1f : -0.1f;
        const float out = filter.update(noisy, 1.0f / 60.0f);
        if (i >= 10) {
            max_dev = std::fmax(max_dev, std::fabs(out));
        }
    }
    JAW_CHECK(max_dev < 0.04f);

    const float prev = filter.update(0.0f, 1.0f / 60.0f);
    const float after_nan = filter.update(std::numeric_limits<float>::quiet_NaN(), 1.0f / 60.0f);
    JAW_CHECK(std::isfinite(after_nan));
    JAW_NEAR(after_nan, prev, 1e-6f);

    // Step response tracks large movement quickly
    float step_out = 0.0f;
    for (int i = 0; i < 20; ++i) {
        step_out = filter.update(10.0f, 1.0f / 60.0f);
    }
    JAW_CHECK(step_out > 8.5f);
}

JAW_TEST(image_ops_letterbox_and_edge_padding) {
    // Solid red 40x20 RGB24 image -> letterbox 20x20 keeps aspect ratio with black bars top/bottom
    const int src_w = 40;
    const int src_h = 20;
    std::vector<uint8_t> src(src_w * src_h * 3, 0);
    for (int i = 0; i < src_w * src_h; ++i) {
        src[i * 3 + 0] = 255;
    }

    auto lb = letterbox_rgb_nchw_normalized(src.data(), src_w, src_h, 20, 20, true);
    JAW_CHECK(lb.data.size() == 3 * 20 * 20);
    if (lb.data.size() == 3 * 20 * 20) {
        JAW_NEAR(lb.pad_x, 0.0f, 1e-4f);
        JAW_NEAR(lb.pad_y, 10.0f, 1e-3f);
        // Top padded row (y=0) should be black -> normalized -1.0f in [-1, 1] mode
        JAW_NEAR(lb.data[0], -1.0f, 1e-3f);
        // Center pixel (y=10, x=10) should be red -> +1.0f in R plane, -1.0f in G plane
        JAW_NEAR(lb.data[0 * 400 + 10 * 20 + 10], 1.0f, 1e-2f);
        JAW_NEAR(lb.data[1 * 400 + 10 * 20 + 10], -1.0f, 1e-2f);
    }

    // Rotated crop partially outside image must zero-pad safely
    auto crop = warp_affine_crop_rgb_nhwc(src.data(), src_w, src_h, 0.0f, 0.0f, 20.0f, 0.0f, 16, 16);
    JAW_CHECK(crop.size() == 16 * 16 * 3);
    if (crop.size() == 16 * 16 * 3) {
        // Top-left pixel maps outside (-10, -10) -> black (0.0f)
        JAW_NEAR(crop[0], 0.0f, 1e-5f);
        // Bottom-right pixel maps inside image -> red (1.0f)
        JAW_NEAR(crop[(15 * 16 + 15) * 3 + 0], 1.0f, 1e-2f);
    }
}

int main() {
    return jaw_test::run_all();
}
