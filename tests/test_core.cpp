#include "test_framework.hpp"

#include "core/audio_level.hpp"
#include "core/bone_solver.hpp"
#include "core/gait_detector.hpp"
#include "core/hand_decode.hpp"
#include "core/image_ops.hpp"
#include "core/logger.hpp"
#include "core/math_types.hpp"
#include "core/mediapipe_decode.hpp"
#include "core/one_euro_filter.hpp"
#include "core/pose_types.hpp"
#include "core/room_depth.hpp"
#include "core/signal_sender.hpp"
#include "core/tracking_stabilizer.hpp"
#include "core/udp_protocol.hpp"

#include <cmath>
#include <cstring>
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
    // MediaPipe right-handed Y-down (x=viewer-right, y=down, z=away-from-camera)
    // Unreal left-handed Z-up (X=forward-toward-camera=-z_mp, Y=character-right=-x_mp, Z=up=-y_mp)
    Vec3 ue = mp_to_ue(Vec3{0.2f, -0.5f, -0.3f});
    JAW_NEAR(ue.x, 0.3f, 1e-5f);
    JAW_NEAR(ue.y, -0.2f, 1e-5f);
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

    // Extreme finite input must not poison internal filter state with NaN
    OneEuroFilter f_ext(1.0f, 0.05f, 1.0f);
    (void)f_ext.update(0.0f, 0.001f);
    const float ext_out = f_ext.update(1e35f, 0.001f);
    const float rec_out = f_ext.update(1.0f, 0.016f);
    JAW_CHECK(std::isfinite(ext_out));
    JAW_CHECK(std::isfinite(rec_out));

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
        // Top padded row (y=0) matches opencv_zoo mp_persondet.py (0.0f after [-1, 1] shift)
        JAW_NEAR(lb.data[0], 0.0f, 1e-3f);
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

static PoseEstimate make_neutral_pose() {
    PoseEstimate p;
    p.valid = true;
    p.confidence = 0.95f;
    for (int i = 0; i < kNumPoseLandmarks; ++i) {
        p.screen[i].visibility = 0.95f;
        p.screen[i].presence = 0.95f;
    }
    // Real MediaPipe facing-camera coords:
    // anatomical RIGHT side is on viewer's LEFT (x < 0); LEFT side is on viewer's RIGHT (x > 0).
    // y=down, z=away (hip midpoint at 0,0,0).
    p.world[LM_LEFT_HIP] = {0.10f, 0.0f, 0.0f};
    p.world[LM_RIGHT_HIP] = {-0.10f, 0.0f, 0.0f};
    p.world[LM_LEFT_SHOULDER] = {0.18f, -0.50f, 0.0f};
    p.world[LM_RIGHT_SHOULDER] = {-0.18f, -0.50f, 0.0f};
    p.world[LM_NOSE] = {0.0f, -0.68f, -0.05f};
    p.world[LM_LEFT_EAR] = {0.07f, -0.66f, 0.0f};
    p.world[LM_RIGHT_EAR] = {-0.07f, -0.66f, 0.0f};
    p.world[LM_LEFT_ELBOW] = {0.22f, -0.22f, 0.0f};
    p.world[LM_LEFT_WRIST] = {0.24f, 0.06f, 0.0f};
    p.world[LM_LEFT_INDEX] = {0.24f, 0.14f, 0.0f};
    p.world[LM_RIGHT_ELBOW] = {-0.22f, -0.22f, 0.0f};
    p.world[LM_RIGHT_WRIST] = {-0.24f, 0.06f, 0.0f};
    p.world[LM_RIGHT_INDEX] = {-0.24f, 0.14f, 0.0f};
    p.world[LM_LEFT_KNEE] = {0.10f, 0.44f, 0.0f};
    p.world[LM_LEFT_ANKLE] = {0.10f, 0.86f, 0.0f};
    p.world[LM_LEFT_HEEL] = {0.10f, 0.90f, 0.05f};
    p.world[LM_LEFT_FOOT_INDEX] = {0.10f, 0.90f, -0.12f};
    p.world[LM_RIGHT_KNEE] = {-0.10f, 0.44f, 0.0f};
    p.world[LM_RIGHT_ANKLE] = {-0.10f, 0.86f, 0.0f};
    p.world[LM_RIGHT_HEEL] = {-0.10f, 0.90f, 0.05f};
    p.world[LM_RIGHT_FOOT_INDEX] = {-0.10f, 0.90f, -0.12f};
    return p;
}

JAW_TEST(mediapipe_anchors_sigmoid_nms_and_derotate) {
    JAW_NEAR(safe_sigmoid(-1000.0f), 0.0f, 1e-6f);
    JAW_NEAR(safe_sigmoid(1000.0f), 1.0f, 1e-6f);
    JAW_CHECK(std::isfinite(safe_sigmoid(std::numeric_limits<float>::quiet_NaN())));

    const auto anchors = generate_blazepose_anchors();
    JAW_CHECK(anchors.size() == 2254);
    if (anchors.size() == 2254) {
        JAW_NEAR(anchors[0].x, 1.0f / 56.0f, 1e-5f);
        JAW_NEAR(anchors[0].y, 1.0f / 56.0f, 1e-5f);
        JAW_NEAR(anchors[1960].x, 1.0f / 14.0f, 1e-5f);
        JAW_NEAR(anchors[1960].y, 1.0f / 14.0f, 1e-5f);
    }

    // Two overlapping detections + one separate detection -> NMS keeps 2
    std::vector<float> regs(2254 * 12, 0.0f);
    std::vector<float> scores(2254, -20.0f);
    scores[10] = 5.0f;
    regs[10 * 12 + 2] = 60.0f;
    regs[10 * 12 + 3] = 60.0f;
    scores[11] = 4.0f; // same anchor center -> overlaps strongly
    regs[11 * 12 + 2] = 60.0f;
    regs[11 * 12 + 3] = 60.0f;
    scores[2250] = 3.0f; // distant anchor
    regs[2250 * 12 + 2] = 30.0f;
    regs[2250 * 12 + 3] = 30.0f;

    auto dets = decode_person_detections(regs.data(), scores.data(), 2254, 640, 480, 0.0f, 28.0f, 0.5f, 0.3f, anchors);
    JAW_CHECK(dets.size() == 2);

    // Pose landmark de-rotation: center of ROI maps back to (roi.cx, roi.cy)
    std::vector<float> raw_lm(195, 0.0f);
    std::vector<float> raw_world(117, 0.0f);
    raw_lm[0] = 128.0f; // x center
    raw_lm[1] = 128.0f; // y center
    raw_lm[2] = 0.0f;
    raw_lm[3] = 10.0f;  // high visibility logit
    raw_lm[4] = 10.0f;
    // Landmark 11 offset right by 64px in rotated ROI
    raw_lm[11 * 5 + 0] = 192.0f;
    raw_lm[11 * 5 + 1] = 128.0f;
    raw_lm[11 * 5 + 3] = 10.0f;
    raw_lm[11 * 5 + 4] = 10.0f;
    // Landmark 28 (right ankle) off-screen below bottom edge (y = 512 > 480) -> suppressed
    raw_lm[LM_RIGHT_ANKLE * 5 + 0] = 128.0f;
    raw_lm[LM_RIGHT_ANKLE * 5 + 1] = 400.0f;
    raw_lm[LM_RIGHT_ANKLE * 5 + 3] = 10.0f;
    raw_lm[LM_RIGHT_ANKLE * 5 + 4] = 10.0f;
    PoseRoi roi{320.0f, 240.0f, 256.0f, 0.0f};
    auto pose = decode_pose_landmarks(raw_lm.data(), 0.9f, raw_world.data(), roi, 640, 480, 0.5f);
    JAW_CHECK(pose.valid);
    JAW_NEAR(pose.screen[0].x, 320.0f, 1e-3f);
    JAW_NEAR(pose.screen[0].y, 240.0f, 1e-3f);
    JAW_NEAR(pose.screen[11].x, 384.0f, 1e-3f);
    JAW_NEAR(pose.screen[11].y, 240.0f, 1e-3f);
    JAW_CHECK(pose.screen[0].visibility > 0.99f);
    JAW_CHECK(pose.screen[LM_RIGHT_ANKLE].visibility <= 0.11f);
    JAW_CHECK(pose.screen[LM_RIGHT_ANKLE].presence <= 0.11f);
    // Bottom-edge pinned ankle (y = 476 in 480px frame, within 8px border) -> suppressed
    PoseRoi roi_low{320.0f, 240.0f, 512.0f, 0.0f};
    raw_lm[LM_LEFT_ANKLE * 5 + 0] = 128.0f;
    raw_lm[LM_LEFT_ANKLE * 5 + 1] = 246.0f;
    raw_lm[LM_LEFT_ANKLE * 5 + 3] = 10.0f;
    raw_lm[LM_LEFT_ANKLE * 5 + 4] = 10.0f;
    auto pose_low = decode_pose_landmarks(raw_lm.data(), 0.9f, raw_world.data(), roi_low, 640, 480, 0.5f);
    JAW_CHECK(pose_low.screen[LM_LEFT_ANKLE].visibility <= 0.11f);
    JAW_CHECK(pose_low.screen[LM_LEFT_ANKLE].presence <= 0.11f);
}

JAW_TEST(bone_solver_calibration_arm_raise_and_nan_safety) {
    // Facing camera uncalibrated pelvis must point forward (+X), not flipped 180 deg
    BoneSolver uncal;
    PoseEstimate neutral = make_neutral_pose();
    SolvedPose solved_uncal = uncal.solve(neutral, 1.0f / 60.0f);
    JAW_NEAR(std::fabs(solved_uncal.bone_rotations[BONE_PELVIS].w), 1.0f, 1e-3f);

    BoneSolver solver;
    solver.calibrate_neutral(neutral);
    SolvedPose solved_neutral = solver.solve(neutral, 1.0f / 60.0f);
    JAW_CHECK(solved_neutral.valid);
    JAW_CHECK(solved_neutral.calibrated);
    JAW_NEAR(solved_neutral.bone_rotations[BONE_UPPER_ARM_R].w, 1.0f, 1e-3f);
    JAW_NEAR(solved_neutral.bone_rotations[BONE_UPPER_ARM_L].w, 1.0f, 1e-3f);

    // Raise right arm forward (-Z in MediaPipe)
    PoseEstimate raised = neutral;
    raised.world[LM_RIGHT_ELBOW] = {-0.18f, -0.50f, -0.28f};
    raised.world[LM_RIGHT_WRIST] = {-0.18f, -0.50f, -0.56f};
    SolvedPose solved_raised{};
    for (int i = 0; i < 30; ++i) {
        solved_raised = solver.solve(raised, 1.0f / 60.0f);
    }
    JAW_CHECK(solved_raised.bone_rotations[BONE_UPPER_ARM_R].w < 0.85f);

    // Inject NaN into a landmark -> outputs remain completely finite
    PoseEstimate bad = raised;
    bad.world[LM_LEFT_ELBOW].x = std::numeric_limits<float>::quiet_NaN();
    SolvedPose solved_bad = solver.solve(bad, 1.0f / 60.0f);
    for (int b = 0; b < kNumSolvedBones; ++b) {
        JAW_CHECK(is_finite(solved_bad.bone_rotations[b]));
    }

    // Off-screen/unseen seated legs must stay neutral (no karate kick hallucination)
    BoneSolver seated_solver;
    PoseEstimate seated = neutral;
    seated.screen[LM_LEFT_KNEE].visibility = 0.05f;
    seated.screen[LM_RIGHT_KNEE].visibility = 0.05f;
    seated.screen[LM_LEFT_ANKLE].visibility = 0.05f;
    seated.screen[LM_RIGHT_ANKLE].visibility = 0.05f;
    seated.world[LM_LEFT_KNEE] = {0.40f, 0.0f, -0.20f};
    seated.world[LM_LEFT_ANKLE] = {0.40f, 0.40f, -0.20f};
    SolvedPose solved_seated = seated_solver.solve(seated, 1.0f / 60.0f);
    JAW_NEAR(std::fabs(solved_seated.bone_rotations[BONE_THIGH_L].w), 1.0f, 1e-4f);
    JAW_NEAR(std::fabs(solved_seated.bone_rotations[BONE_CALF_L].w), 1.0f, 1e-4f);
    JAW_NEAR(std::fabs(solved_seated.bone_rotations[BONE_THIGH_R].w), 1.0f, 1e-4f);
    JAW_NEAR(std::fabs(solved_seated.bone_rotations[BONE_CALF_R].w), 1.0f, 1e-4f);
}

JAW_TEST(gait_detector_classifies_idle_walk_run_and_crouch) {
    const float dt = 1.0f / 30.0f;
    PoseEstimate base = make_neutral_pose();

    // Idle
    GaitDetector g_idle;
    GaitMetrics m_idle{};
    for (int i = 0; i < 45; ++i) {
        m_idle = g_idle.update(base, i * dt, dt);
    }
    JAW_CHECK(m_idle.action == ActionState::Idle);
    JAW_NEAR(m_idle.speed, 0.0f, 1e-3f);

    // Walk in place (~1.4 Hz step cadence, modest knee/arm swing)
    GaitDetector g_walk;
    GaitMetrics m_walk{};
    for (int i = 0; i < 90; ++i) {
        const float t = i * dt;
        const float s = std::sin(2.0f * kPi * 0.7f * t); // 0.7 full cycles = 1.4 steps/s
        PoseEstimate p = base;
        p.world[LM_LEFT_KNEE].y = 0.44f - 0.14f * std::fmax(0.0f, s);
        p.world[LM_RIGHT_KNEE].y = 0.44f - 0.14f * std::fmax(0.0f, -s);
        p.world[LM_LEFT_ANKLE].y = 0.86f - 0.16f * std::fmax(0.0f, s);
        p.world[LM_RIGHT_ANKLE].y = 0.86f - 0.16f * std::fmax(0.0f, -s);
        p.world[LM_LEFT_WRIST].z = -0.18f * (-s);
        p.world[LM_RIGHT_WRIST].z = -0.18f * s;
        p.screen[LM_LEFT_HIP].y = 240.0f;
        p.screen[LM_RIGHT_HIP].y = 240.0f;
        m_walk = g_walk.update(p, t, dt);
    }
    JAW_CHECK(m_walk.action == ActionState::Walk);
    JAW_CHECK(m_walk.speed > 0.15f && m_walk.speed < 0.7f);

    // Run in place (~3.2 Hz step cadence, vigorous knee lift + arm pump + forward lean)
    GaitDetector g_run;
    GaitMetrics m_run{};
    for (int i = 0; i < 90; ++i) {
        const float t = i * dt;
        const float s = std::sin(2.0f * kPi * 1.6f * t); // 3.2 steps/s
        PoseEstimate p = base;
        p.world[LM_LEFT_SHOULDER].z = -0.10f;
        p.world[LM_RIGHT_SHOULDER].z = -0.10f;
        p.world[LM_LEFT_KNEE].y = 0.44f - 0.34f * std::fmax(0.0f, s);
        p.world[LM_RIGHT_KNEE].y = 0.44f - 0.34f * std::fmax(0.0f, -s);
        p.world[LM_LEFT_ANKLE].y = 0.86f - 0.36f * std::fmax(0.0f, s);
        p.world[LM_RIGHT_ANKLE].y = 0.86f - 0.36f * std::fmax(0.0f, -s);
        p.world[LM_LEFT_WRIST].z = -0.35f * (-s);
        p.world[LM_RIGHT_WRIST].z = -0.35f * s;
        p.screen[LM_LEFT_HIP].y = 240.0f - 10.0f * std::fabs(s);
        p.screen[LM_RIGHT_HIP].y = 240.0f - 10.0f * std::fabs(s);
        m_run = g_run.update(p, t, dt);
    }
    JAW_CHECK(m_run.action == ActionState::Run);
    JAW_CHECK(m_run.speed > m_walk.speed);

    // Crouch (sustained lowered hip/compressed leg distance)
    GaitDetector g_crouch;
    GaitMetrics m_crouch{};
    for (int i = 0; i < 60; ++i) {
        PoseEstimate p = base;
        p.world[LM_LEFT_KNEE] = {-0.10f, 0.22f, -0.35f};
        p.world[LM_RIGHT_KNEE] = {0.10f, 0.22f, -0.35f};
        p.world[LM_LEFT_ANKLE] = {-0.10f, 0.48f, -0.05f};
        p.world[LM_RIGHT_ANKLE] = {0.10f, 0.48f, -0.05f};
        m_crouch = g_crouch.update(p, i * dt, dt);
    }
    JAW_CHECK(m_crouch.action == ActionState::Crouch);

    // Single weight shift crossing must NOT trigger Walk or Run
    GaitDetector g_shift;
    GaitMetrics m_shift{};
    for (int i = 0; i < 8; ++i) {
        PoseEstimate p = base;
        p.world[LM_LEFT_ANKLE].y = (i < 4) ? 0.86f - 0.12f : 0.86f;
        p.world[LM_RIGHT_ANKLE].y = (i < 4) ? 0.86f : 0.86f - 0.12f;
        m_shift = g_shift.update(p, i * dt, dt);
    }
    JAW_CHECK(m_shift.action == ActionState::Idle);

    // Hand waving / signing with cropped legs and steady shoulders must stay IDLE (reproduces hand_want.mkv)
    GaitDetector g_wave;
    GaitMetrics m_wave{};
    for (int i = 0; i < 60; ++i) {
        const float t = i * dt;
        const float s = std::sin(2.0f * kPi * 1.6f * t);
        PoseEstimate p = base;
        p.screen[LM_LEFT_ANKLE].visibility = 0.1f;
        p.screen[LM_RIGHT_ANKLE].visibility = 0.1f;
        p.screen[LM_LEFT_SHOULDER].y = 140.0f;
        p.screen[LM_RIGHT_SHOULDER].y = 140.0f;
        p.screen[LM_LEFT_HIP].y = 260.0f;
        p.screen[LM_RIGHT_HIP].y = 260.0f;
        p.world[LM_LEFT_WRIST].z = -0.25f * s;
        p.world[LM_RIGHT_WRIST].z = 0.25f * s;
        m_wave = g_wave.update(p, t, dt);
    }
    JAW_CHECK(m_wave.action == ActionState::Idle);

    // Waist-up hallucinated legs (invisible history, then brief visible flicker + monotonic shoulder drift)
    GaitDetector g_halluc;
    GaitMetrics m_halluc{};
    for (int i = 0; i < 32; ++i) {
        const float t = i * dt;
        PoseEstimate p = base;
        const float alt = (i % 2 == 0) ? 0.15f : -0.15f;
        p.world[LM_LEFT_ANKLE].y = 0.86f + alt;
        p.world[LM_RIGHT_ANKLE].y = 0.86f - alt;
        p.world[LM_LEFT_KNEE].y = 0.44f + alt;
        p.world[LM_RIGHT_KNEE].y = 0.44f - alt;
        p.screen[LM_LEFT_ANKLE].visibility = 0.15f;
        p.screen[LM_RIGHT_ANKLE].visibility = 0.15f;
        m_halluc = g_halluc.update(p, t, dt);
        JAW_CHECK(m_halluc.action == ActionState::Idle);
    }
    // Brief high-vis flicker after noisy invisible history must NOT spike into RUN
    for (int i = 32; i < 35; ++i) {
        const float t = i * dt;
        PoseEstimate p = base;
        p.screen[LM_LEFT_ANKLE].visibility = 0.90f;
        p.screen[LM_RIGHT_ANKLE].visibility = 0.90f;
        m_halluc = g_halluc.update(p, t, dt);
        JAW_CHECK(m_halluc.action == ActionState::Idle);
    }

    // High visibility but low presence ankles + linear upward shoulder drift while signing -> IDLE
    GaitDetector g_pres;
    GaitMetrics m_pres{};
    for (int i = 0; i < 60; ++i) {
        const float t = i * dt;
        const float s = std::sin(2.0f * kPi * 1.6f * t);
        PoseEstimate p = base;
        p.screen[LM_LEFT_ANKLE].visibility = 0.95f;
        p.screen[LM_RIGHT_ANKLE].visibility = 0.95f;
        p.screen[LM_LEFT_ANKLE].presence = 0.20f;
        p.screen[LM_RIGHT_ANKLE].presence = 0.20f;
        p.screen[LM_LEFT_SHOULDER].y = 180.0f - i * 0.7f;
        p.screen[LM_RIGHT_SHOULDER].y = 180.0f - i * 0.7f;
        p.screen[LM_LEFT_HIP].y = 320.0f - i * 0.7f;
        p.screen[LM_RIGHT_HIP].y = 320.0f - i * 0.7f;
        p.world[LM_LEFT_ANKLE].y = 0.86f + 0.14f * s;
        p.world[LM_RIGHT_ANKLE].y = 0.86f - 0.14f * s;
        p.world[LM_LEFT_WRIST].z = -0.25f * s;
        p.world[LM_RIGHT_WRIST].z = 0.25f * s;
        m_pres = g_pres.update(p, t, dt);
        JAW_CHECK(m_pres.action == ActionState::Idle);
    }
}

JAW_TEST(udp_protocol_roundtrip_corruption_and_loopback) {
    SolvedPose pose;
    pose.valid = true;
    pose.calibrated = true;
    pose.confidence = 0.91f;
    pose.bone_rotations.fill(identity_quat());
    pose.bone_rotations[BONE_UPPER_ARM_R] = quat_from_axis_angle(Vec3{0.0f, 1.0f, 0.0f}, 0.5f);
    pose.world_ue[LM_NOSE] = {0.1f, 0.0f, 0.68f};
    pose.gait.action = ActionState::Run;
    pose.gait.speed = 0.84f;
    pose.gait.cadence_hz = 3.1f;
    pose.gait.torso_lean_deg = 12.5f;
    pose.gait.facing_yaw_deg = -4.0f;

    JawPosePacketV1 pkt = build_packet(pose, 42u, 123456789ull);
    std::vector<uint8_t> bytes = encode_packet(pkt);
    JAW_CHECK(bytes.size() == sizeof(JawPosePacketV1));

    JawPosePacketV1 decoded{};
    JAW_CHECK(decode_packet(bytes.data(), bytes.size(), decoded));
    JAW_CHECK(decoded.magic == kJawPacketMagic);
    JAW_CHECK(decoded.version == kJawPacketVersion);
    JAW_CHECK(decoded.seq == 42u);
    JAW_CHECK(decoded.timestamp_us == 123456789ull);
    JAW_CHECK((decoded.flags & kFlagValid) != 0);
    JAW_CHECK((decoded.flags & kFlagCalibrated) != 0);
    JAW_CHECK(static_cast<ActionState>(decoded.action) == ActionState::Run);
    JAW_NEAR(decoded.speed, 0.84f, 1e-5f);
    JAW_NEAR(decoded.bone_quats[BONE_UPPER_ARM_R][0], pose.bone_rotations[BONE_UPPER_ARM_R].w, 1e-5f);
    JAW_NEAR(decoded.world_ue[LM_NOSE][2], 0.68f, 1e-5f);

    // Reject truncated, flipped byte, bad magic, and bad version
    JAW_CHECK(!decode_packet(bytes.data(), 10, decoded));
    if (bytes.size() == sizeof(JawPosePacketV1)) {
        auto bad_crc = bytes;
        bad_crc[20] ^= 0xFFu;
        JAW_CHECK(!decode_packet(bad_crc.data(), bad_crc.size(), decoded));

        auto bad_magic = bytes;
        bad_magic[0] = 0x00u;
        JAW_CHECK(!decode_packet(bad_magic.data(), bad_magic.size(), decoded));

        auto bad_ver = bytes;
        bad_ver[4] = 99u;
        uint32_t bad_ver_crc = compute_crc32(bad_ver.data(), sizeof(JawPosePacketV1) - sizeof(uint32_t));
        std::memcpy(bad_ver.data() + sizeof(JawPosePacketV1) - sizeof(uint32_t), &bad_ver_crc, 4);
        JAW_CHECK(!decode_packet(bad_ver.data(), bad_ver.size(), decoded));

        JawPosePacketV1 bad_act = pkt;
        bad_act.action = 200u;
        auto bad_act_bytes = encode_packet(bad_act);
        JAW_CHECK(!decode_packet(bad_act_bytes.data(), bad_act_bytes.size(), decoded));
    }

    const std::string json = format_packet_json(decoded);
    JAW_CHECK(json.find("\"action\":\"RUN\"") != std::string::npos);

    // Real localhost Winsock2 UDP loopback
    UdpReceiver rx;
    JAW_CHECK(rx.bind_port("127.0.0.1", 0));
    const uint16_t port = rx.bound_port();
    JAW_CHECK(port > 0);

    UdpSender tx;
    JAW_CHECK(tx.configure("127.0.0.1", port));
    JAW_CHECK(tx.send(bytes.data(), bytes.size()));
    JAW_CHECK(tx.packets_sent() == 1);

    std::vector<uint8_t> rx_buf;
    JAW_CHECK(rx.receive(rx_buf, 500));
    JawPosePacketV1 rx_pkt{};
    JAW_CHECK(decode_packet(rx_buf.data(), rx_buf.size(), rx_pkt));
    JAW_CHECK(rx_pkt.seq == 42u);
}

JAW_TEST(logger_writes_ring_and_file) {
    auto& log = Logger::instance();
    log.clear_recent();
    const std::string path = "test_jaw_temp.log";
    log.configure_file(path, 8192);
    log.info("TEST", "hello logger");
    log.warn("TEST", "warning line");
    const auto lines = log.recent_lines(10);
    JAW_CHECK(lines.size() == 2);
    if (lines.size() == 2) {
        JAW_CHECK(lines[0].find("[INFO] [TEST] hello logger") != std::string::npos);
        JAW_CHECK(lines[1].find("[WARN] [TEST] warning line") != std::string::npos);
    }
    log.configure_file("", 8192);
    std::remove(path.c_str());
}

JAW_TEST(tracking_stabilizer_hysteresis_and_grace_hold) {
    StabilizerConfig cfg;
    cfg.acquire_conf = 0.50f;
    cfg.maintain_conf = 0.28f;
    cfg.max_grace_frames = 4;
    cfg.max_roi_miss_frames = 6;
    TrackingStabilizer stab(cfg);

    // Below acquire threshold -> stays Searching
    PoseEstimate low = make_neutral_pose();
    low.confidence = 0.35f;
    TrackStatus st = TrackStatus::Searching;
    PoseEstimate out = stab.update(low, 640, 480, &st);
    JAW_CHECK(!out.valid);
    JAW_CHECK(st == TrackStatus::Searching);

    // Above acquire -> Acquired, maintains down to 0.28
    PoseEstimate good = make_neutral_pose();
    good.confidence = 0.80f;
    out = stab.update(good, 640, 480, &st);
    JAW_CHECK(out.valid);
    JAW_CHECK(st == TrackStatus::Acquired);
    JAW_NEAR(stab.active_conf_threshold(), 0.28f, 1e-4f);

    // Dips to 0.35 (above maintain 0.28) -> keeps Tracking
    out = stab.update(low, 640, 480, &st);
    JAW_CHECK(out.valid);
    JAW_CHECK(st == TrackStatus::Tracking);

    // Drops completely -> GraceHold for 4 frames, then Lost
    PoseEstimate lost_raw{};
    for (int i = 0; i < 4; ++i) {
        out = stab.update(lost_raw, 640, 480, &st);
        JAW_CHECK(out.valid);
        JAW_CHECK(st == TrackStatus::GraceHold);
    }
    out = stab.update(lost_raw, 640, 480, &st);
    JAW_CHECK(!out.valid);
    JAW_CHECK(st == TrackStatus::Lost);
}

JAW_TEST(pose_edges_exclude_eyes_and_mouth) {
    JAW_CHECK(kSkeletonEdges.size() == 18);
    for (const auto& e : kSkeletonEdges) {
        JAW_CHECK(!is_face_detail_landmark(e.first));
        JAW_CHECK(!is_face_detail_landmark(e.second));
    }
    JAW_CHECK(is_face_detail_landmark(LM_LEFT_EYE));
    JAW_CHECK(is_face_detail_landmark(LM_MOUTH_LEFT));
    JAW_CHECK(!is_face_detail_landmark(LM_NOSE));
}

JAW_TEST(audio_level_envelope_gate_attack_release) {
    AudioLevelEnvelope env(0.02f, 4.0f);
    std::vector<int16_t> quiet(320, 100); // ~0.003 RMS < gate
    JAW_NEAR(env.update_pcm16(quiet.data(), quiet.size()), 0.0f, 1e-4f);

    std::vector<int16_t> loud(320, 8000); // ~0.244 RMS
    const float v1 = env.update_pcm16(loud.data(), loud.size());
    JAW_CHECK(v1 > 0.4f);

    const float v_rel = env.update_pcm16(quiet.data(), quiet.size());
    JAW_CHECK(v_rel < v1 && v_rel > 0.0f);
}

JAW_TEST(hand_decode_anchors_nms_and_grab_hysteresis) {
    const auto anchors = generate_palm_anchors();
    JAW_CHECK(anchors.size() == 2016);
    if (anchors.size() == 2016) {
        JAW_NEAR(anchors[0].x, 1.0f / 48.0f, 1e-5f);
        JAW_NEAR(anchors[1152].x, 1.0f / 24.0f, 1e-5f);
    }

    // Open hand vs pinched/grabbing hand with hysteresis
    HandPoseEstimate hand;
    hand.valid = true;
    hand.confidence = 0.9f;
    hand.world[HLM_WRIST] = {0.0f, 0.0f, 0.0f};
    hand.world[HLM_MIDDLE_MCP] = {0.0f, -0.10f, 0.0f};
    hand.world[HLM_INDEX_MCP] = {-0.03f, -0.09f, 0.0f};
    hand.world[HLM_RING_MCP] = {0.03f, -0.09f, 0.0f};
    hand.world[HLM_PINKY_MCP] = {0.05f, -0.08f, 0.0f};
    // Open extended fingers
    hand.world[HLM_THUMB_TIP] = {-0.08f, -0.10f, 0.0f};
    hand.world[HLM_INDEX_TIP] = {-0.04f, -0.19f, 0.0f};
    hand.world[HLM_MIDDLE_TIP] = {0.0f, -0.20f, 0.0f};
    hand.world[HLM_RING_TIP] = {0.04f, -0.19f, 0.0f};
    hand.world[HLM_PINKY_TIP] = {0.07f, -0.16f, 0.0f};

    GrabDetector gd;
    gd.update(hand);
    JAW_CHECK(!hand.is_grabbing);
    JAW_CHECK(hand.grab_strength < 0.25f);

    // Pinch thumb & index together (ratio ~0.2 < 0.44) -> GRAB
    hand.world[HLM_THUMB_TIP] = {-0.02f, -0.12f, 0.0f};
    hand.world[HLM_INDEX_TIP] = {-0.02f, -0.10f, 0.0f};
    gd.update(hand);
    JAW_CHECK(hand.is_grabbing);

    // Slightly widen to 0.50 (inside hysteresis band 0.44..0.62) -> stays GRAB
    hand.world[HLM_THUMB_TIP] = {-0.05f, -0.12f, 0.0f};
    hand.world[HLM_INDEX_TIP] = {0.0f, -0.12f, 0.0f};
    gd.update(hand);
    JAW_CHECK(hand.is_grabbing);

    // Wide open -> releases GRAB
    hand.world[HLM_THUMB_TIP] = {-0.09f, -0.08f, 0.0f};
    hand.world[HLM_INDEX_TIP] = {-0.03f, -0.20f, 0.0f};
    gd.update(hand);
    JAW_CHECK(!hand.is_grabbing);
}

JAW_TEST(udp_v2_and_hand_packet_roundtrip_and_corruption) {
    SolvedPose pose;
    pose.valid = true;
    pose.confidence = 0.88f;
    pose.bone_rotations.fill(identity_quat());
    pose.gait.action = ActionState::Run;
    pose.gait.speed = 0.90f;

    std::array<HandPoseEstimate, 2> hands{};
    hands[1].valid = true;
    hands[1].is_grabbing = true;
    hands[1].grab_strength = 0.93f;
    hands[1].pinch_ratio = 0.22f;
    hands[1].world[HLM_WRIST] = {0.1f, 0.2f, -0.3f};

    JawPosePacketV2 v2 = build_packet_v2(pose, hands, 0.67f, 77u, 999999ull);
    auto bytes = encode_packet_v2(v2);
    JAW_CHECK(bytes.size() == sizeof(JawPosePacketV2));
    JawPosePacketV2 dec{};
    JAW_CHECK(decode_packet_v2(bytes.data(), bytes.size(), dec));
    JAW_CHECK(dec.seq == 77u);
    JAW_NEAR(dec.speaking_level, 0.67f, 1e-4f);
    JAW_CHECK(dec.hand_valid[0] == 0);
    JAW_CHECK(dec.hand_valid[1] == 1 && dec.hand_grabbing[1] == 1);
    JAW_NEAR(dec.hand_grab_strength[1], 0.93f, 1e-4f);
    auto bad = bytes;
    bad[10] ^= 0x55u;
    JAW_CHECK(!decode_packet_v2(bad.data(), bad.size(), dec));

    JawHandPacketV1 hp = build_hand_packet(hands[1], 1, 77u, 999999ull);
    auto hbytes = encode_hand_packet(hp);
    JawHandPacketV1 hdec{};
    JAW_CHECK(decode_hand_packet(hbytes.data(), hbytes.size(), hdec));
    JAW_CHECK(hdec.hand_index == 1 && hdec.is_grabbing == 1);
    JAW_NEAR(hdec.grab_strength, 0.93f, 1e-4f);
}

JAW_TEST(headset_pov_pinch_and_grace_hold) {
    GrabDetector gd;
    HandPoseEstimate hand;
    hand.valid = true;
    // Simulate dorsal/side-view headset POV where monocular 3D world.z stretches thumb & index apart (>0.80)
    // while in 2D screen space they visibly pinch together (ratio = 0.25 < 0.48)!
    hand.world[HLM_WRIST] = {0.0f, 0.0f, 0.0f};
    hand.world[HLM_MIDDLE_MCP] = {0.0f, -0.10f, 0.0f};
    hand.world[HLM_THUMB_TIP] = {-0.01f, -0.12f, -0.08f};
    hand.world[HLM_INDEX_TIP] = {-0.01f, -0.12f, +0.02f};
    hand.screen[HLM_WRIST] = {200.0f, 300.0f, 0.0f};
    hand.screen[HLM_MIDDLE_MCP] = {200.0f, 200.0f, 0.0f}; // palm_2d = 100 px
    hand.screen[HLM_THUMB_TIP] = {215.0f, 180.0f, 0.0f};
    hand.screen[HLM_INDEX_TIP] = {230.0f, 200.0f, 0.0f};  // dist_2d = 25 px -> ratio 0.25
    gd.update(hand);
    JAW_CHECK(hand.is_grabbing);

    // 1 and 2 dropped frames keep pinch steady (no flicker!)
    HandPoseEstimate dropped{};
    gd.update(dropped);
    JAW_CHECK(dropped.is_grabbing);
    gd.update(dropped);
    JAW_CHECK(dropped.is_grabbing);
    // 3rd dropped frame releases cleanly
    gd.update(dropped);
    JAW_CHECK(!dropped.is_grabbing);
}

JAW_TEST(quest_pinch_analog_ramp_and_hysteresis) {
    GrabDetector gd;
    auto make_hand = [](float tip_dist_ratio) {
        HandPoseEstimate h;
        h.valid = true;
        h.world[HLM_WRIST] = {0.0f, 0.0f, 0.0f};
        h.world[HLM_MIDDLE_MCP] = {0.0f, -0.10f, 0.0f};
        h.world[HLM_INDEX_MCP] = {-0.035f, -0.09f, 0.0f};
        h.world[HLM_PINKY_MCP] = {0.035f, -0.09f, 0.0f};
        h.world[HLM_THUMB_TIP] = {0.0f, -0.12f, 0.0f};
        h.world[HLM_INDEX_TIP] = {tip_dist_ratio * 0.10f, -0.12f, 0.0f};
        h.screen[HLM_WRIST] = {200.0f, 300.0f, 0.0f};
        h.screen[HLM_MIDDLE_MCP] = {200.0f, 200.0f, 0.0f};
        h.screen[HLM_INDEX_MCP] = {165.0f, 210.0f, 0.0f};
        h.screen[HLM_PINKY_MCP] = {235.0f, 210.0f, 0.0f};
        h.screen[HLM_THUMB_TIP] = {200.0f, 180.0f, 0.0f};
        h.screen[HLM_INDEX_TIP] = {200.0f + tip_dist_ratio * 100.0f, 180.0f, 0.0f};
        return h;
    };

    // Open hand: low strength, not grabbing
    HandPoseEstimate h = make_hand(0.95f);
    gd.update(h);
    JAW_CHECK(!h.is_grabbing);
    JAW_CHECK(h.grab_strength < 0.15f);

    // Approaching pinch (analog ramp rises smoothly before triggering!)
    h = make_hand(0.58f);
    gd.update(h);
    JAW_CHECK(!h.is_grabbing);
    const float mid_strength = h.grab_strength;
    JAW_CHECK(mid_strength > 0.2f);

    // Borderline 0.44 needs 2 frames (debounces grazing noise)
    h = make_hand(0.44f);
    gd.update(h);
    JAW_CHECK(!h.is_grabbing);
    h = make_hand(0.44f);
    gd.update(h);
    JAW_CHECK(h.is_grabbing);
    JAW_CHECK(h.grab_strength > mid_strength);

    // Stays latched inside hysteresis band (0.60 < 0.66)
    h = make_hand(0.60f);
    gd.update(h);
    JAW_CHECK(h.is_grabbing);

    // Releases cleanly past 0.66
    h = make_hand(0.75f);
    gd.update(h);
    JAW_CHECK(!h.is_grabbing);
}

JAW_TEST(room_depth_close_range_never_orange_or_red) {
    RoomDepthEstimator est;

    // 1. Frame 1 normal distance with hips on screen (torso=150, sh=110)
    RoomDepthInput normal{};
    normal.frame_w = 640.0f; normal.frame_h = 480.0f;
    normal.bbox_w = 190.0f; normal.bbox_h = 320.0f;
    normal.shoulder_w_px = 110.0f; normal.torso_px = 150.0f;
    normal.shoulders_valid = true; normal.hips_on_screen = true;
    auto r0 = est.update(normal);
    JAW_CHECK(classify_room_zone(r0.depth_m, r0.is_close_override, 0u) == 0u);

    // 2. User steps SUPER CLOSE: hips cropped off bottom, shoulders fill lens!
    RoomDepthInput close{};
    close.frame_w = 640.0f; close.frame_h = 480.0f;
    close.bbox_w = 390.0f; close.bbox_h = 440.0f;
    close.shoulder_w_px = 210.0f; close.torso_px = 0.0f;
    close.shoulders_valid = true; close.hips_on_screen = false;
    auto r1 = est.update(close);
    JAW_CHECK(r1.is_close_override);
    JAW_CHECK(r1.depth_m >= 0.25f);
    // Even if previous zone was latched at RUN(2), leaning close MUST snap back to GREEN SAFE(0)!
    JAW_CHECK(classify_room_zone(r1.depth_m, r1.is_close_override, 2u) == 0u);

    // 3. Super close & turned 50 deg sideways with cropped hips -> STILL GREEN SAFE(0)!
    RoomDepthInput close_turned = close;
    close_turned.shoulder_w_px = 115.0f;
    close_turned.body_yaw_deg = 50.0f;
    close_turned.bbox_w = 320.0f; close_turned.bbox_h = 410.0f;
    auto r2 = est.update(close_turned);
    JAW_CHECK(r2.depth_m > 0.0f);
    JAW_CHECK(classify_room_zone(r2.depth_m, r2.is_close_override, 3u) == 0u);

    // 4. Separate fresh estimator starting super close on frame 1, then settling slightly back
    RoomDepthEstimator est_close_start;
    auto rc0 = est_close_start.update(close);
    JAW_CHECK(rc0.is_close_override);
    auto rc1 = est_close_start.update(normal);
    JAW_CHECK(rc1.depth_m > -0.18f);
    JAW_CHECK(classify_room_zone(rc1.depth_m, rc1.is_close_override, 0u) == 0u);

    // 5. Stepping genuinely FAR back (hips on screen, tiny torso & shoulders) -> WALK then RUN then EDGE
    RoomDepthInput far_walk = normal;
    far_walk.torso_px = 118.0f; far_walk.shoulder_w_px = 86.0f;
    far_walk.bbox_w = 130.0f; far_walk.bbox_h = 220.0f;
    auto rw = est.update(far_walk);
    JAW_CHECK(rw.depth_m < -0.18f);
    JAW_CHECK(classify_room_zone(rw.depth_m, rw.is_close_override, 0u) == 1u);

    RoomDepthInput far_run = normal;
    far_run.torso_px = 106.0f; far_run.shoulder_w_px = 78.0f;
    far_run.bbox_w = 112.0f; far_run.bbox_h = 195.0f;
    auto rr = est.update(far_run);
    JAW_CHECK(rr.depth_m <= -0.42f && rr.depth_m > -0.72f);
    JAW_CHECK(classify_room_zone(rr.depth_m, rr.is_close_override, 1u) == 2u);

    RoomDepthInput far_edge = normal;
    far_edge.torso_px = 90.0f; far_edge.shoulder_w_px = 64.0f;
    far_edge.bbox_w = 95.0f; far_edge.bbox_h = 165.0f;
    auto re = est.update(far_edge);
    JAW_CHECK(re.depth_m <= -0.72f);
    JAW_CHECK(classify_room_zone(re.depth_m, re.is_close_override, 2u) == 3u);

    // 6. Ring Manager scale widens/shrinks thresholds dynamically
    JAW_CHECK(classify_room_zone(-0.26f, false, 0u, 1.0f) == 1u); // WALK at 1.0x
    JAW_CHECK(classify_room_zone(-0.26f, false, 0u, 1.8f) == 0u); // SAFE at 1.8x (walk=-0.324m)
    JAW_CHECK(classify_room_zone(-0.26f, false, 0u, 0.5f) == 2u); // RUN at 0.5x (run=-0.21m)

    // 7. Scanned room baseline locks cleanly
    RoomDepthEstimator scanned;
    scanned.apply_scanned_baseline(160.0f, 118.0f, 640.0f, 480.0f);
    auto rs = scanned.update(normal);
    JAW_CHECK(rs.depth_m < 0.05f && rs.depth_m > -0.18f);
}

int main() {
    return jaw_test::run_all();
}
