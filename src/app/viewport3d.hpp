#pragma once

#include "core/pose_types.hpp"

#include <windows.h>

#include <cstdint>
#include <vector>

namespace jaw {

class Viewport3D {
public:
    void render(HDC dc, const RECT& rect, const SolvedPose& pose, float dt_sec, HFONT font_body, HFONT font_mono);

    void reset_camera();
    void on_mouse_down(int x, int y, const RECT& viewport_rect);
    void on_mouse_move(int x, int y);
    void on_mouse_up();
    void on_mouse_wheel(int delta);
    bool is_dragging() const { return dragging_; }

private:
    float yaw_rad_ = 0.42f;
    float pitch_rad_ = 0.18f;
    float distance_ = 3.25f;
    float scroll_x_ = 0.0f;
    float pelvis_z_smoothed_ = 0.90f;
    float root_x_smoothed_ = 0.0f;
    bool dragging_ = false;
    int last_x_ = 0;
    int last_y_ = 0;

    int fb_w_ = 0;
    int fb_h_ = 0;
    std::vector<uint32_t> color_buf_;
    std::vector<float> z_buf_;
};

} // namespace jaw
