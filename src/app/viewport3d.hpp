#pragma once

#include "core/pose_types.hpp"

#include <windows.h>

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
    float pitch_rad_ = 0.20f;
    float distance_ = 3.15f;
    float scroll_x_ = 0.0f;
    bool dragging_ = false;
    int last_x_ = 0;
    int last_y_ = 0;
};

} // namespace jaw
