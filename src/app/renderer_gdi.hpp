#pragma once

#include "app/viewport3d.hpp"
#include "engine/tracking_pipeline.hpp"

#include <windows.h>

namespace jaw {

class RendererGDI {
public:
    RendererGDI();
    ~RendererGDI();
    RendererGDI(const RendererGDI&) = delete;
    RendererGDI& operator=(const RendererGDI&) = delete;

    void render(HDC target_dc, const RECT& client_rect, const UiSnapshot& snap, int side_panel_width, float dt_sec);
    void set_hide_camera(bool hide) { hide_camera_ = hide; }
    bool hide_camera() const { return hide_camera_; }

    Viewport3D& viewport3d() { return viewport3d_; }
    RECT last_viewport3d_rect() const { return last_vp3d_rect_; }

private:
    void ensure_backbuffer(HDC ref_dc, int width, int height);
    void release_backbuffer();

    HDC mem_dc_ = nullptr;
    HBITMAP mem_bmp_ = nullptr;
    HBITMAP old_bmp_ = nullptr;
    int buf_w_ = 0;
    int buf_h_ = 0;

    Viewport3D viewport3d_;
    RECT last_vp3d_rect_{};
    bool hide_camera_ = false;

    HFONT font_title_ = nullptr;
    HFONT font_body_ = nullptr;
    HFONT font_mono_ = nullptr;
    HFONT font_badge_ = nullptr;
};

} // namespace jaw
