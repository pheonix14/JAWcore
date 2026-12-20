#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace jaw {

struct CameraInfo {
    int index = 0;
    std::string name;
};

struct CameraFrame {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb24; // tightly packed RGB24 top-down
};

class CameraMF {
public:
    CameraMF();
    ~CameraMF();
    CameraMF(const CameraMF&) = delete;
    CameraMF& operator=(const CameraMF&) = delete;

    static std::vector<CameraInfo> enumerate_cameras();

    bool open(int device_index, int preferred_width = 640, int preferred_height = 480);
    void close();
    bool is_open() const { return open_; }
    bool read_frame(CameraFrame& out_frame, bool mirror_horizontal);
    std::string last_error() const { return last_error_; }
    std::string device_name() const { return device_name_; }
    int width() const { return width_; }
    int height() const { return height_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool open_ = false;
    int width_ = 0;
    int height_ = 0;
    long stride_ = 0;
    std::string device_name_;
    std::string last_error_;
};

} // namespace jaw
