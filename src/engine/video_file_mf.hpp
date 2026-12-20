#pragma once

#include "engine/camera_mf.hpp"

#include <string>

namespace jaw {

// Reads local MP4/AVI/WMV video files frame-by-frame into RGB24 via Media Foundation
// for offline accuracy and performance benchmarking (jaw_bench.exe).
class VideoFileMF {
public:
    VideoFileMF();
    ~VideoFileMF();
    VideoFileMF(const VideoFileMF&) = delete;
    VideoFileMF& operator=(const VideoFileMF&) = delete;

    bool open(const std::string& path);
    void close();
    bool read_frame(CameraFrame& out_frame, double& out_timestamp_sec);

    int width() const { return width_; }
    int height() const { return height_; }
    float fps() const { return fps_; }
    std::string last_error() const { return last_error_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int width_ = 0;
    int height_ = 0;
    long stride_ = 0;
    float fps_ = 30.0f;
    std::string last_error_;
};

} // namespace jaw
