#pragma once

#include "core/audio_level.hpp"

#include <atomic>
#include <cstdint>

namespace jaw {

// Lightweight WinMM microphone listener that outputs speaking level [0.0, 1.0].
// Gracefully stays silent if no microphone is present or device is busy.
class MicWinMM {
public:
    MicWinMM();
    ~MicWinMM();
    MicWinMM(const MicWinMM&) = delete;
    MicWinMM& operator=(const MicWinMM&) = delete;

    bool start();
    void stop();
    bool is_active() const { return active_.load(); }
    float speaking_level() const { return level_.load(); }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    std::atomic<bool> active_{false};
    std::atomic<float> level_{0.0f};
};

} // namespace jaw
