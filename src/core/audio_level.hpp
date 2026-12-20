#pragma once

#include <cstddef>
#include <cstdint>

namespace jaw {

// Computes a smoothed speaking amplitude envelope [0.0, 1.0] from 16-bit mono PCM audio
// so Unreal Engine can animate the mouth while speaking without face mesh tracking.
class AudioLevelEnvelope {
public:
    explicit AudioLevelEnvelope(float noise_gate = 0.015f, float gain = 4.5f);

    void reset();
    float update_pcm16(const int16_t* samples, size_t count);
    float value() const { return env_; }

private:
    float noise_gate_;
    float gain_;
    float env_ = 0.0f;
};

} // namespace jaw
