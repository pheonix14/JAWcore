#include "core/audio_level.hpp"

#include <algorithm>
#include <cmath>

namespace jaw {

AudioLevelEnvelope::AudioLevelEnvelope(float noise_gate, float gain)
    : noise_gate_(noise_gate), gain_(gain) {}

void AudioLevelEnvelope::reset() { env_ = 0.0f; }

float AudioLevelEnvelope::update_pcm16(const int16_t* samples, size_t count) {
    if (!samples || count == 0) {
        env_ *= 0.85f;
        if (env_ < 0.005f) env_ = 0.0f;
        return env_;
    }

    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double s = static_cast<double>(samples[i]) / 32768.0;
        sum_sq += s * s;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count)));
    float target = 0.0f;
    if (std::isfinite(rms) && rms > noise_gate_) {
        target = std::clamp((rms - noise_gate_) * gain_, 0.0f, 1.0f);
    }

    const float alpha = (target > env_) ? 0.65f : 0.14f;
    env_ += (target - env_) * alpha;
    if (env_ < 0.005f && target == 0.0f) {
        env_ = 0.0f;
    }
    env_ = std::clamp(env_, 0.0f, 1.0f);
    return env_;
}

} // namespace jaw
