#include "core/one_euro_filter.hpp"

#include <algorithm>
#include <cmath>

namespace jaw {

namespace {

float smoothing_factor(float cutoff_hz, float dt) {
    if (!std::isfinite(cutoff_hz) || cutoff_hz <= 0.0f || !std::isfinite(dt) || dt <= 0.0f) {
        return 1.0f;
    }
    const float r = 2.0f * kPi * cutoff_hz * dt;
    if (!std::isfinite(r)) {
        return 1.0f;
    }
    return r / (r + 1.0f);
}

} // namespace

OneEuroFilter::OneEuroFilter(float min_cutoff, float beta, float d_cutoff)
    : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {}

void OneEuroFilter::reset() {
    initialized_ = false;
    x_prev_ = 0.0f;
    dx_prev_ = 0.0f;
}

float OneEuroFilter::update(float value, float dt) {
    if (!std::isfinite(value)) {
        return initialized_ ? x_prev_ : 0.0f;
    }
    if (!initialized_) {
        initialized_ = true;
        x_prev_ = value;
        dx_prev_ = 0.0f;
        return value;
    }
    if (!std::isfinite(dt) || dt <= 1e-6f) {
        return x_prev_;
    }

    const float dx = std::clamp((value - x_prev_) / dt, -1e6f, 1e6f);
    const float a_d = smoothing_factor(d_cutoff_, dt);
    const float edx = dx_prev_ + a_d * (dx - dx_prev_);

    const float cutoff = min_cutoff_ + beta_ * std::fabs(edx);
    const float a = smoothing_factor(cutoff, dt);
    const float x = x_prev_ + a * (value - x_prev_);
    if (!std::isfinite(x) || !std::isfinite(edx)) {
        return x_prev_;
    }

    x_prev_ = x;
    dx_prev_ = edx;
    return x;
}

OneEuroFilter3D::OneEuroFilter3D(float min_cutoff, float beta, float d_cutoff)
    : fx_(min_cutoff, beta, d_cutoff),
      fy_(min_cutoff, beta, d_cutoff),
      fz_(min_cutoff, beta, d_cutoff) {}

void OneEuroFilter3D::reset() {
    fx_.reset();
    fy_.reset();
    fz_.reset();
}

Vec3 OneEuroFilter3D::update(const Vec3& value, float dt) {
    return {fx_.update(value.x, dt), fy_.update(value.y, dt), fz_.update(value.z, dt)};
}

} // namespace jaw
