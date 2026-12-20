#pragma once

#include "core/math_types.hpp"

namespace jaw {

class OneEuroFilter {
public:
    OneEuroFilter(float min_cutoff = 1.2f, float beta = 0.04f, float d_cutoff = 1.0f);

    void reset();
    float update(float value, float dt);

private:
    float min_cutoff_;
    float beta_;
    float d_cutoff_;
    bool initialized_ = false;
    float x_prev_ = 0.0f;
    float dx_prev_ = 0.0f;
};

class OneEuroFilter3D {
public:
    OneEuroFilter3D(float min_cutoff = 1.2f, float beta = 0.04f, float d_cutoff = 1.0f);

    void reset();
    Vec3 update(const Vec3& value, float dt);

private:
    OneEuroFilter fx_;
    OneEuroFilter fy_;
    OneEuroFilter fz_;
};

} // namespace jaw
