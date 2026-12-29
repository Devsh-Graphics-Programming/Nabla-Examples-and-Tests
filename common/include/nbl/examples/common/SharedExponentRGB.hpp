// Copyright (C) 2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include "nbl/builtin/hlsl/format/shared_exp.hlsl"
#include "nbl/builtin/hlsl/tgmath.hlsl"

namespace nbl::examples
{

// Match builtin/glsl/format/encode.glsl and decode.glsl. These shaders round
// mantissas to the nearest integer and put the red sign in the lowest sign bit.
template<typename Storage>
struct SharedExponentRGB
{
    using format_t = hlsl::format::shared_exp<Storage, 3, 7>;
    using limits_t = hlsl::numeric_limits<format_t>;
    static constexpr int Bits = limits_t::digits;
    static constexpr int Bias = -limits_t::min_exponent;
    static constexpr int SignOffset = 3 * Bits + format_t::ExponentBits;

    static uint64_t encode(const hlsl::float32_t3& rgb)
    {
        const float maxValue = std::ldexp(float(limits_t::MantissaMask), limits_t::max_exponent - Bits);
        const auto magnitude = limits_t::is_signed ? hlsl::abs(rgb) : hlsl::max(rgb, hlsl::float32_t3(0.f));
        const auto value = hlsl::min(magnitude, hlsl::float32_t3(maxValue));
        const float peak = std::max({value.x, value.y, value.z});
        int exponent;
        (void)std::frexp(peak, &exponent);
        exponent = peak == 0.f ? -Bias : std::max(exponent, -Bias);
        if (std::ldexp(peak, Bits - exponent) + 0.5f >= float(1u << Bits))
            ++exponent;

        uint64_t packed = uint64_t(exponent + Bias) << (3 * Bits);
        for (int i = 0; i < 3; ++i)
        {
            const auto mantissa = uint64_t(std::ldexp(value[i], Bits - exponent) + 0.5f);
            packed |= mantissa << (Bits * i);
            if constexpr (limits_t::is_signed)
                packed |= uint64_t(std::bit_cast<uint32_t>(rgb[i]) >> 31) << (SignOffset + i);
        }
        return packed;
    }

    static hlsl::float32_t3 decode(uint64_t packed)
    {
        const int exponent = int((packed >> (3 * Bits)) & limits_t::ExponentMask) - Bias;
        hlsl::float32_t3 rgb;
        for (int i = 0; i < 3; ++i)
        {
            const auto mantissa = (packed >> (Bits * i)) & limits_t::MantissaMask;
            rgb[i] = std::ldexp(float(mantissa), exponent - Bits);
            if constexpr (limits_t::is_signed)
                if (packed & (uint64_t(1) << (SignOffset + i)))
                    rgb[i] = -rgb[i];
        }
        return rgb;
    }
};

using RGB18E7S3 = SharedExponentRGB<int64_t>;
using RGB19E7 = SharedExponentRGB<uint64_t>;

}
