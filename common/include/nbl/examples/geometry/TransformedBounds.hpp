// Copyright (C) 2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#pragma once

#include "nbl/core/declarations.h"
#include "aabbox3d.h"
#include "nbl/builtin/hlsl/shapes/aabb.hlsl"

namespace nbl::examples
{

// The mesh packer and LoD library still exchange core boxes.
inline hlsl::shapes::AABB<3> meshBounds(const core::aabbox3df& box)
{
    return {
        hlsl::float32_t3(box.MinEdge.X, box.MinEdge.Y, box.MinEdge.Z),
        hlsl::float32_t3(box.MaxEdge.X, box.MaxEdge.Y, box.MaxEdge.Z)
    };
}

inline void addTransformedBox(hlsl::shapes::AABB<3>& bounds, const hlsl::shapes::AABB<3>& box, const hlsl::float32_t3x4& transform)
{
    // The engine's affine AABB transform currently omits the translation column.
    const auto columns = hlsl::transpose(transform);
    auto minimum = columns[3];
    auto maximum = columns[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto a = columns[axis] * box.minVx[axis];
        const auto b = columns[axis] * box.maxVx[axis];
        minimum += hlsl::min(a, b);
        maximum += hlsl::max(a, b);
    }
    bounds.addPoint(minimum);
    bounds.addPoint(maximum);
}

}
