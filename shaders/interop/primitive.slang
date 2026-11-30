#pragma once

#include "interop.slang"

namespace gpu {

struct Primitive {
    float3 center;
    float radius;
    uint materialIndex;
};

}
