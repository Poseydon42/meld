#pragma once

#include "interop.slang"

namespace gpu {

struct Ray {
    float3 origin;
    float3 direction;
    uint2 pixelCoordinates;
    uint depth;

    float3 accumulatedColor;
    float3 attenuation;

    uint randomSeed;
};

}
