#pragma once

#include "interop.slang"

#include "metrics.slang"

namespace gpu {

struct Camera {
    float3 position;
    float3 direction;
    float3 up;
    float verticalFov;
    float focalLength;
    uint2 imageDimensions;
};

struct Scene {
    Camera camera;
    uint backgroundMaterialIndex;
    uint samplesPerPixel;
    uint maxRayDepth;
    uint numPrimitives;
    Metrics* metrics;
};

}
