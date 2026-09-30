#include "interop.slang"

struct Camera {
    float3 position;
    float3 direction;
    float3 up;
    float verticalFov;
    float focalLength;
};

struct Scene {
    Camera camera;
    uint backgroundMaterialIndex;
    uint samplesPerPixel;
    uint maxBounces;
    uint numPrimitives;
};
