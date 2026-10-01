#include "interop.slang"

struct Ray {
    float3 origin;
    float3 direction;
    uint2 pixelCoordinates;
    uint randomSeed;
};
