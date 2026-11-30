#pragma once

#include "interop.slang"

namespace gpu {

enum MaterialType : uint {
    Lambertian = 0,
    Metal = 1,
    Dielectric = 2,
    SimpleSky = 3,
};

struct Material {
    float3 albedo;
    float3 emission;
    float fuzziness;
    float refractionIndex;
    MaterialType type;
};

}
