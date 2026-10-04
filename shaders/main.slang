import random;

#include "interop/material.slang"
#include "interop/primitive.slang"
#include "interop/ray.slang"
#include "interop/scene.slang"

[vk::binding(0, 0)]
RWTexture2D g_Output;

[vk::binding(1, 0)]
ConstantBuffer<Scene, ScalarDataLayout> g_Scene;

[vk::binding(2, 0)]
StructuredBuffer<Primitive, ScalarDataLayout> g_Primitives;

[vk::binding(3, 0)]
StructuredBuffer<Material, ScalarDataLayout> g_Materials;

[vk::binding(4, 0)]
StructuredBuffer<Ray, ScalarDataLayout> g_Rays;

float distanceToPrimitive(uint primitiveIndex, float3 point) {
    Primitive primitive = g_Primitives[primitiveIndex];
    return length(point - primitive.center) - primitive.radius;
}

float3 normalAt(uint primitiveIndex, float3 point) {
    const float epsilon = 0.001;
    float3 normal = float3(
        distanceToPrimitive(primitiveIndex, point + float3(epsilon, 0.0, 0.0)) - distanceToPrimitive(primitiveIndex, point - float3(epsilon, 0.0, 0.0)),
        distanceToPrimitive(primitiveIndex, point + float3(0.0, epsilon, 0.0)) - distanceToPrimitive(primitiveIndex, point - float3(0.0, epsilon, 0.0)),
        distanceToPrimitive(primitiveIndex, point + float3(0.0, 0.0, epsilon)) - distanceToPrimitive(primitiveIndex, point - float3(0.0, 0.0, epsilon)));
    return normalize(normal);
}

void rayMarch(float3 rayOrigin, float3 rayDirection, out float3 hitPosition, out uint hitPrimitiveIndex) {
    float3 currentPos = rayOrigin;
    float travelledDistance = 0.0;
    uint numSteps = 0;
    while (travelledDistance < 1000000.0 && numSteps < 32768) {
        float minDistance = 1.0 / 0.0;
        uint minDistancePrimitiveIndex;
        for (uint idx = 0; idx < g_Scene.numPrimitives; idx++) {
            float distance = distanceToPrimitive(idx, currentPos);
            distance = abs(distance);
            if (distance < minDistance) {
                minDistance = distance;
                minDistancePrimitiveIndex = idx;
            }
        }

        if (minDistance < 0.0001 && travelledDistance > 0.0001) {
            hitPosition = currentPos;
            hitPrimitiveIndex = minDistancePrimitiveIndex;
            return;
        }

        travelledDistance += minDistance;
        currentPos = rayOrigin + rayDirection * travelledDistance;
        numSteps++;
    }
    hitPosition = currentPos;
    hitPrimitiveIndex = -1;
}

float3 linearToSrgb(float3 linear) {
    return pow(linear, float3(1.0 / 2.2));
}

float3 srgbToLinear(float3 srgb) {
    return pow(srgb, float3(2.2));
}

float3 refract(float3 in, float3 normal, float refractionRatio) {
    float cosTheta = dot(-in, normal);
    float3 refractedPerpendicular = refractionRatio * (in + cosTheta * normal);
    float3 refractedParallel = -sqrt(abs(1.0 - dot(refractedPerpendicular, refractedPerpendicular))) * normal;
    return refractedPerpendicular + refractedParallel;
}

float reflectance(float cosine, float refractionRatio) {
    float r0 = (1.0 - refractionRatio) / (1.0 + refractionRatio);
    r0 *= r0;
    return r0 + (1.0 - r0) * pow(1.0 - cosine, 5.0);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID) {
    uint rayIndex = threadId.x;
    
    float3 color = 0.0;
    float3 attenuation = 1.0;
    Ray ray = g_Rays[rayIndex];
    RandomNumberGenerator rng = RandomNumberGenerator(ray.randomSeed);
    uint raysTraced = 0;
    for (uint bounceIdx = 0; bounceIdx <= g_Scene.maxBounces; bounceIdx++) {
        float3 hitPosition;
        uint hitPrimitiveIndex;
        rayMarch(ray.origin, ray.direction, hitPosition, hitPrimitiveIndex);
        raysTraced++;

        uint materialIndex = hitPrimitiveIndex == -1 ? g_Scene.backgroundMaterialIndex : g_Primitives[hitPrimitiveIndex].materialIndex;
        Material material = g_Materials[materialIndex];
        color += attenuation * material.emission;
        
        if (hitPrimitiveIndex == -1)
            break;

        float3 normal = normalAt(hitPrimitiveIndex, hitPosition);
        bool hitFromFront = dot(ray.direction, normal) < 0.0;

        bool rayAbsorbed = false;
        float3 materialAttenuation = 1.0;
        switch (material.type) {
        case MaterialType::Lambertian:
            ray.direction = normal + rng.randomInUnitSphere();
            materialAttenuation = material.albedo;
            break;
        case MaterialType::Metal:
            ray.direction = reflect(ray.direction, normal);
            ray.direction += rng.randomInUnitSphere() * material.fuzziness;
            if (dot(ray.direction, normal) <= 0.0)
                rayAbsorbed = true;
            materialAttenuation = material.albedo;
            break;
        case MaterialType::Dielectric:
            float refractionIndex = hitFromFront ? (1.0 / material.refractionIndex) : material.refractionIndex;
            float3 adjustedNormal = hitFromFront ? normal : -normal;

            float cosTheta = dot(-ray.direction, adjustedNormal);
            float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
            if (refractionIndex * sinTheta > 1.0 || reflectance(cosTheta, refractionIndex) > rng.uniform(0.0, 1.0))
                ray.direction = reflect(ray.direction, adjustedNormal);
            else
                ray.direction = refract(ray.direction, adjustedNormal, refractionIndex);

            materialAttenuation = 1.0;
            break;
        }

        if (rayAbsorbed)
            break;
        ray.direction = normalize(ray.direction);
        ray.origin = hitPosition + ray.direction * 0.0001; // Offset the ray origin to avoid immediate self-intersection
        attenuation *= materialAttenuation;
    }

    float3 existingColor = g_Output[ray.pixelCoordinates].rgb;
    float3 existingLinearColor = srgbToLinear(existingColor);
    float3 newLinearColor = existingLinearColor + color * (1.0 / float(g_Scene.samplesPerPixel));
    float3 gammaCorrectedColor = linearToSrgb(newLinearColor);
    g_Output[ray.pixelCoordinates] = float4(gammaCorrectedColor, 1.0);

    uint64_t totalRaysTraced = WaveActiveSum(raysTraced);
    uint64_t maxRayDepth = WaveActiveMax(raysTraced);
    if (WaveIsFirstLane()) {
        InterlockedAdd(g_Scene.metrics.raysTraced, totalRaysTraced);
        InterlockedAdd(g_Scene.metrics.accumulatedMaxRayDepth, maxRayDepth);
        InterlockedAdd(g_Scene.metrics.totalWaves, 1);
    }
}
