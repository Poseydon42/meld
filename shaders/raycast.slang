#include "interop/material.slang"
#include "interop/primitive.slang"
#include "interop/ray.slang"
#include "interop/scene.slang"
#include "interop/wave_data.slang"
#include "random.slang"

namespace gpu {

[vk::binding(0, 0)]
[format("rgba32f")]
RWTexture2D g_Backbuffer[4]; // FIXME: for now, this needs to be kept in sync with the CPU code; eventually it will be detected automatically

[vk::binding(1, 0)]
ConstantBuffer<Scene, ScalarDataLayout> g_Scene;

[vk::binding(2, 0)]
StructuredBuffer<Primitive, ScalarDataLayout> g_Primitives;

[vk::binding(3, 0)]
StructuredBuffer<Material, ScalarDataLayout> g_Materials;

[vk::binding(4, 0)]
RWStructuredBuffer<Ray, ScalarDataLayout> g_Rays;

[vk::binding(5, 0)]
RWStructuredBuffer<uint, ScalarDataLayout> g_RayCountInWave;

[vk::push_constant]
ConstantBuffer<WaveData, ScalarDataLayout> g_WaveData;

const static float minEpsilon = 0.0001;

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

float sceneSdf(float3 point, out uint minDistancePrimitiveIndex) {
    float minDistance = 1.0 / 0.0;
    for (uint idx = 0; idx < g_Scene.numPrimitives; idx++) {
        float distance = distanceToPrimitive(idx, point);
        distance = abs(distance);
        if (distance < minDistance) {
            minDistance = distance;
            minDistancePrimitiveIndex = idx;
        }
    }
    InterlockedAdd(g_Scene.metrics.sdfEvaluations, 1);
    return minDistance;
}

void rayMarch(float3 rayOrigin, float3 rayDirection, out float3 hitPosition, out uint hitPrimitiveIndex) {
    float travelledDistance = 0.0;
    uint numSteps = 0;

    float relaxationFactor = 1.5;
    float previousMinDistance = 0.0;
    float previousStepLength = 0.0;
    while (travelledDistance < 10000.0 && numSteps < 1024) {
        uint minDistancePrimitiveIndex;
        float minDistance = sceneSdf(rayOrigin + travelledDistance * rayDirection, minDistancePrimitiveIndex);

        bool relaxationFailed = relaxationFactor > 1.0 && previousMinDistance + minDistance < previousStepLength;
        if (relaxationFailed) {
            float stepBackDistance = previousStepLength - previousMinDistance;

            previousStepLength -= stepBackDistance;
            travelledDistance -= stepBackDistance;
            relaxationFactor = 1.0;

            continue;
        }

        if (minDistance < minEpsilon) {
            hitPosition = rayOrigin + travelledDistance * rayDirection;
            hitPrimitiveIndex = minDistancePrimitiveIndex;
            return;
        }

        previousStepLength = minDistance * relaxationFactor;
        previousMinDistance = minDistance;

        travelledDistance += previousStepLength;
        numSteps++;
    }
    hitPosition = rayOrigin + travelledDistance * rayDirection;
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

[require(spvGroupNonUniform, spvGroupNonUniformBallot, spvGroupNonUniformArithmetic)]
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID) {
    uint rayIndex = threadId.x;
    uint waveIndex = threadId.y;
    if (rayIndex >= g_RayCountInWave[waveIndex])
        return;

    Ray ray = g_Rays[rayIndex];
    if (ray.depth > g_Scene.maxRayDepth)
        return;

    uint raysTracedInWave = WaveActiveSum(1);
    if (WaveIsFirstLane()) {
        InterlockedAdd(g_Scene.metrics.raysTraced, raysTracedInWave);
    }

    RandomNumberGenerator rng = RandomNumberGenerator(ray.randomSeed);

    float3 hitPosition;
    uint hitPrimitiveIndex;
    rayMarch(ray.origin, ray.direction, hitPosition, hitPrimitiveIndex);

    float3 normal = 0.0;
    bool hitFromFront = true;
    uint materialIndex = g_Scene.backgroundMaterialIndex;
    if (hitPrimitiveIndex != -1) {
        normal = normalAt(hitPrimitiveIndex, hitPosition);
        hitFromFront = dot(ray.direction, normal) < 0.0;
        materialIndex = g_Primitives[hitPrimitiveIndex].materialIndex;
        
        for (uint it = 0; it < 4; it++) {
            normal = normalAt(hitPrimitiveIndex, hitPosition);
            hitPosition -= normal * distanceToPrimitive(hitPrimitiveIndex, hitPosition);
        }
    }

    if (!hitFromFront)
        normal = -normal;
    Material material = g_Materials[materialIndex];

    bool rayAbsorbed = false;
    bool rayRefracted = false;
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
        
        float cosTheta = dot(-ray.direction, normal);
        float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
        if (refractionIndex * sinTheta > 1.0 || reflectance(cosTheta, refractionIndex) > rng.uniform(0.0, 1.0)) {
            ray.direction = reflect(ray.direction, normal);
        }
        else {
            ray.direction = refract(ray.direction, normal, refractionIndex);
            rayRefracted = true;
        }
        break;
    case MaterialType::SimpleSky:
        rayAbsorbed = true;
        break;
    }

    ray.depth += 1;
    ray.accumulatedColor += ray.attenuation * material.emission;
    ray.attenuation *= materialAttenuation;

    bool rayEnded = ray.depth == g_Scene.maxRayDepth || rayAbsorbed;
    if (rayEnded) {
        float3 existingColor = srgbToLinear(g_Backbuffer[g_WaveData.readFromBackbuffer][ray.pixelCoordinates].rgb);
        float3 newColor = (existingColor * (g_WaveData.sampleIndex - 1) + ray.accumulatedColor) / (float)g_WaveData.sampleIndex;
        g_Backbuffer[g_WaveData.writeToBackbuffer][ray.pixelCoordinates] = float4(linearToSrgb(newColor), 1.0);
        return;
    } else {
        float offset = 2.0 * minEpsilon;
        if (rayRefracted)
            offset = -offset;
        ray.origin = hitPosition + normal * offset;
        ray.direction = normalize(ray.direction);
        ray.randomSeed = rng.next();
    }

    uint rayOutputIndexBase = 0;
    uint rayOutputOffsetInBatch = WavePrefixCountBits(!rayEnded);
    uint raysInCurrentBatch = WaveActiveSum(!rayEnded);
    if (WaveIsFirstLane()) {
        InterlockedAdd(g_RayCountInWave[waveIndex + 1], raysInCurrentBatch, rayOutputIndexBase);
    }
    rayOutputIndexBase = WaveReadLaneFirst(rayOutputIndexBase);
    uint rayOutputIndex = rayOutputIndexBase + rayOutputOffsetInBatch;

    g_Rays[rayOutputIndex] = ray;
}

}
