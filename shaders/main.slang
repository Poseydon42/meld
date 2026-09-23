import random;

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

struct Primitive {
    float3 center;
    float radius;
    uint materialIndex;
    uint padding[3];
};

enum MaterialType : uint {
    Lambertian = 0,
    Metal = 1,
    Dielectric = 2,
}

struct Material {
    float3 albedo;
    float3 emission;
    float fuzziness;
    float refractionIndex;
    MaterialType type;
}

[vk::binding(0, 0)]
RWTexture2D g_Output;

[vk::binding(1, 0)]
ConstantBuffer<Scene, ScalarDataLayout> g_Scene;

[vk::binding(2, 0)]
StructuredBuffer<Primitive> g_Primitives;

[vk::binding(3, 0)]
StructuredBuffer<Material, ScalarDataLayout> g_Materials;

float distanceToPrimitive(Primitive* primitive, float3 point) {
    return length(point - primitive.center) - primitive.radius;
}

float3 normalAt(Primitive* primitive, float3 point) {
    const float epsilon = 0.001;
    float3 normal = float3(
        distanceToPrimitive(primitive, point + float3(epsilon, 0.0, 0.0)) - distanceToPrimitive(primitive, point - float3(epsilon, 0.0, 0.0)),
        distanceToPrimitive(primitive, point + float3(0.0, epsilon, 0.0)) - distanceToPrimitive(primitive, point - float3(0.0, epsilon, 0.0)),
        distanceToPrimitive(primitive, point + float3(0.0, 0.0, epsilon)) - distanceToPrimitive(primitive, point - float3(0.0, 0.0, epsilon)));
    return normalize(normal);
}

void rayMarch(float3 rayOrigin, float3 rayDirection, out float3 hitPosition, out Primitive* hitPrimitive, out uint hitMaterialIndex) {
    float3 currentPos = rayOrigin;
    float travelledDistance = 0.0;
    uint numSteps = 0;
    while (travelledDistance < 1000000.0 && numSteps < 32768) {
        float minDistance = 1.0 / 0.0;
        Primitive* minDistancePrimitive;
        for (uint idx = 0; idx < g_Scene.numPrimitives; idx++) {
            Primitive* primitive = &g_Primitives[idx];
            float distance = distanceToPrimitive(primitive, currentPos);
            distance = abs(distance);
            if (distance < minDistance) {
                minDistance = distance;
                minDistancePrimitive = &g_Primitives[idx];
            }
        }

        if (minDistance < 0.0001 && travelledDistance > 0.0001) {
            hitPosition = currentPos;
            hitPrimitive = minDistancePrimitive;
            hitMaterialIndex = minDistancePrimitive.materialIndex;
            return;
        }

        travelledDistance += minDistance;
        currentPos = rayOrigin + rayDirection * travelledDistance;
        numSteps++;
    }
    hitPosition = currentPos;
    hitPrimitive = nullptr;
    hitMaterialIndex = g_Scene.backgroundMaterialIndex;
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
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID) {
    uint2 pixelCoord = threadId.xy;
    uint2 imageSize;
    g_Output.GetDimensions(imageSize.x, imageSize.y);

    RandomNumberGenerator rng = RandomNumberGenerator(threadId.x + threadId.y * 123456u + threadId.z * 123456789u);

    float2 randomPixelOffset = float2(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5));
    var normalizedCoord = (float2(pixelCoord) + float2(0.5) + randomPixelOffset) / float2(imageSize) * 2.0 - 1.0;
    normalizedCoord.y *= -1.0;

    Camera camera = g_Scene.camera;
    float aspectRatio = float(imageSize.x) / float(imageSize.y);
    float height = tan(radians(camera.verticalFov) / 2.0) * camera.focalLength;
    float width = height * aspectRatio;

    float3 cameraForward = normalize(camera.direction);
    float3 cameraRight = normalize(cross(cameraForward, camera.up));
    float3 cameraUp = normalize(cross(cameraRight, cameraForward));
    float3 pixelPosition = camera.position + 
        cameraForward * camera.focalLength + 
        normalizedCoord.x * width * cameraRight + 
        normalizedCoord.y * height * cameraUp;

    float3 rayOrigin = camera.position;
    float3 rayDirection = normalize(pixelPosition - rayOrigin);
    float3 color = 0.0;
    float3 attenuation = 1.0;
    for (uint bounceIdx = 0; bounceIdx <= g_Scene.maxBounces; bounceIdx++) {
        float3 hitPosition;
        Primitive* hitPrimitive;
        uint hitMaterialIndex;
        rayMarch(rayOrigin, rayDirection, hitPosition, hitPrimitive, hitMaterialIndex);

        Material material = g_Materials[hitMaterialIndex];
        color += attenuation * material.emission;

        if (hitPrimitive == nullptr)
            break;

        float3 normal = normalAt(hitPrimitive, hitPosition);
        bool hitFromFront = dot(rayDirection, normal) < 0.0;

        bool rayAbsorbed = false;
        float3 materialAttenuation = 1.0;
        switch (material.type) {
        case MaterialType::Lambertian:
            rayDirection = normal + rng.randomInUnitSphere();
            materialAttenuation = material.albedo;
            break;
        case MaterialType::Metal:
            rayDirection = reflect(rayDirection, normal);
            rayDirection += rng.randomInUnitSphere() * material.fuzziness;
            if (dot(rayDirection, normal) <= 0.0)
                rayAbsorbed = true;
            materialAttenuation = material.albedo;
            break;
        case MaterialType::Dielectric:
            float refractionIndex = hitFromFront ? (1.0 / material.refractionIndex) : material.refractionIndex;
            float3 adjustedNormal = hitFromFront ? normal : -normal;
            
            float cosTheta = dot(-rayDirection, adjustedNormal);
            float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
            if (refractionIndex * sinTheta > 1.0 || reflectance(cosTheta, refractionIndex) > rng.uniform(0.0, 1.0))
                rayDirection = reflect(rayDirection, adjustedNormal);
            else
                rayDirection = refract(rayDirection, adjustedNormal, refractionIndex);

            materialAttenuation = 1.0;
            break;
        }

        if (rayAbsorbed)
            break;
        rayDirection = normalize(rayDirection);
        rayOrigin = hitPosition + rayDirection * 0.0001; // Offset the ray origin to avoid immediate self-intersection
        attenuation *= materialAttenuation;
    }

    float3 existingColor = g_Output[pixelCoord].rgb;
    float3 existingLinearColor = srgbToLinear(existingColor);
    float3 newLinearColor = existingLinearColor + color * (1.0 / float(g_Scene.samplesPerPixel));
    float3 gammaCorrectedColor = linearToSrgb(newLinearColor);
    g_Output[pixelCoord] = float4(gammaCorrectedColor, 1.0);
}
