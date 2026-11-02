#include "interop/scene.slang"
#include "interop/ray.slang"
#include "random.slang"

namespace gpu {

[vk::binding(0, 0)]
ConstantBuffer<Scene, ScalarDataLayout> g_Scene;

[vk::binding(1, 0)]
RWStructuredBuffer<Ray, ScalarDataLayout> g_Rays;

[vk::binding(2, 0)]
RWStructuredBuffer<uint> g_RayCountInWave;

[shader("compute")]
[numthreads(16, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID) {
    uint2 pixelCoord = threadId.xy;
    uint2 imageSize = g_Scene.camera.imageDimensions;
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
    float3 pixelPosition = camera.position + cameraForward * camera.focalLength + normalizedCoord.x * width * cameraRight + normalizedCoord.y * height * cameraUp;

    float3 rayOrigin = camera.position;
    float3 rayDirection = normalize(pixelPosition - rayOrigin);

    uint rayIndex = pixelCoord.y * imageSize.x + pixelCoord.x;
    g_Rays[rayIndex] = {
        rayOrigin, rayDirection,
        pixelCoord, 0,
        float3(0.0), float3(1.0),
        rng.next()
    };

    if (rayIndex == 0) {
        g_RayCountInWave[0] = imageSize.x * imageSize.y;
        
        // Reset the ray count from the previous sample iteration
        for (uint waveIdx = 1; waveIdx < g_Scene.maxRayDepth; waveIdx++) {
            g_RayCountInWave[waveIdx] = 0;
        }
    }
}

}
