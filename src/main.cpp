#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <chrono>
#include <glm/glm.hpp>
#include <memory>
#include <random>
#include <stb_image_write.h>
#include <stop_token>
#include <thread>

#include "interop/material.slang"
#include "renderer/renderer.h"
#include "ui/ui_renderer.h"
#include "ui/window.h"
#include "vulkan/vulkan_context.h"

constexpr auto g_rendererConfig = Renderer::Config {
    .imageWidth = 1920,
    .imageHeight = 1080,
    .maxRayBounces = 8,
    .samplesPerPixel = 256,
};

static Scene setupScene() {
    auto camera = gpu::Camera {
        .position = glm::vec3(18.0f, 9.0f, 18.0f),
        .direction = -glm::vec3(18.0f, 9.0f, 18.0f),
        .up = glm::vec3(0.0f, 1.0f, 0.0f),
        .verticalFov = 75.0f,
        .focalLength = 1.0f,
        // TODO: this should not be a property of the camera, but rather a property of the renderer
        //       (it already is, as we supply it in Renderer::Config, so this duplicates that information
        //        and can lead to inconsistencies if they are not kept in sync)
        .imageDimensions = glm::vec2(g_rendererConfig.imageWidth, g_rendererConfig.imageHeight),
    };
    auto backgroundMaterial = gpu::Material {
        .albedo = glm::vec3(0.0f),
        .emission = glm::vec3(0.5f, 0.7f, 1.0f),
        .type = gpu::MaterialType::SimpleSky,
    };
    auto scene = Scene(backgroundMaterial, camera);

    auto groundMaterial = std::make_shared<gpu::Material>(gpu::Material {
        .albedo = glm::vec3(0.8f, 0.8f, 0.0f),
        .emission = glm::vec3(0.0f),
        .type = gpu::MaterialType::Lambertian,
    });
    auto ground = Object(Primitive {
                             .type = Primitive::Type::Sphere,
                             .center = glm::vec3(0.0f, -1000.5f, 0.0f),
                             .sphere = { .radius = 1000.0f },
                         },
        groundMaterial);
    scene.addObject(std::move(ground));

    std::mt19937 rng(69420);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int x = -3; x <= 3; x++) {
        for (int z = -3; z <= 3; z++) {
            float type = dist(rng);
            glm::vec3 color = glm::vec3(dist(rng), dist(rng), dist(rng));
            color *= color;

            std::shared_ptr<gpu::Material> material;
            if (type < 0.7f) {
                material = std::make_shared<gpu::Material>(gpu::Material {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .type = gpu::MaterialType::Lambertian,
                });
            } else if (type < 0.9f) {
                material = std::make_shared<gpu::Material>(gpu::Material {
                    .albedo = color,
                    .emission = glm::vec3(0.0f),
                    .fuzziness = dist(rng) * 0.3f,
                    .type = gpu::MaterialType::Metal,
                });
            } else {
                material = std::make_shared<gpu::Material>(gpu::Material {
                    .albedo = glm::vec3(1.0f),
                    .emission = glm::vec3(0.0f),
                    .refractionIndex = 1.5f,
                    .type = gpu::MaterialType::Dielectric,
                });
            }

            float radius = dist(rng) * 1.5f + 0.3f; // [0.3, 1.8]
            float centerX = 4.0f * x + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerZ = 4.0f * z + (2.0f * dist(rng) - 1.0f) * 0.8f;
            float centerY = radius + 1.5 * dist(rng);
            auto sphere = Object(Primitive {
                                     .type = Primitive::Type::Sphere,
                                     .center = glm::vec3(centerX, centerY, centerZ),
                                     .sphere = { .radius = radius },
                                 },
                material);

            scene.addObject(std::move(sphere));
        }
    }

    return scene;
}

int main() {
    auto instanceExtensions = Window::getRequiredInstanceExtensions();
    auto deviceExtensions = Window::getRequiredDeviceExtensions();
    VulkanContext vulkanContext(true, instanceExtensions, deviceExtensions);
    Window window(g_rendererConfig.imageWidth, g_rendererConfig.imageHeight, "Raytracer");
    window.initialize(vulkanContext);

    auto renderer = Renderer(g_rendererConfig, vulkanContext);
    std::jthread renderingThread([&](std::stop_token stopToken) {
        auto scene = setupScene();

        renderer.prepareForRendering(scene);

        while (!stopToken.stop_requested()) {
            using namespace std::literals::chrono_literals;

            renderer.topUpRenderQueue();
            std::this_thread::sleep_for(10ms);
        }
    });

    UIRenderer uiRenderer(window, vulkanContext, renderer);
    uiRenderer.run();

    return 0;
}
