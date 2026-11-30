#pragma once

#include <span>
#include <vector>

#include "interop/material.slang"
#include "interop/scene.slang"
#include "scene/object.h"

class Scene {
public:
    Scene(gpu::Material backgroudMaterial, gpu::Camera camera)
        : m_backgroundMaterial(std::move(backgroudMaterial))
        , m_camera(std::move(camera)) { }

    std::span<const Object> getObjects() const { return m_objects; }
    void addObject(Object&& object) { m_objects.push_back(std::move(object)); }

    const gpu::Camera& getCamera() const { return m_camera; }
    void setCamera(gpu::Camera&& camera) { m_camera = std::move(camera); }

    const gpu::Material& getBackgroundMaterial() const { return m_backgroundMaterial; }

private:
    std::vector<Object> m_objects;
    gpu::Material m_backgroundMaterial;

    gpu::Camera m_camera;
};
