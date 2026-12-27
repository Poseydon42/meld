#pragma once

#include <memory>

#include "interop/material.slang"
#include "scene/primitive.h"

class Object {
public:
    Object(const Primitive& primitive, std::shared_ptr<gpu::Material> material)
        : m_rootPrimitive(primitive)
        , m_material(material) { }

    const Primitive& getRootPrimitive() const { return m_rootPrimitive; }
    std::shared_ptr<gpu::Material> getMaterial() const { return m_material; }

private:
    Primitive m_rootPrimitive;
    std::shared_ptr<gpu::Material> m_material;
};
