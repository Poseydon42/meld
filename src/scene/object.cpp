#include "object.h"

gpu::Primitive Object::buildGPUPrimitive(uint32_t materialIndex) const {
    gpu::Primitive gpuPrimitive = {
        .center = m_rootPrimitive.center,
        .materialIndex = materialIndex,
    };

    switch (m_rootPrimitive.type) {
        case Primitive::Type::Sphere:
            gpuPrimitive.radius = m_rootPrimitive.sphere.radius;
            break;
    }

    return gpuPrimitive;
}
