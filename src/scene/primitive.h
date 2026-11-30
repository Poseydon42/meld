#pragma once

#include <cstdint>
#include <glm/glm.hpp>

struct Primitive {
    enum class Type : uint8_t {
        Sphere = 0,
    } type;

    glm::vec3 center;

    union {
        struct {
            float radius;
        } sphere;
    };
};
