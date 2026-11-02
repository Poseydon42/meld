#pragma once

namespace gpu {

public struct RandomNumberGenerator {
    private uint m_state;

    public __init(uint seed) {
        m_state = seed;
    }

    [mutating]
    public uint next() {
        // From https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/
        uint oldState = m_state;
        m_state = oldState * 747796405u + 2891336453u;
        uint word = ((oldState >> ((oldState >> 28u) + 4u)) ^ oldState) * 277803737u;
        return (word >> 22u) ^ word;
    }

    [mutating]
    public float uniform() {
        return float(next()) / 4294967295.0;
    }

    [mutating]
    public float uniform(float min, float max) {
        return min + (max - min) * uniform();
    }

    [mutating]
    public float3 randomInUnitSphere() {
        float3 p;
        do {
            p = float3(uniform(-1.0, 1.0), uniform(-1.0, 1.0), uniform(-1.0, 1.0));
        } while (dot(p, p) >= 1.0 || dot(p, p) < 1e-15);
        return p;
    }

    [mutating]
    public float3 randomUnitVector() {
        return normalize(randomInUnitSphere());
    }

    [mutating]
    public float3 randomOnHemisphere(float3 normal) {
        float3 inUnitSphere = randomUnitVector();
        if (dot(inUnitSphere, normal) > 0.0) {
            return inUnitSphere;
        } else {
            return -inUnitSphere;
        }
    }
}

}
