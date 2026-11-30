#pragma once

#include "interop.slang"

namespace gpu {

struct Metrics {
    uint64_t raysTraced;
    uint64_t sdfEvaluations;
};

}
