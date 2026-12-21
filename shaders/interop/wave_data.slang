#pragma once

#include "interop.slang"

namespace gpu {

struct WaveData {
    uint readFromBackbuffer;
    uint writeToBackbuffer;
    uint sampleIndex;
};

}
