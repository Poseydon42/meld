#pragma once

#include "interop.slang"

#define GPU_INTERPRETER_REGISTER_COUNT 16

namespace gpu {

enum Opcode : uint8_t {
    // Loads the argument at src0 into dst0
    Arg,

    // Loads the float constant that follows this value into dst0
    Const,

    // dst0 = src0 + src1
    Add,

    // dst0 = src0 - src1
    Sub,

    // dst0 = src0 * src1
    Mul,

    // dst0 = 1.0 / src0
    Inv,

    // dst0 = sqrt(src0)
    Sqrt,

    // dst0 = (src0 < src1) ? 0.0 : 1.0
    Step,

    // dst0 = (src0 == 0.0) ? src1 : src2
    Select,

    // dst0 = min(src0, src1)
    Min,

    // Marks the end of the tape
    End,
};

static const uint opcodeOffset = 24;
static const uint opcodeMask = 0xFF;

static const uint src0Offset = 20;
static const uint src1Offset = 16;
static const uint src2Offset = 12;
static const uint dst0Offset = 8;
static const uint regIndexMask = 0x0F;

}