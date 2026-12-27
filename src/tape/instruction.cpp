#include "instruction.h"

#include <cassert>

size_t Instruction::operandCount() const {
    switch (m_opcode) {
    case gpu::Opcode::Arg:
    case gpu::Opcode::Const:
    case gpu::Opcode::End:
        return 0;

    case gpu::Opcode::Inv:
    case gpu::Opcode::Sqrt:
        return 1;

    case gpu::Opcode::Add:
    case gpu::Opcode::Sub:
    case gpu::Opcode::Mul:
    case gpu::Opcode::Step:
    case gpu::Opcode::Min:
        return 2;

    case gpu::Opcode::Select:
        return 3;

    default:
        assert(false && "Unknown opcode");
        return 0;
    }
}

bool Instruction::hasImmediate() const {
    return m_opcode == gpu::Opcode::Const;
}

bool Instruction::operator==(const Instruction& rhs) const {
    if (m_opcode != rhs.opcode())
        return false;

    for (uint32_t i = 0; i < operandCount(); i++)
        if (operand(i) != rhs.operand(i))
            return false;

    if (hasImmediate() && uintImmediate() != rhs.uintImmediate())
        return false;

    return true;
}

size_t Instruction::hash() const {
    auto result = static_cast<size_t>(opcode());
    auto shift = 8;
    for (size_t i = 0; i < operandCount(); i++) {
        result ^= operand(i) << shift;
        shift += 8;
    }
    if (hasImmediate())
        result ^= static_cast<size_t>(uintImmediate()) << 32;
    return result;
}
