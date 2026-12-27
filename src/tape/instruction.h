#pragma once

#include <vector>

#include "interop/instruction.slang"

class Instruction {
public:
    Instruction(gpu::Opcode opcode)
        : m_opcode(opcode) { }

    Instruction(gpu::Opcode opcode, size_t src)
        : m_opcode(opcode)
        , m_operands({ src }) { }

    Instruction(gpu::Opcode opcode, size_t lhs, size_t rhs)
        : m_opcode(opcode)
        , m_operands({ lhs, rhs }) { }

    Instruction(gpu::Opcode opcode, size_t op0, size_t op1, size_t op2)
        : m_opcode(opcode)
        , m_operands({ op0, op1, op2 }) { }

    Instruction(gpu::Opcode opcode, float value)
        : m_opcode(opcode) {
        m_floatImmediate = value;
    }

    Instruction(gpu::Opcode opcode, uint32_t value)
        : m_opcode(opcode) {
        m_uintImmediate = value;
    }

    gpu::Opcode opcode() const { return m_opcode; }
    size_t operand(uint32_t index) const { return m_operands[index]; }
    float floatImmediate() const { return m_floatImmediate; }
    uint32_t uintImmediate() const { return m_uintImmediate; }

    size_t operandCount() const;
    bool hasImmediate() const;

    bool operator==(const Instruction& rhs) const;

    size_t hash() const;

private:
    gpu::Opcode m_opcode;
    std::vector<size_t> m_operands;
    union {
        float m_floatImmediate;
        uint32_t m_uintImmediate;
    };
};
