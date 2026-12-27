#pragma once

#include "interop/instruction.slang"

namespace gpu {

public struct Interpreter {
    public __init(StructuredBuffer<uint, ScalarDataLayout> instructions, uint firstInstruction) {
        m_reg = { 0.0 };
        m_instructions = instructions;
        m_nextInstruction = firstInstruction;
    }

    [mutating]
    public void evaluate(float4 parameters) {
        bool running = true;
        while (running) {
            var instruction = m_instructions[m_nextInstruction++];
            var opcode = (Opcode)((instruction >> opcodeOffset) & opcodeMask);
            var src0 = (instruction >> src0Offset) & regIndexMask;
            var src1 = (instruction >> src1Offset) & regIndexMask;
            var src2 = (instruction >> src2Offset) & regIndexMask;
            var dst0 = (instruction >> dst0Offset) & regIndexMask;

            switch (opcode) {
            case Opcode::Arg:
                m_reg[dst0] = parameters[src0];
                break;
            case Opcode::Const:
                var value = bit_cast<float>(m_instructions[m_nextInstruction++]);
                m_reg[dst0] = value;
                break;
            case Opcode::Add:
                m_reg[dst0] = m_reg[src0] + m_reg[src1];
                break;
            case Opcode::Sub:
                m_reg[dst0] = m_reg[src0] - m_reg[src1];
                break;
            case Opcode::Mul:
                m_reg[dst0] = m_reg[src0] * m_reg[src1];
                break;
            case Opcode::Inv:
                m_reg[dst0] = 1.0 / m_reg[src0];
                break;
            case Opcode::Sqrt:
                m_reg[dst0] = sqrt(m_reg[src0]);
                break;
            case Opcode::Step:
                m_reg[dst0] = (m_reg[src0] < m_reg[src1]) ? 0.0 : 1.0;
                break;
            case Opcode::Select:
                m_reg[dst0] = (m_reg[src0] == 0.0) ? m_reg[src1] : m_reg[src2];
                break;
            case Opcode::Min:
                m_reg[dst0] = min(m_reg[src0], m_reg[src1]);
                break;
            case Opcode::End:
                running = false;
                break;
            }
        }
    }

    float getFloatRegister(uint index) {
        return m_reg[index];
    }

    uint getUintRegister(uint index) {
        return bit_cast<uint>(m_reg[index]);
    }

    private float m_reg[GPU_INTERPRETER_REGISTER_COUNT];
    private StructuredBuffer<uint, ScalarDataLayout> m_instructions;
    private uint m_nextInstruction;
}

}
