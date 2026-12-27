#pragma once

#include <optional>
#include <vector>

#include "tape/instruction.h"

class Program {
public:
    const Instruction& getInstruction(size_t instrId) const { return m_instructions[instrId]; }

    size_t addInstruction(Instruction instr);

    std::optional<size_t> terminator() const { return m_terminator; }
    void setTerminator(size_t terminator) { m_terminator = terminator; }

private:
    std::vector<Instruction> m_instructions;
    std::optional<size_t> m_terminator;
};
