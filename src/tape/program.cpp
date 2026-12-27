#include "program.h"

#include <cassert>

size_t Program::addInstruction(Instruction instr) {
    auto index = m_instructions.size();
    m_instructions.push_back(std::move(instr));

    return index;
}
