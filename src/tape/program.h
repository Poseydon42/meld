#pragma once

#include <optional>
#include <vector>

#include "tape/instruction.h"

class Program {
public:
    const Instruction& getInstruction(size_t instrId) const { return m_instructions[instrId]; }

    size_t addInstruction(Instruction instr);

    std::optional<size_t> distanceValue() const { return m_distanceValue; }
    void setDistanceValue(size_t distanceValue) { m_distanceValue = distanceValue; }
    std::optional<size_t> materialIndexValue() const { return m_materialIndexValue; }
    void setMaterialIndexValue(size_t materialIndexValue) { m_materialIndexValue = materialIndexValue; }

private:
    std::vector<Instruction> m_instructions;
    
    std::optional<size_t> m_distanceValue;
    std::optional<size_t> m_materialIndexValue;
};
