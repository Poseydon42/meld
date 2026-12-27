#pragma once

#include <span>
#include <unordered_map>
#include <vector>

#include "tape/program.h"

class TapeCompiler {
public:
    TapeCompiler(Program program)
        : m_program(std::move(program)) { }

    static std::vector<uint32_t> compile(Program program);

private:
    Program m_program;

    std::vector<uint32_t> compileImpl();

    std::vector<size_t> schedule() const;
    std::unordered_map<size_t, size_t> computeLastUses(std::span<const size_t> scheduledInstructions) const;
    std::unordered_map<size_t, uint32_t> allocateRegisters(
        std::span<const size_t> scheduledInstructions, const std::unordered_map<size_t, size_t>& lastUses) const;
    std::vector<uint32_t> createTape(
        std::span<const size_t> scheduledInstructions, const std::unordered_map<size_t, uint32_t>& allocatedRegisters) const;
};
