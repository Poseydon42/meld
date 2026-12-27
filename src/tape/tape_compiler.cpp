#include "tape_compiler.h"

#include <cassert>
#include <set>
#include <unordered_set>

#include "interop/instruction.slang"

std::vector<uint32_t> TapeCompiler::compile(Program program) {
    auto compiler = TapeCompiler(std::move(program));
    return compiler.compileImpl();
}

std::vector<uint32_t> TapeCompiler::compileImpl() {
    auto scheduledInstructions = schedule();
    auto lastUses = computeLastUses(scheduledInstructions);
    auto allocatedRegisters = allocateRegisters(scheduledInstructions, lastUses);
    auto tape = createTape(scheduledInstructions, allocatedRegisters);
    return tape;
}

std::vector<size_t> TapeCompiler::schedule() const {
    // Step 1: collect information about which instructions depend on which, using a DFS from the terminator
    std::unordered_map<size_t, std::unordered_set<size_t>> dependencies;

    std::vector<size_t> stack;
    assert(m_program.distanceValue().has_value() && m_program.materialIndexValue().has_value() && "Cannot schedule instructions of an incomplete program");
    stack.push_back(m_program.distanceValue().value());
    stack.push_back(m_program.materialIndexValue().value());
    while (!stack.empty()) {
        auto instrId = stack.back();
        stack.pop_back();
        const auto& instr = m_program.getInstruction(instrId);

        dependencies[instrId] = { }; // Create an empty set so that each instruction occurs in dependencies map.
        for (uint32_t i = 0; i < instr.operandCount(); i++) {
            auto operand = instr.operand(i);
            if (!dependencies.contains(operand))
                stack.push_back(operand);
            dependencies[instrId].insert(operand);
        }
    }

    // Step 2: find instructions that do not depend on any other instructions
    // NOTE: we sort such instructions in the descending order of the number of operands they have
    //       (scheduled or not) so that there's a higher chance that an instruction that uses a value
    //       is scheduled closely following the instruction that produces said value, keeping live
    //       ranges short.
    struct DependencyFreeInstructionComparator {
        const Program& program;

        bool operator()(size_t lhs, size_t rhs) const {
            return program.getInstruction(lhs).operandCount() > program.getInstruction(rhs).operandCount();
        }
    };
    std::set<size_t, DependencyFreeInstructionComparator> freeInstructions(DependencyFreeInstructionComparator { m_program });
    for (const auto& [instrId, instrOperands] : dependencies) {
        if (instrOperands.empty())
            freeInstructions.insert(instrId);
    }

    // Step 3: perform topological sorting of the program graph
    std::vector<size_t> schedule;
    while (!freeInstructions.empty()) {
        auto instrId = *freeInstructions.begin();
        freeInstructions.erase(freeInstructions.begin());

        schedule.push_back(instrId);
        dependencies.erase(instrId);
        for (auto& [otherInstr, otherInstrDependencies] : dependencies) {
            otherInstrDependencies.erase(instrId);
            if (otherInstrDependencies.empty())
                freeInstructions.insert(otherInstr);
        }
    }

    return schedule;
}

std::unordered_map<size_t, size_t> TapeCompiler::computeLastUses(std::span<const size_t> scheduledInstructions) const {
    std::unordered_map<size_t, size_t> result;
    for (size_t idx = 0; idx < scheduledInstructions.size(); idx++) {
        auto instrId = scheduledInstructions[idx];
        const auto& instr = m_program.getInstruction(instrId);

        result[instrId] = idx;
        for (auto operandIdx = 0; operandIdx < instr.operandCount(); operandIdx++) {
            auto operand = instr.operand(operandIdx);
            result[operand] = idx;
        }
    }
    return result;
}

std::unordered_map<size_t, uint32_t> TapeCompiler::allocateRegisters(
    std::span<const size_t> scheduledInstructions, const std::unordered_map<size_t, size_t>& lastUses) const {

    std::unordered_set<uint32_t> freeRegisters;
    for (uint32_t i = 0; i < GPU_INTERPRETER_REGISTER_COUNT; i++) {
        freeRegisters.insert(i);
    }

    std::unordered_map<size_t, uint32_t> result;
    for (size_t idx = 0; idx < scheduledInstructions.size(); idx++) {
        auto instrIdx = scheduledInstructions[idx];
        const auto& instr = m_program.getInstruction(instrIdx);

        assert(!freeRegisters.empty() && "Out of registers; spilling/rematerialization is not supported yet");
        auto reg = *freeRegisters.begin();
        freeRegisters.erase(freeRegisters.begin());
        result[instrIdx] = reg;

        for (size_t operandIdx = 0; operandIdx < instr.operandCount(); operandIdx++) {
            auto operand = instr.operand(operandIdx);
            if (lastUses.at(operand) == idx)
                freeRegisters.insert(result[operand]);
        }
    }

    return result;
}

std::vector<uint32_t> TapeCompiler::createTape(
    std::span<const size_t> scheduledInstructions, const std::unordered_map<size_t, uint32_t>& allocatedRegisters) const {

    std::vector<uint32_t> tape;
    for (auto instrIdx : scheduledInstructions) {
        const auto& instr = m_program.getInstruction(instrIdx);

        uint32_t tapeInstr = (static_cast<uint32_t>(instr.opcode()) & gpu::opcodeMask) << gpu::opcodeOffset;
        tapeInstr |= (allocatedRegisters.at(instrIdx) & gpu::regIndexMask) << gpu::dst0Offset;

        for (uint32_t operandIdx = 0; operandIdx < instr.operandCount(); operandIdx++) {
            auto operandReg = allocatedRegisters.at(instr.operand(operandIdx));
            switch (operandIdx) {
            case 0:
                tapeInstr |= (operandReg & gpu::regIndexMask) << gpu::src0Offset;
                break;
            case 1:
                tapeInstr |= (operandReg & gpu::regIndexMask) << gpu::src1Offset;
                break;
            case 2:
                tapeInstr |= (operandReg & gpu::regIndexMask) << gpu::src2Offset;
                break;
            default:
                assert(false && "Too many operands");
            }
        }

        if (instr.opcode() == gpu::Opcode::Arg)
            tapeInstr |= (instr.uintImmediate() & gpu::regIndexMask) << gpu::src0Offset;
        tape.push_back(tapeInstr);

        if (instr.hasImmediate())
            tape.push_back(instr.uintImmediate());
    }

    // This is a janky way to copy the result of the computation to registers 0 and 1,
    // so that the code that takes the result of the tape evaluation knows where to expect them
    // Essentially perform select cond, value, value, which gives you value regardless of what cond is,
    // so we just use register 0 for that
    auto distanceReg = allocatedRegisters.at(m_program.distanceValue().value());
    auto copyDistanceToReg0 = ((static_cast<uint32_t>(gpu::Opcode::Select) & gpu::opcodeMask) << gpu::opcodeOffset)
        | (0 << gpu::src0Offset)
        | (distanceReg << gpu::src1Offset)
        | (distanceReg << gpu::src2Offset)
        | (0 << gpu::dst0Offset);
    tape.push_back(copyDistanceToReg0);

    auto materialIndexReg = allocatedRegisters.at(m_program.materialIndexValue().value());
    auto copyMaterialIndexToReg1 = ((static_cast<uint32_t>(gpu::Opcode::Select) & gpu::opcodeMask) << gpu::opcodeOffset)
        | (0 << gpu::src0Offset)
        | (materialIndexReg << gpu::src1Offset)
        | (materialIndexReg << gpu::src2Offset)
        | (1 << gpu::dst0Offset);
    tape.push_back(copyMaterialIndexToReg1);

    tape.push_back(static_cast<uint32_t>(gpu::Opcode::End) << gpu::opcodeOffset);

    return tape;
}
