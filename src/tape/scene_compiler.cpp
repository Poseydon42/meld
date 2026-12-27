#include "scene_compiler.h"

#include <cassert>
#include <glm/glm.hpp>
#include <optional>

size_t compileSquaredDistanceFromArgToConstant(Program& program, uint32_t argIndex, float value) {
    auto loadedArg = program.addInstruction(Instruction(gpu::Opcode::Arg, argIndex));
    auto loadedValue = program.addInstruction(Instruction(gpu::Opcode::Const, value));
    auto difference = program.addInstruction(Instruction(gpu::Opcode::Sub, loadedArg, loadedValue));
    auto differenceSquared = program.addInstruction(Instruction(gpu::Opcode::Mul, difference, difference));
    return differenceSquared;
}

size_t compileDistanceToPoint(Program& program, glm::vec3 point) {
    auto dxSquared = compileSquaredDistanceFromArgToConstant(program, 0, point.x);
    auto dySquared = compileSquaredDistanceFromArgToConstant(program, 1, point.y);
    auto dzSquared = compileSquaredDistanceFromArgToConstant(program, 2, point.z);

    auto dxAndDySquared = program.addInstruction(Instruction(gpu::Opcode::Add, dxSquared, dySquared));
    auto squaredDistance = program.addInstruction(Instruction(gpu::Opcode::Add, dxAndDySquared, dzSquared));
    auto distance = program.addInstruction(Instruction(gpu::Opcode::Sqrt, squaredDistance));

    return distance;
}

size_t compileSphere(const Primitive& sphere, Program& program) {
    auto distanceToCenter = compileDistanceToPoint(program, sphere.center);
    auto radius = program.addInstruction(Instruction(gpu::Opcode::Const, sphere.sphere.radius));
    auto distance = program.addInstruction(Instruction(gpu::Opcode::Sub, distanceToCenter, radius));
    return distance;
}

Program compileScene(const Scene& scene) {
    Program program;

    std::optional<size_t> lastEvaluatedDistance = std::nullopt;
    for (const auto& object : scene.getObjects()) {
        const auto& primitive = object.getRootPrimitive();

        size_t primitiveDistanceValue;
        switch (primitive.type) {
        case Primitive::Type::Sphere:
            primitiveDistanceValue = compileSphere(primitive, program);
            break;
        default:
            assert(false && "Unknown primitive type");
            break;
        }

        if (lastEvaluatedDistance.has_value()) {
            auto minDistance = Instruction(gpu::Opcode::Min, lastEvaluatedDistance.value(), primitiveDistanceValue);
            lastEvaluatedDistance = program.addInstruction(std::move(minDistance));
        } else {
            lastEvaluatedDistance = primitiveDistanceValue;
        }
    }

    if (lastEvaluatedDistance.has_value())
        program.setTerminator(lastEvaluatedDistance.value());

    return program;
}
