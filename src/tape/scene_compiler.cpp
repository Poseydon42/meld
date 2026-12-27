#include "scene_compiler.h"

#include <cassert>
#include <glm/glm.hpp>
#include <optional>
#include <utility>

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

Program compileScene(const Scene& scene, const std::unordered_map<const gpu::Material*, uint32_t>& materialIndexMap) {
    Program program;

    std::optional<size_t> lastEvaluatedDistance = std::nullopt;
    std::optional<size_t> lastEvaluatedMaterialIndex = std::nullopt;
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

        uint32_t materialIndex = materialIndexMap.at(object.getMaterial().get());
        size_t materialIndexValue = program.addInstruction(Instruction(gpu::Opcode::Const, materialIndex));

        assert((lastEvaluatedDistance.has_value() ^ lastEvaluatedMaterialIndex.has_value()) == 0);
        if (lastEvaluatedDistance.has_value()) {
            auto selectCondition = program.addInstruction(Instruction(gpu::Opcode::Step, lastEvaluatedDistance.value(), primitiveDistanceValue));
            
            auto minDistance = Instruction(gpu::Opcode::Select, selectCondition, lastEvaluatedDistance.value(), primitiveDistanceValue);
            lastEvaluatedDistance = program.addInstruction(std::move(minDistance));

            auto materialIndex = Instruction(gpu::Opcode::Select, selectCondition, lastEvaluatedMaterialIndex.value(), materialIndexValue);
            lastEvaluatedMaterialIndex = program.addInstruction(std::move(materialIndex));
        } else {
            lastEvaluatedDistance = primitiveDistanceValue;
            lastEvaluatedMaterialIndex = materialIndexValue;
        }
    }

    if (lastEvaluatedDistance.has_value()) {
        program.setDistanceValue(lastEvaluatedDistance.value());
        program.setMaterialIndexValue(lastEvaluatedMaterialIndex.value());
    }

    return program;
}
