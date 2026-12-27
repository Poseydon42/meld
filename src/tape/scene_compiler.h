#pragma once

#include <unordered_map>

#include "interop/material.slang"
#include "scene/scene.h"
#include "tape/program.h"

Program compileScene(const Scene& scene, const std::unordered_map<const gpu::Material*, uint32_t>& materialIndexMap);
