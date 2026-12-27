cmake_minimum_required(VERSION 4.3)

project(meld CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)
find_package(unofficial-vulkan-memory-allocator-hpp CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(stb REQUIRED)
find_package(unofficial-spirv-reflect CONFIG REQUIRED)

set(SOURCES
    src/main.cpp
    src/renderer/renderer.cpp
    src/scene/object.cpp
    src/tape/instruction.cpp
    src/tape/program.cpp
    src/tape/scene_compiler.cpp
    src/tape/tape_compiler.cpp
    src/ui/ui_renderer.cpp
    src/ui/window.cpp
    src/vulkan/compute_job.cpp
    src/vulkan/resizable_buffer.cpp
    src/vulkan/vulkan_context.cpp
)

add_executable(meld ${SOURCES})
target_link_libraries(meld PRIVATE Vulkan::Vulkan unofficial::VulkanMemoryAllocator-Hpp::VulkanMemoryAllocator-Hpp imgui::imgui glfw glm::glm unofficial::spirv-reflect::spirv-reflect)
target_include_directories(meld PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/third_party/include ${CMAKE_CURRENT_SOURCE_DIR}/shaders ${Stb_INCLUDE_DIR})

find_program(SLANGC_EXECUTABLE slangc
    HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{SLANG_ROOT}/bin"
    REQUIRED)

set(SLANGC_ARGS -target spirv -profile spirv_1_5 -entry gpu::main -O3)

function(add_shaders TARGET_NAME)
    foreach(SHADER IN LISTS ARGN)
        get_filename_component(SHADER_ABS  "${SHADER}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        get_filename_component(SHADER_DIR  "${SHADER_ABS}" DIRECTORY)
        get_filename_component(SHADER_NAME "${SHADER_ABS}" NAME_WLE)
        set(SPV "${SHADER_DIR}/${SHADER_NAME}.spv")

        add_custom_command(
            OUTPUT  "${SPV}"
            COMMAND "${SLANGC_EXECUTABLE}" "${SHADER_ABS}" ${SLANGC_ARGS} -o "${SPV}"
            DEPENDS "${SHADER_ABS}"
            COMMENT "slangc: ${SHADER_NAME}.slang -> ${SHADER_NAME}.spv"
            VERBATIM
        )

        target_sources(${TARGET_NAME} PRIVATE "${SPV}")
    endforeach()
endfunction()

add_shaders(meld
    shaders/raycast.slang
    shaders/raygen.slang
)
