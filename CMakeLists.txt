cmake_minimum_required(VERSION 4.3)

project(raytracer CXX)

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
    src/vulkan/compute_job.cpp
    src/vulkan/vulkan_context.cpp
)

add_executable(raytracer ${SOURCES})
target_link_libraries(raytracer PRIVATE Vulkan::Vulkan unofficial::VulkanMemoryAllocator-Hpp::VulkanMemoryAllocator-Hpp imgui::imgui glfw glm::glm unofficial::spirv-reflect::spirv-reflect)
target_include_directories(raytracer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/third_party/include ${CMAKE_CURRENT_SOURCE_DIR}/shaders ${Stb_INCLUDE_DIR})
