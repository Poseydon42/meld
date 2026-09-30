#pragma once

#include <cstdint>
#include <fstream>
#include <string_view>
#include <vector>

namespace fs {
inline std::vector<uint8_t> readFile(std::string_view filePath) {
    std::ifstream file(filePath.data(), std::ios::binary);
    if (!file.is_open())
        return { };

    file.seekg(0, std::ios_base::end);
    auto fileSize = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios_base::beg);

    std::vector<uint8_t> buffer(fileSize);
    file.read(reinterpret_cast<char*>(buffer.data()), fileSize);
    return buffer;
}
}