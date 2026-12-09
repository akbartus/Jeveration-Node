# Builds PrismML's llama.cpp fork (vendor/llama.cpp, checked out and patched by bin/build-native.js) as shared libraries,
# plus the forwarding shim (shim.cpp -> libjnshim / jnshim.dll). Driven by bin/build-native.js; usable by hand too:
#   cmake -S native -B vendor/build -DCMAKE_BUILD_TYPE=Release [-DGGML_METAL=ON | -DGGML_CUDA=ON | -DGGML_VULKAN=ON]
#   cmake --build vendor/build --config Release --target jnshim
# Every library lands in <build>/bin (with a Visual Studio generator: <build>/bin/Release).
cmake_minimum_required(VERSION 3.14...3.28)
project(jnshim C CXX)

set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/llama.cpp" CACHE PATH "the llama.cpp checkout")
if (NOT EXISTS "${LLAMA_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "no llama.cpp checkout at ${LLAMA_DIR}: run `npm run build-native` (bin/build-native.js)")
endif()

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# shared libraries only, and only the parts we use: llama, ggml, mtmd (no tools, tests, examples, server, curl)
set(BUILD_SHARED_LIBS      ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP        OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD       ON  CACHE BOOL "" FORCE)
set(LLAMA_CURL             OFF CACHE BOOL "" FORCE)

# all libraries side by side in one folder, finding each other there (macOS @loader_path, Linux $ORIGIN; Windows looks
# next to the loading DLL / on PATH, see src/ffi.js)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
elseif (UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif()

add_subdirectory(${LLAMA_DIR} llama.cpp)

add_library(jnshim SHARED shim.cpp)
target_compile_features(jnshim PRIVATE cxx_std_17)
# llama / ggml / mtmd bring their public include folders; clip.h and clip-impl.h sit next to mtmd.h
target_include_directories(jnshim PRIVATE "${LLAMA_DIR}/tools/mtmd")
target_link_libraries(jnshim PRIVATE mtmd llama ggml ggml-base)
if (MSVC)
    # MSVC names it jnshim.dll (no "lib" prefix), like llama.dll and ggml.dll; quiet the fopen deprecation warnings
    target_compile_definitions(jnshim PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(jnshim PRIVATE /utf-8)
endif()
