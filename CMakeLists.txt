cmake_minimum_required(VERSION 3.14)
project(myllm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# llama.cpp лежит внутри проекта в ./llama.cpp
set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp")
set(LLAMA_BUILD_DIR "${LLAMA_DIR}/build" CACHE PATH "Путь к build-папке llama.cpp")
set(LLAMA_LIB_DIR "${LLAMA_BUILD_DIR}/bin")

if(NOT EXISTS "${LLAMA_DIR}/include/llama.h")
    message(FATAL_ERROR
        "Не найден ${LLAMA_DIR}/include/llama.h.\n"
        "Склонируй llama.cpp в папку llama.cpp внутри проекта.")
endif()

find_library(MYLLM_LLAMA_LIB
    NAMES llama
    PATHS "${LLAMA_LIB_DIR}"
    NO_DEFAULT_PATH)
if(NOT MYLLM_LLAMA_LIB)
    message(FATAL_ERROR
        "libllama не найден в ${LLAMA_LIB_DIR}.\n"
        "Сначала собери llama.cpp:\n"
        "  cmake -S llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=ON\n"
        "  cmake --build llama.cpp/build -j$(nproc)")
endif()

set(LLAMA_LIBS "${MYLLM_LLAMA_LIB}")
foreach(_lib ggml ggml-base ggml-cpu)
    find_library(_found_${_lib}
        NAMES ${_lib}
        PATHS "${LLAMA_LIB_DIR}"
        NO_DEFAULT_PATH)
    if(_found_${_lib})
        list(APPEND LLAMA_LIBS "${_found_${_lib}}")
    else()
        message(WARNING "Библиотека ${_lib} не найдена в ${LLAMA_LIB_DIR} — пропускаю.")
    endif()
endforeach()

add_executable(myllm main.cpp)
target_compile_definitions(myllm PRIVATE MYLLM_PROJECT_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

target_include_directories(myllm PRIVATE
    "${LLAMA_DIR}/include"
    "${LLAMA_DIR}/ggml/include"
    "${LLAMA_DIR}/src"
)

target_link_libraries(myllm PRIVATE
    ${LLAMA_LIBS}
    pthread
    dl
)

# Чтобы бинарник находил .so без LD_LIBRARY_PATH
set_target_properties(myllm PROPERTIES
    BUILD_RPATH "${LLAMA_LIB_DIR}"
    INSTALL_RPATH "${LLAMA_LIB_DIR}"
)
