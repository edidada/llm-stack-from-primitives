cmake_minimum_required(VERSION 3.16)
project(llm_stack_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(flash_attention_cpu STATIC src/flash_attention_cpu.cpp)
target_include_directories(flash_attention_cpu PUBLIC include)
if(MSVC)
  target_compile_options(flash_attention_cpu PRIVATE /W4)
else()
  target_compile_options(flash_attention_cpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_executable(test_flash_attention tests/test_flash_attention.cpp)
target_link_libraries(test_flash_attention PRIVATE flash_attention_cpu)
add_test(NAME flash_attention_cpu COMMAND test_flash_attention)