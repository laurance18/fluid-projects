cmake_minimum_required(VERSION 3.21)

project(fluid_main LANGUAGES CXX)

find_package(raylib CONFIG REQUIRED)

add_executable(fluid_main cpp/main.cpp)
target_compile_features(fluid_main PRIVATE cxx_std_17)
target_link_libraries(fluid_main PRIVATE raylib)
