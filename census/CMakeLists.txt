cmake_minimum_required(VERSION 3.12)
project(triad_census CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(triadcore src/graph.cpp src/triad_census.cpp src/node_profile.cpp)
target_include_directories(triadcore PUBLIC src)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(triadcore PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(triad_census src/main.cpp)
target_link_libraries(triad_census PRIVATE triadcore)

if(MSVC)
  target_compile_options(triadcore PRIVATE /W4)
else()
  target_compile_options(triadcore PRIVATE -Wall -Wextra)
endif()
