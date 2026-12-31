# cmake -B build -DCMAKE_BUILD_TYPE=Release -DKokkos_ROOT=/where/kokkos/is/installed && cmake --build build
cmake_minimum_required(VERSION 3.22)
project(routes CXX)
find_package(Kokkos REQUIRED)
add_executable(kokkos kokkos.cpp)
target_link_libraries(kokkos Kokkos::kokkos)
