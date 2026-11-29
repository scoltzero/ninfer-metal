cmake_minimum_required(VERSION 3.27)

project(omlx_m5_backend LANGUAGES C CXX OBJCXX)

include(CTest)
add_subdirectory(miv)
add_subdirectory(serve)

