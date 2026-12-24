cmake_minimum_required(VERSION 3.27)

project(omlx_m5_backend LANGUAGES C CXX OBJCXX)

include(CTest)
option(
  OMLX_M5_BUILD_EXTENDED_TESTS
  "Build and register Layer-2 extended/historical CTest suite (default OFF; Layer-1 core gate always active)"
  OFF)
add_subdirectory(miv)
add_subdirectory(serve)

