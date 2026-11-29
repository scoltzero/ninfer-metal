cmake_minimum_required(VERSION 3.27)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(_miv_root "${CMAKE_SOURCE_DIR}/miv")
set(_miv_third_party "${_miv_root}/third_party")

# Native C++ standalone OpenAI-compatible HTTP server (`ninfer-metal-serve`).
add_library(
  omlx_m5_utf8proc
  STATIC
  ${_miv_third_party}/utf8proc/utf8proc.c)
target_include_directories(
  omlx_m5_utf8proc
  SYSTEM PUBLIC
  ${_miv_third_party})

add_library(
  omlx_m5_jinja
  STATIC
  ${_miv_third_party}/llama-jinja/jinja/json.cpp
  ${_miv_third_party}/llama-jinja/jinja/lexer.cpp
  ${_miv_third_party}/llama-jinja/jinja/parser.cpp
  ${_miv_third_party}/llama-jinja/jinja/runtime.cpp
  ${_miv_third_party}/llama-jinja/jinja/string.cpp
  ${_miv_third_party}/llama-jinja/jinja/unicode.cpp
  ${_miv_third_party}/llama-jinja/jinja/value.cpp)
target_compile_features(omlx_m5_jinja PUBLIC cxx_std_20)
target_include_directories(
  omlx_m5_jinja
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(
  omlx_m5_jinja
  SYSTEM PUBLIC
  ${_miv_third_party}/llama-jinja
  PRIVATE
  ${_miv_third_party}
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_jinja
  PUBLIC
  omlx_m5_utf8proc)

# Embed the offline dashboard so copying the standalone server preserves its UI.
set(_miv_web_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/serve/web")
set(_miv_logo "${CMAKE_SOURCE_DIR}/docs/assets/logo.svg")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_miv_web_dir}/index.html" "${_miv_web_dir}/dashboard.css"
  "${_miv_web_dir}/dashboard.js" "${_miv_logo}")
file(READ "${_miv_web_dir}/index.html" MIV_WEB_HTML)
file(READ "${_miv_web_dir}/dashboard.css" MIV_WEB_CSS)
file(READ "${_miv_web_dir}/dashboard.js" MIV_WEB_JS)
file(READ "${_miv_logo}" MIV_WEB_LOGO)
configure_file("${_miv_web_dir}/assets.h.in" generated/miv_dashboard.h @ONLY)

add_library(
  omlx_m5_serve_lib
  STATIC
  src/serve/chat_template.cpp
  src/serve/config.cpp
  src/serve/engine_router.cpp
  src/serve/http_server.cpp
  src/serve/jinja.cpp
  src/serve/multi_model_host.cpp
  src/serve/output_parser.cpp
  src/serve/provider_registry.cpp
  src/serve/tokenizer.cpp
  src/serve/uds_sidecar_backend.cpp
  src/serve/unicode.cpp)
target_compile_features(omlx_m5_serve_lib PUBLIC cxx_std_20)
target_include_directories(
  omlx_m5_serve_lib
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_include_directories(
  omlx_m5_serve_lib
  SYSTEM PUBLIC
  ${_miv_third_party}
  PRIVATE
  ${_miv_third_party}/llama-jinja
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  omlx_m5_serve_lib
  PUBLIC
  NINFER_METAL_DISPLAY_VERSION="${NINFER_METAL_DISPLAY_VERSION}"
  NINFER_METAL_CODENAME="${NINFER_METAL_CODENAME}"
  NINFER_METAL_SEMVER="${NINFER_METAL_SEMVER}"
  NINFER_METAL_CORE_ABI=${NINFER_METAL_CORE_ABI}
  PRIVATE
  OMLX_M5_DEFAULT_METALLIB_DIR="${OMLX_M5_METAL_OUTPUT_DIR}")
target_compile_options(
  omlx_m5_serve_lib
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_serve_lib
  PUBLIC
  omlx_m5_core_runtime
  PRIVATE
  omlx_m5_jinja
  omlx_m5_utf8proc)

add_executable(
  ninfer-metal-serve
  apps/ninfer_metal_serve.cpp)
target_compile_definitions(
  ninfer-metal-serve
  PRIVATE
  NINFER_METAL_DISPLAY_VERSION="${NINFER_METAL_DISPLAY_VERSION}"
  NINFER_METAL_CODENAME="${NINFER_METAL_CODENAME}"
  NINFER_METAL_SEMVER="${NINFER_METAL_SEMVER}"
  NINFER_METAL_CORE_ABI=${NINFER_METAL_CORE_ABI})
target_compile_options(
  ninfer-metal-serve
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  ninfer-metal-serve
  PRIVATE
  omlx_m5_serve_lib
  omlx_m5_core_runtime)
add_dependencies(
  ninfer-metal-serve
  omlx_m5_qwen_forward_resources)

add_executable(
  omlx_m5_mock_spi_provider
  tests/mock_spi_provider.cpp)
target_compile_features(omlx_m5_mock_spi_provider PRIVATE cxx_std_20)
target_include_directories(
  omlx_m5_mock_spi_provider
  SYSTEM PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_mock_spi_provider
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)

add_executable(
  omlx_m5_serve_e2e
  tests/serve_e2e_tests.cpp)
target_include_directories(
  omlx_m5_serve_e2e
  SYSTEM PRIVATE
  ${_miv_third_party}
  ${_miv_third_party}/llama-jinja
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_serve_e2e
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_serve_e2e
  PRIVATE
  omlx_m5_serve_lib
  omlx_m5_core_runtime)
add_dependencies(
  omlx_m5_serve_e2e
  omlx_m5_mock_spi_provider)
add_test(
  NAME omlx_m5_serve_e2e
  COMMAND
    $<TARGET_FILE:omlx_m5_serve_e2e>
    "${CMAKE_SOURCE_DIR}/models"
    $<TARGET_FILE:omlx_m5_mock_spi_provider>)

add_executable(
  omlx_m5_prefill_switches_spi_tests
  ${_miv_root}/tests/prefill_switches_spi_tests.cpp)
target_include_directories(
  omlx_m5_prefill_switches_spi_tests
  SYSTEM PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_prefill_switches_spi_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_prefill_switches_spi_tests
  PRIVATE
  omlx_m5_serve_lib
  omlx_m5_core_runtime)
add_dependencies(
  omlx_m5_prefill_switches_spi_tests
  mseries_backendd)
add_test(
  NAME prefill_switches_spi_tests
  COMMAND
    $<TARGET_FILE:omlx_m5_prefill_switches_spi_tests>
    $<TARGET_FILE:mseries_backendd>)

add_executable(
  omlx_m5_prefill_matrix_bench
  ${_miv_root}/apps/prefill_matrix_bench.cpp)
target_include_directories(
  omlx_m5_prefill_matrix_bench
  PRIVATE
  ${_miv_root}/src)
target_include_directories(
  omlx_m5_prefill_matrix_bench
  SYSTEM PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_prefill_matrix_bench
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_prefill_matrix_bench
  PRIVATE
  omlx_m5_serve_lib
  omlx_m5_core_runtime)
add_dependencies(
  omlx_m5_prefill_matrix_bench
  omlx_m5_qwen_forward_resources)
