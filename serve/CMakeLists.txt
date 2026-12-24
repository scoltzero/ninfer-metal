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

set(_miv_gateway_manifest "${CMAKE_CURRENT_SOURCE_DIR}/rust/miv-gateway/Cargo.toml")
set(MIV_GATEWAY_CARGO_TARGET_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/rust/miv-gateway/target"
    CACHE PATH "Cargo target directory for miv-gateway")
set(_miv_gateway_lib "${MIV_GATEWAY_CARGO_TARGET_DIR}/release/libmiv_gateway.a")

find_program(
  CARGO_EXECUTABLE
  NAMES cargo
  HINTS "$ENV{HOME}/.cargo/bin")

if(CARGO_EXECUTABLE)
  set(_miv_cargo_extra_args "")
  if(NOT EXISTS "$ENV{HOME}/.cargo/config.toml" AND NOT EXISTS "$ENV{HOME}/.cargo/config")
    file(GLOB _miv_rsproxy_cache "$ENV{HOME}/.cargo/registry/index/rsproxy.cn-*")
    if(_miv_rsproxy_cache)
      list(APPEND _miv_cargo_extra_args
        --config "source.crates-io.replace-with=\"rsproxy-sparse\""
        --config "source.rsproxy-sparse.registry=\"sparse+https://rsproxy.cn/index/\"")
    endif()
  endif()

  file(GLOB_RECURSE _miv_gateway_rust_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/rust/miv-gateway/src/*.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/rust/miv-gateway/include/*.h"
    "${CMAKE_SOURCE_DIR}/third_party/sgl-model-gateway/model_gateway/src/*.rs"
    "${CMAKE_SOURCE_DIR}/third_party/sgl-model-gateway/crates/*.rs")

  add_custom_command(
    OUTPUT "${_miv_gateway_lib}"
    COMMAND ${CMAKE_COMMAND} -E env CARGO_HTTP_MULTIPLEXING=false
      "${CARGO_EXECUTABLE}" build --release
      --manifest-path "${_miv_gateway_manifest}"
      --target-dir "${MIV_GATEWAY_CARGO_TARGET_DIR}"
      ${_miv_cargo_extra_args}
    DEPENDS
      "${_miv_gateway_manifest}"
      "${CMAKE_CURRENT_SOURCE_DIR}/rust/miv-gateway/Cargo.lock"
      "${CMAKE_SOURCE_DIR}/third_party/sgl-model-gateway/Cargo.toml"
      ${_miv_gateway_rust_sources}
    COMMENT "Building Rust miv-gateway static library (libmiv_gateway.a)"
    VERBATIM
    USES_TERMINAL)

  add_custom_target(
    omlx_m5_miv_gateway_cargo
    DEPENDS "${_miv_gateway_lib}")
elseif(EXISTS "${_miv_gateway_lib}")
  message(STATUS "cargo not found; using prebuilt Rust miv-gateway static library: ${_miv_gateway_lib}")
  add_custom_target(omlx_m5_miv_gateway_cargo)
else()
  message(FATAL_ERROR "cargo executable not found and prebuilt ${_miv_gateway_lib} is missing")
endif()

add_library(omlx_m5_miv_gateway STATIC IMPORTED GLOBAL)
set_target_properties(
  omlx_m5_miv_gateway
  PROPERTIES
  IMPORTED_LOCATION "${_miv_gateway_lib}")
add_dependencies(omlx_m5_miv_gateway omlx_m5_miv_gateway_cargo)
target_link_libraries(
  omlx_m5_miv_gateway
  INTERFACE
  "-framework Security"
  "-framework SystemConfiguration"
  "-framework CoreFoundation"
  iconv)

add_library(
  omlx_m5_serve_lib
  STATIC
  src/serve/c_bridge.cpp
  src/serve/chat_template.cpp
  src/serve/config.cpp
  src/serve/engine_router.cpp
  src/serve/http_server.cpp
  src/serve/jinja.cpp
  src/serve/miv_control_plane.cpp
  src/serve/multi_model_host.cpp
  src/serve/prompt_prep_cache.cpp
  src/serve/provider_registry.cpp
  src/serve/request_intent.cpp
  src/serve/tokenizer.cpp
  src/serve/uds_sidecar_backend.cpp
  src/serve/unicode.cpp)
add_dependencies(omlx_m5_serve_lib omlx_m5_miv_gateway_cargo)
target_compile_features(omlx_m5_serve_lib PUBLIC cxx_std_20)
target_include_directories(
  omlx_m5_serve_lib
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}/generated
  ${CMAKE_CURRENT_SOURCE_DIR}/rust/miv-gateway/include
  ${_miv_root}/src)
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
  omlx_m5_miv_gateway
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
target_compile_definitions(
  omlx_m5_serve_e2e
  PRIVATE
  CPPHTTPLIB_TCP_NODELAY=true)
target_include_directories(
  omlx_m5_serve_e2e
  PRIVATE
  ${_miv_root}/src)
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
  omlx_m5_mock_spi_provider
  ninfer-metal-serve)
add_test(
  NAME omlx_m5_serve_e2e
  COMMAND
    $<TARGET_FILE:omlx_m5_serve_e2e>
    "${CMAKE_SOURCE_DIR}/models"
    $<TARGET_FILE:omlx_m5_mock_spi_provider>)
set_tests_properties(omlx_m5_serve_e2e PROPERTIES LABELS core)

# [MODEL:DeepSeek-V4.1-Flash] Stage 6 1214 Jinja & Serve Test Suite
add_executable(
  omlx_m5_dsv41_stage6_serve_tests
  tests/dsv41_stage6_serve_tests.cpp)
target_include_directories(
  omlx_m5_dsv41_stage6_serve_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${_miv_root}/src)
target_include_directories(
  omlx_m5_dsv41_stage6_serve_tests
  SYSTEM PRIVATE
  ${_miv_third_party}
  ${_miv_third_party}/llama-jinja
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_dsv41_stage6_serve_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_dsv41_stage6_serve_tests
  PRIVATE
  omlx_m5_serve_lib
  omlx_m5_core_runtime)
add_test(
  NAME omlx_m5_dsv41_stage6_serve
  COMMAND $<TARGET_FILE:omlx_m5_dsv41_stage6_serve_tests>)
set_tests_properties(omlx_m5_dsv41_stage6_serve PROPERTIES LABELS core)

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
set_tests_properties(prefill_switches_spi_tests PROPERTIES LABELS core)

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
