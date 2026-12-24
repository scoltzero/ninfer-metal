cmake_minimum_required(VERSION 3.27)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(OMLX_M5_BUILD_PROBES "Build Metal capability and bandwidth probes" ON)
option(OMLX_M5_BUILD_PYTHON "Build the nanobind smoke extension" ON)
option(OMLX_M5_BUILD_NAX_METALLIB "Cross-compile pure Metal 4 / NAX kernel libraries" ON)
option(OMLX_M5_BUILD_MLX_LEGACY_SMOKE "Build legacy MLX-header smoke kernels" OFF)
option(OMLX_M5_BUILD_MLX_FIXTURES "Build Python MLX/dflash-mlx oracle fixtures and dependent tests" ON)

set(
  NINFER_METAL_DISPLAY_VERSION
  "v0.2.3"
  CACHE STRING
  "Display version string reported by mseries_backendd")
set(
  NINFER_METAL_CODENAME
  "miv"
  CACHE STRING
  "Codename reported by mseries_backendd")
set(
  NINFER_METAL_SEMVER
  "0.2.3"
  CACHE STRING
  "Semantic version reported by mseries_backendd")
set(
  NINFER_METAL_CORE_ABI
  "1"
  CACHE STRING
  "Core ABI version integer reported by mseries_backendd")

set(
  OMLX_M5_DEVELOPER_DIR
  "/Applications/Xcode.app/Contents/Developer"
  CACHE PATH
  "Xcode developer directory used for xcrun/Metal compilation")

set(_omlx_default_third_party_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(NOT EXISTS "${_omlx_default_third_party_dir}/nlohmann/json.hpp")
  if(EXISTS "${CMAKE_SOURCE_DIR}/ninfer/third_party/nlohmann/json.hpp")
    set(_omlx_default_third_party_dir "${CMAKE_SOURCE_DIR}/ninfer/third_party")
  endif()
endif()
if(NOT EXISTS "${_omlx_default_third_party_dir}/nlohmann/json.hpp")
  execute_process(
    COMMAND git -C "${CMAKE_SOURCE_DIR}" rev-parse --path-format=absolute --git-common-dir
    OUTPUT_VARIABLE _omlx_git_common_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _omlx_git_common_res)
  if(_omlx_git_common_res EQUAL 0 AND _omlx_git_common_dir)
    cmake_path(GET _omlx_git_common_dir PARENT_PATH _omlx_main_repo_dir)
    if(EXISTS "${_omlx_main_repo_dir}/ninfer/third_party/nlohmann/json.hpp")
      set(_omlx_default_third_party_dir "${_omlx_main_repo_dir}/ninfer/third_party")
    endif()
  endif()
endif()
if(NOT EXISTS "${_omlx_default_third_party_dir}/nlohmann/json.hpp")
  foreach(_candidate_inc IN ITEMS "/opt/homebrew/include" "/usr/local/include")
    if(EXISTS "${_candidate_inc}/nlohmann/json.hpp")
      set(_omlx_default_third_party_dir "${_candidate_inc}")
      break()
    endif()
  endforeach()
endif()
set(
  OMLX_M5_THIRD_PARTY_INCLUDE_DIR
  "${_omlx_default_third_party_dir}"
  CACHE PATH
  "Third-party C++ header directory providing nlohmann/json.hpp")

add_library(
  omlx_m5_core_runtime
  STATIC
  src/actkv_manager.cpp
  src/activation.cpp
  src/artifact.cpp
  src/bounded_batch.cpp
  src/capability.cpp
  src/deepseek_v41_backend.mm
  src/deepseek_v41_forward.cpp
  src/deepseek_v41_mivt.mm
  src/deepseek_engram.cpp
  src/dflash2.cpp
  src/dflash2_program.cpp
  src/dflash_forward.cpp
  src/dispatch.cpp
  src/engine.cpp
  src/execution_contract.cpp
  src/fake_backend.cpp
  src/gpu_arbiter.cpp
  src/hw_counters.mm
  src/kv_arch_adapter.cpp
  src/kv_page_pool.cpp
  src/layer_schedule.cpp
  src/lora.cpp
  src/materialization.cpp
  src/metal.mm
  src/model_config.cpp
  src/mtp_forward.cpp
  src/native_backend.cpp
  src/nvme_kv_tier.cpp
  src/position_sampling.cpp
  src/quantization.cpp
  src/qwen_forward.cpp
  src/qwen4_ple.cpp
  src/qwen_memory.cpp
  src/qwen_program.cpp
  src/qwen_vision.cpp
  src/safetensors.cpp
  src/state.cpp
  src/target_verify_gpu.cpp
  src/topology_profile.cpp
  src/uma_memory_arbiter.cpp
  src/vision_preprocess.mm)
target_include_directories(
  omlx_m5_core_runtime
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  omlx_m5_core_runtime
  PUBLIC
  NINFER_METAL_DISPLAY_VERSION="${NINFER_METAL_DISPLAY_VERSION}"
  NINFER_METAL_CODENAME="${NINFER_METAL_CODENAME}"
  NINFER_METAL_SEMVER="${NINFER_METAL_SEMVER}"
  NINFER_METAL_CORE_ABI=${NINFER_METAL_CORE_ABI})
target_compile_features(omlx_m5_core_runtime PUBLIC cxx_std_20)
target_compile_options(
  omlx_m5_core_runtime
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_compile_options(
  omlx_m5_core_runtime
  PRIVATE
  "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(
  omlx_m5_core_runtime
  PUBLIC
  "-framework Accelerate"
  "-framework CoreGraphics"
  "-framework ImageIO"
  "-framework IOSurface"
  "-framework CoreFoundation"
  "-framework Foundation"
  "-framework IOKit"
  "-framework Metal")

add_library(
  omlx_m5_probe_harnesses
  STATIC
  src/affine_lane.cpp
  src/attention.cpp
  src/gdn.cpp
  src/memory_plan.cpp
  src/mlp.cpp
  src/moe.cpp
  src/mxfp4_small_t.cpp
  src/normalization.cpp
  src/p11_tensor_view.cpp
  src/program.cpp
  src/projection.cpp
  src/qmm_broad.cpp
  src/qmm_small_t.cpp
  src/qmv.cpp
  src/reference.cpp
  src/vocab.cpp)
target_include_directories(
  omlx_m5_probe_harnesses
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_features(omlx_m5_probe_harnesses PUBLIC cxx_std_20)
target_compile_options(
  omlx_m5_probe_harnesses
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_probe_harnesses
  PUBLIC
  omlx_m5_core_runtime)

add_library(omlx_m5_runtime INTERFACE)
target_link_libraries(
  omlx_m5_runtime
  INTERFACE
  omlx_m5_core_runtime
  omlx_m5_probe_harnesses)

add_executable(
  omlx_m5_native_contract_tests
  tests/native_contract_tests.cpp)
target_link_libraries(
  omlx_m5_native_contract_tests
  PRIVATE
  omlx_m5_runtime)
add_test(
  NAME omlx_m5_native_contract
  COMMAND omlx_m5_native_contract_tests)
set_tests_properties(omlx_m5_native_contract PROPERTIES LABELS core)

add_executable(
  omlx_m5_b0_artifact_tests
  tests/b0_artifact_tests.cpp)
target_include_directories(
  omlx_m5_b0_artifact_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(
  omlx_m5_b0_artifact_tests
  PRIVATE
  omlx_m5_runtime)
add_test(
  NAME omlx_m5_b0_artifact
  COMMAND omlx_m5_b0_artifact_tests)
set_tests_properties(omlx_m5_b0_artifact PROPERTIES LABELS core)

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b1_materialization_tests
    tests/b1_materialization_tests.cpp)
  target_link_libraries(
    omlx_m5_b1_materialization_tests
    PRIVATE
    omlx_m5_runtime)
  add_test(
    NAME omlx_m5_b1_materialization
    COMMAND omlx_m5_b1_materialization_tests)
  set_tests_properties(omlx_m5_b1_materialization PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b1_activation_tests
    tests/b1_activation_tests.cpp)
  target_link_libraries(
    omlx_m5_b1_activation_tests
    PRIVATE
    omlx_m5_runtime)
  add_test(
    NAME omlx_m5_b1_activation
    COMMAND omlx_m5_b1_activation_tests)
  set_tests_properties(omlx_m5_b1_activation PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b2_dispatch_tests
    tests/b2_dispatch_tests.cpp)
  target_link_libraries(
    omlx_m5_b2_dispatch_tests
    PRIVATE
    omlx_m5_runtime)
  add_test(
    NAME omlx_m5_b2_dispatch
    COMMAND omlx_m5_b2_dispatch_tests)
  set_tests_properties(omlx_m5_b2_dispatch PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_artifact
  apps/inspect_artifact.cpp)
target_include_directories(
  omlx_m5_inspect_artifact
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_artifact
  PRIVATE
  omlx_m5_runtime)

add_executable(
  omlx_m5_inspect_materialization
  apps/inspect_materialization.cpp)
target_include_directories(
  omlx_m5_inspect_materialization
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_materialization
  PRIVATE
  omlx_m5_runtime)

add_executable(
  omlx_m5_inspect_activation
  apps/inspect_activation.cpp)
target_include_directories(
  omlx_m5_inspect_activation
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_activation
  PRIVATE
  omlx_m5_runtime)

add_executable(
  omlx_m5_inspect_dispatch
  apps/inspect_dispatch.cpp)
target_include_directories(
  omlx_m5_inspect_dispatch
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_dispatch
  PRIVATE
  omlx_m5_runtime)

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_d3_state_spec_tests
    tests/d3_state_spec_tests.cpp)
  target_link_libraries(
    omlx_m5_d3_state_spec_tests
    PRIVATE
    omlx_m5_runtime)
  add_test(
    NAME omlx_m5_d3_state_spec
    COMMAND omlx_m5_d3_state_spec_tests)
  set_tests_properties(omlx_m5_d3_state_spec PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_reference_projection
  apps/reference_projection.cpp)
target_include_directories(
  omlx_m5_reference_projection
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_reference_projection
  PRIVATE
  omlx_m5_runtime)

add_executable(
  omlx_m5_reference_layer
  apps/reference_layer.cpp)
target_include_directories(
  omlx_m5_reference_layer
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_reference_layer
  PRIVATE
  omlx_m5_runtime)

add_executable(
  omlx_m5_inspect_model
  apps/inspect_model.cpp)
target_include_directories(
  omlx_m5_inspect_model
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_model
  PRIVATE
  omlx_m5_runtime)

find_program(
  OMLX_M5_XCRUN
  xcrun
  HINTS "${OMLX_M5_DEVELOPER_DIR}/usr/bin"
  REQUIRED)

set(OMLX_M5_METAL_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/metallib"
    CACHE INTERNAL "Compiled Metal 4 metallib output directory")
file(MAKE_DIRECTORY "${OMLX_M5_METAL_OUTPUT_DIR}")

function(omlx_m5_compile_metallib target source output_name deployment_target)
  set(options FAST_MATH)
  set(one_value_args)
  set(multi_value_args INCLUDE_DIRS EXTRA_FLAGS EXTRA_DEPENDS)
  cmake_parse_arguments(
    ARG
    "${options}"
    "${one_value_args}"
    "${multi_value_args}"
    ${ARGN})

  get_filename_component(source_name "${source}" NAME_WE)
  set(air_file "${OMLX_M5_METAL_OUTPUT_DIR}/${source_name}.air")
  set(metallib_file "${OMLX_M5_METAL_OUTPUT_DIR}/${output_name}")
  set(include_args)
  foreach(include_dir IN LISTS ARG_INCLUDE_DIRS)
    list(APPEND include_args "-I${include_dir}")
  endforeach()
  if(ARG_FAST_MATH)
    set(_omlx_m5_math_flag "-ffast-math")
  else()
    set(_omlx_m5_math_flag "-fno-fast-math")
  endif()

  add_custom_command(
    OUTPUT "${air_file}"
    COMMAND
      "${CMAKE_COMMAND}" -E env
      "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
      "${OMLX_M5_XCRUN}" -sdk macosx metal
      -x metal
      -O3
      -Wall
      -Wextra
      "${_omlx_m5_math_flag}"
      "-mmacosx-version-min=${deployment_target}"
      ${ARG_EXTRA_FLAGS}
      ${include_args}
      -c "${source}"
      -o "${air_file}"
    DEPENDS "${source}"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fp4_codec.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_candidate_io.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/position_sampling_shared.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h"
            ${ARG_EXTRA_DEPENDS}
    COMMENT "Compiling ${source_name}.metal"
    VERBATIM)

  add_custom_command(
    OUTPUT "${metallib_file}"
    COMMAND
      "${CMAKE_COMMAND}" -E env
      "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
      "${OMLX_M5_XCRUN}" -sdk macosx metal
      "-mmacosx-version-min=${deployment_target}"
      "${air_file}"
      -o "${metallib_file}"
    DEPENDS "${air_file}"
    COMMENT "Linking ${output_name}"
    VERBATIM)

  add_custom_target("${target}" ALL DEPENDS "${metallib_file}")
  set("${target}_PATH" "${metallib_file}" PARENT_SCOPE)
endfunction()

set(OMLX_M5_ENCODER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/encoder"
    CACHE INTERNAL "Compiled Metal MIVFP4 encoder output directory")
file(MAKE_DIRECTORY "${OMLX_M5_ENCODER_OUTPUT_DIR}")
set(_mivfp4_encoder_air "${OMLX_M5_ENCODER_OUTPUT_DIR}/gauss.air")
set(_mivfp4_encoder_metallib "${OMLX_M5_ENCODER_OUTPUT_DIR}/mivfp4_encoder.metallib")
add_custom_command(
  OUTPUT "${_mivfp4_encoder_air}"
  COMMAND
    "${CMAKE_COMMAND}" -E env
    "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
    "${OMLX_M5_XCRUN}" -sdk macosx metal
    -O3
    -fno-fast-math
    -mmacosx-version-min=15.0
    -c "${CMAKE_SOURCE_DIR}/encoder/metal/gauss.metal"
    -o "${_mivfp4_encoder_air}"
  DEPENDS "${CMAKE_SOURCE_DIR}/encoder/metal/gauss.metal"
  COMMENT "Compiling encoder/metal/gauss.metal"
  VERBATIM)
add_custom_command(
  OUTPUT "${_mivfp4_encoder_metallib}"
  COMMAND
    "${CMAKE_COMMAND}" -E env
    "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
    "${OMLX_M5_XCRUN}" -sdk macosx metallib
    "${_mivfp4_encoder_air}"
    -o "${_mivfp4_encoder_metallib}"
  DEPENDS "${_mivfp4_encoder_air}"
  COMMENT "Linking mivfp4_encoder.metallib"
  VERBATIM)
add_library(
  mivfp4_encoder
  SHARED
  "${CMAKE_SOURCE_DIR}/encoder/metal/bridge.mm")
set_target_properties(
  mivfp4_encoder
  PROPERTIES
    OUTPUT_NAME "mivfp4_encoder"
    LIBRARY_OUTPUT_DIRECTORY "${OMLX_M5_ENCODER_OUTPUT_DIR}")
target_compile_features(mivfp4_encoder PRIVATE cxx_std_20)
target_compile_options(
  mivfp4_encoder
  PRIVATE
  -O3
  -ffp-contract=off
  -fobjc-arc
  -Wall
  -Wextra
  -Werror)
target_link_libraries(
  mivfp4_encoder
  PRIVATE
  "-framework Foundation"
  "-framework Metal")
add_custom_target(
  omlx_m5_mivfp4_encoder
  ALL
  DEPENDS mivfp4_encoder "${_mivfp4_encoder_metallib}")

# [MODEL:DeepSeek-V4.1-Flash] Metal MIVT SyAv tail-biting cyclic Viterbi encoder
set(_mivt_trellis_encoder_air "${OMLX_M5_ENCODER_OUTPUT_DIR}/trellis_search.air")
set(_mivt_trellis_encoder_metallib "${OMLX_M5_ENCODER_OUTPUT_DIR}/mivt_trellis_encoder.metallib")
add_custom_command(
  OUTPUT "${_mivt_trellis_encoder_air}"
  COMMAND
    "${CMAKE_COMMAND}" -E env
    "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
    "${OMLX_M5_XCRUN}" -sdk macosx metal
    -O3
    -fno-fast-math
    -mmacosx-version-min=15.0
    -c "${CMAKE_SOURCE_DIR}/encoder/metal/trellis_search.metal"
    -o "${_mivt_trellis_encoder_air}"
  DEPENDS "${CMAKE_SOURCE_DIR}/encoder/metal/trellis_search.metal"
  COMMENT "Compiling encoder/metal/trellis_search.metal"
  VERBATIM)
add_custom_command(
  OUTPUT "${_mivt_trellis_encoder_metallib}"
  COMMAND
    "${CMAKE_COMMAND}" -E env
    "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
    "${OMLX_M5_XCRUN}" -sdk macosx metallib
    "${_mivt_trellis_encoder_air}"
    -o "${_mivt_trellis_encoder_metallib}"
  DEPENDS "${_mivt_trellis_encoder_air}"
  COMMENT "Linking mivt_trellis_encoder.metallib"
  VERBATIM)
add_library(
  mivt_trellis_encoder
  SHARED
  "${CMAKE_SOURCE_DIR}/encoder/metal/trellis_bridge.mm")
set_target_properties(
  mivt_trellis_encoder
  PROPERTIES
    OUTPUT_NAME "mivt_trellis_encoder"
    LIBRARY_OUTPUT_DIRECTORY "${OMLX_M5_ENCODER_OUTPUT_DIR}")
target_compile_features(mivt_trellis_encoder PRIVATE cxx_std_20)
target_compile_options(
  mivt_trellis_encoder
  PRIVATE
  -O3
  -ffp-contract=off
  -fobjc-arc
  -Wall
  -Wextra
  -Werror)
target_link_libraries(
  mivt_trellis_encoder
  PRIVATE
  "-framework Foundation"
  "-framework Metal")
add_custom_target(
  omlx_m5_mivt_trellis_encoder
  ALL
  DEPENDS mivt_trellis_encoder "${_mivt_trellis_encoder_metallib}")

omlx_m5_compile_metallib(
  omlx_m5_dflash_forward_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dflash_forward.metal"
  "omlx_m5_dflash_forward.metallib"
  "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/position_sampling_shared.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_target_verify_gpu_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/target_verify_gpu.metal"
  "omlx_m5_target_verify_gpu.metallib"
  "15.0")

omlx_m5_compile_metallib(
  omlx_m5_attention_contiguous_control_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_contiguous_control.metal"
  "omlx_m5_attention_contiguous_control.metallib"
  "15.0")

omlx_m5_compile_metallib(
  omlx_m5_attention_exact_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_exact.metal"
  "omlx_m5_attention_exact.metallib"
  "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_postprocess.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_split_kv.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h")

omlx_m5_compile_metallib(
  omlx_m5_qwen_forward_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen_forward.metal"
  "omlx_m5_qwen_forward.metallib"
  "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_hc_ple.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_hc_projection.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_hc_projection_h2048.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_qsa.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_moe11.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_classic_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/smoke.metal"
  "omlx_m5_smoke.metallib"
  "15.0")

omlx_m5_compile_metallib(
  omlx_m5_icb_canary_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/icb_canary.metal"
  "omlx_m5_icb_canary.metallib"
  "15.0")

omlx_m5_compile_metallib(
  omlx_m5_qwen_ar_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen_ar.metal"
  "omlx_m5_qwen_ar.metallib"
  "15.0")

omlx_m5_compile_metallib(
  omlx_m5_dflash2_program_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/dflash2_program.metal"
  "omlx_m5_dflash2_program.metallib"
  "15.0")

omlx_m5_compile_metallib(
  omlx_m5_qmv_t1_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qmv_t1.metal"
  "omlx_m5_qmv_t1.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_qmm_small_t_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qmm_small_t.metal"
  "omlx_m5_qmm_small_t.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_position_sampling_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/position_sampling.metal"
  "omlx_m5_position_sampling.metallib"
  "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/position_sampling_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_mxfp4_small_t_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mxfp4_small_t.metal"
  "omlx_m5_mxfp4_small_t.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_qmm_broad_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qmm_broad.metal"
  "omlx_m5_qmm_broad.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_quantized_matrix_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quantized_matrix.metal"
  "omlx_m5_quantized_matrix.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_moe_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe.metal"
  "omlx_m5_moe.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_rmsnorm_projection_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rmsnorm_projection.metal"
  "omlx_m5_rmsnorm_projection.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_attention_postprocess_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_postprocess.metal"
  "omlx_m5_attention_postprocess.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h")

omlx_m5_compile_metallib(
  omlx_m5_qwen_vision_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen_vision.metal"
  "omlx_m5_qwen_vision.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_attention_split_kv_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_split_kv.metal"
  "omlx_m5_attention_split_kv.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_mlp_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mlp.metal"
  "omlx_m5_mlp.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_gdn_candidate_io_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_candidate_io.metal"
  "omlx_m5_gdn_candidate_io.metallib"
  "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_candidate_io.h")

omlx_m5_compile_metallib(
  omlx_m5_gdn_prefill_candidates_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_prefill_candidates.metal"
  "omlx_m5_gdn_prefill_candidates.metallib"
  "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_candidate_io.h")

omlx_m5_compile_metallib(
  omlx_m5_gdn_layer_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_layer.metal"
  "omlx_m5_gdn_layer.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

omlx_m5_compile_metallib(
  omlx_m5_vocab_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/vocab.metal"
  "omlx_m5_vocab.metallib"
  "15.0"
  EXTRA_FLAGS
    -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b2_qmv_t1_tests
    tests/b2_qmv_t1_tests.cpp)
  target_compile_definitions(
    omlx_m5_b2_qmv_t1_tests
    PRIVATE
    OMLX_M5_QMV_T1_METALLIB_PATH="${omlx_m5_qmv_t1_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b2_qmv_t1_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b2_qmv_t1_tests
    omlx_m5_qmv_t1_metallib)
  add_test(
    NAME omlx_m5_b2_qmv_t1
    COMMAND omlx_m5_b2_qmv_t1_tests)
  set_tests_properties(omlx_m5_b2_qmv_t1 PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b2_qmm_small_t_tests
    tests/b2_qmm_small_t_tests.cpp)
  target_compile_definitions(
    omlx_m5_b2_qmm_small_t_tests
    PRIVATE
    OMLX_M5_QMM_SMALL_T_METALLIB_PATH="${omlx_m5_qmm_small_t_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b2_qmm_small_t_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b2_qmm_small_t_tests
    omlx_m5_qmm_small_t_metallib)
  add_test(
    NAME omlx_m5_b2_qmm_small_t
    COMMAND omlx_m5_b2_qmm_small_t_tests)
  set_tests_properties(omlx_m5_b2_qmm_small_t PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_qmv_t1
  apps/inspect_qmv_t1.cpp)
target_include_directories(
  omlx_m5_inspect_qmv_t1
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_qmv_t1
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_qmv_t1
  omlx_m5_qmv_t1_metallib)

add_executable(
  omlx_m5_inspect_qmm_small_t
  apps/inspect_qmm_small_t.cpp)
target_include_directories(
  omlx_m5_inspect_qmm_small_t
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_qmm_small_t
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_qmm_small_t
  omlx_m5_qmm_small_t_metallib)

set(omlx_m5_nax_metallib_PATH "")
if(OMLX_M5_BUILD_NAX_METALLIB)
  execute_process(
    COMMAND
      "${CMAKE_COMMAND}" -E env
      "DEVELOPER_DIR=${OMLX_M5_DEVELOPER_DIR}"
      "${OMLX_M5_XCRUN}" -sdk macosx --show-sdk-version
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE OMLX_M5_MACOS_SDK_VERSION
    RESULT_VARIABLE OMLX_M5_SDK_QUERY_RESULT)
  if(NOT OMLX_M5_SDK_QUERY_RESULT EQUAL 0)
    message(FATAL_ERROR "Unable to query the macOS SDK version")
  endif()
  if(OMLX_M5_MACOS_SDK_VERSION VERSION_LESS 26.2)
    message(
      FATAL_ERROR
      "Metal 4/NAX compilation requires macOS SDK 26.2 or newer; found ${OMLX_M5_MACOS_SDK_VERSION}")
  endif()

  omlx_m5_compile_metallib(
    omlx_m5_affine_lane_metallib
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/affine_lane.metal"
    "omlx_m5_affine_lane.metallib"
    "26.0"
    EXTRA_FLAGS -std=metal4.0)

  if(OMLX_M5_MACOS_SDK_VERSION VERSION_GREATER_EQUAL 27.0)
    omlx_m5_compile_metallib(
      omlx_m5_p11_fp4_native_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/p11_fp4_native.metal"
      "omlx_m5_p11_fp4_native.metallib"
      "27.0")
    omlx_m5_compile_metallib(
      omlx_m5_mxfp4_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mxfp4_nax.metal"
      "omlx_m5_mxfp4_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    omlx_m5_compile_metallib(
      omlx_m5_affine_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/affine_nax.metal"
      "omlx_m5_affine_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    omlx_m5_compile_metallib(
      omlx_m5_bf16_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/bf16_nax.metal"
      "omlx_m5_bf16_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h")
    omlx_m5_compile_metallib(
      omlx_m5_moe_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe_nax.metal"
      "omlx_m5_moe_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_nax_prefill.metal")
      omlx_m5_compile_metallib(
        omlx_m5_attention_nax_prefill_metallib
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_nax_prefill.metal"
        "omlx_m5_attention_nax_prefill.metallib"
        "27.0"
        FAST_MATH
        EXTRA_FLAGS -std=metal4.0
        EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_affine4.metal")
      omlx_m5_compile_metallib(
        omlx_m5_attention_affine4_metallib
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_affine4.metal"
        "omlx_m5_attention_affine4.metallib"
        "27.0"
        FAST_MATH
        EXTRA_FLAGS -std=metal4.0
        EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h"
                      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_sage2.metal")
      omlx_m5_compile_metallib(
        omlx_m5_attention_sage2_metallib
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_sage2.metal"
        "omlx_m5_attention_sage2.metallib"
        "27.0"
        FAST_MATH
        EXTRA_FLAGS -std=metal4.1)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_minference.metal")
      omlx_m5_compile_metallib(
        omlx_m5_attention_minference_metallib
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_minference.metal"
        "omlx_m5_attention_minference.metallib"
        "27.0"
        FAST_MATH
        EXTRA_FLAGS -std=metal4.1)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_chunk_nax.metal")
      omlx_m5_compile_metallib(
        omlx_m5_gdn_chunk_nax_metallib
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_chunk_nax.metal"
        "omlx_m5_gdn_chunk_nax.metallib"
        "27.0"
        EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h")
    endif()
  endif()

  if(OMLX_M5_BUILD_MLX_LEGACY_SMOKE)
    if(NOT Python_EXECUTABLE)
      find_package(Python 3.11 COMPONENTS Interpreter REQUIRED)
    endif()
    execute_process(
      COMMAND
        "${Python_EXECUTABLE}" -c
        "import mlx; print(next(iter(mlx.__path__)))"
      OUTPUT_STRIP_TRAILING_WHITESPACE
      OUTPUT_VARIABLE OMLX_M5_MLX_PACKAGE_DIR
      RESULT_VARIABLE OMLX_M5_MLX_QUERY_RESULT)
    if(NOT OMLX_M5_MLX_QUERY_RESULT EQUAL 0)
      message(FATAL_ERROR "Unable to locate the MLX package include directory")
    endif()
    set(OMLX_M5_MLX_INCLUDE_DIR "${OMLX_M5_MLX_PACKAGE_DIR}/include")

    omlx_m5_compile_metallib(
      omlx_m5_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/nax_qmm_smoke.metal"
      "omlx_m5_nax_smoke.metallib"
      "26.2"
      INCLUDE_DIRS "${OMLX_M5_MLX_INCLUDE_DIR}"
      EXTRA_FLAGS
        -Wno-c++17-extensions
        -Wno-c++20-extensions)

    omlx_m5_compile_metallib(
      omlx_m5_mxfp4_tensorops_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mxfp4_tensorops.metal"
      "omlx_m5_mxfp4_tensorops.metallib"
      "26.2"
      INCLUDE_DIRS "${OMLX_M5_MLX_INCLUDE_DIR}"
      EXTRA_FLAGS
        -Wno-c++17-extensions
        -Wno-c++20-extensions)
  endif()
endif()

set(_omlx_m5_row_exact_deployment_target "15.0")
if(OMLX_M5_BUILD_NAX_METALLIB AND
   OMLX_M5_MACOS_SDK_VERSION VERSION_GREATER_EQUAL 27.0)
  set(_omlx_m5_row_exact_deployment_target "27.0")
endif()
omlx_m5_compile_metallib(
  omlx_m5_row_exact_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/row_exact.metal"
  "omlx_m5_row_exact.metallib"
  "${_omlx_m5_row_exact_deployment_target}"
  EXTRA_FLAGS -Wno-c++17-extensions
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qmv_t1.metal"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")

set(OMLX_M5_MXFP4_TENSOROPS_METALLIB_TEST_PATH "")
if(TARGET omlx_m5_mxfp4_tensorops_metallib)
  set(
    OMLX_M5_MXFP4_TENSOROPS_METALLIB_TEST_PATH
    "${omlx_m5_mxfp4_tensorops_metallib_PATH}")
endif()

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b2_mxfp4_small_t_tests
    tests/b2_mxfp4_small_t_tests.cpp)
  target_compile_definitions(
    omlx_m5_b2_mxfp4_small_t_tests
    PRIVATE
    OMLX_M5_MXFP4_SMALL_T_METALLIB_PATH="${omlx_m5_mxfp4_small_t_metallib_PATH}"
    OMLX_M5_MXFP4_TENSOROPS_METALLIB_PATH="${OMLX_M5_MXFP4_TENSOROPS_METALLIB_TEST_PATH}")
  target_link_libraries(
    omlx_m5_b2_mxfp4_small_t_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b2_mxfp4_small_t_tests
    omlx_m5_mxfp4_small_t_metallib)
  if(TARGET omlx_m5_mxfp4_tensorops_metallib)
    add_dependencies(
      omlx_m5_b2_mxfp4_small_t_tests
      omlx_m5_mxfp4_tensorops_metallib)
  endif()
  add_test(
    NAME omlx_m5_b2_mxfp4_small_t
    COMMAND omlx_m5_b2_mxfp4_small_t_tests)
  set_tests_properties(omlx_m5_b2_mxfp4_small_t PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b2_qmm_broad_tests
    tests/b2_qmm_broad_tests.cpp)
  target_compile_definitions(
    omlx_m5_b2_qmm_broad_tests
    PRIVATE
    OMLX_M5_QMM_BROAD_METALLIB_PATH="${omlx_m5_qmm_broad_metallib_PATH}"
    OMLX_M5_MXFP4_SMALL_T_METALLIB_PATH="${omlx_m5_mxfp4_small_t_metallib_PATH}"
    OMLX_M5_MXFP4_TENSOROPS_METALLIB_PATH="${OMLX_M5_MXFP4_TENSOROPS_METALLIB_TEST_PATH}")
  target_link_libraries(
    omlx_m5_b2_qmm_broad_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b2_qmm_broad_tests
    omlx_m5_qmm_broad_metallib
    omlx_m5_mxfp4_small_t_metallib)
  if(TARGET omlx_m5_mxfp4_tensorops_metallib)
    add_dependencies(
      omlx_m5_b2_qmm_broad_tests
      omlx_m5_mxfp4_tensorops_metallib)
  endif()
  add_test(
    NAME omlx_m5_b2_qmm_broad
    COMMAND omlx_m5_b2_qmm_broad_tests)
  set_tests_properties(omlx_m5_b2_qmm_broad PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b2_moe_tests
    tests/b2_moe_tests.cpp)
  target_compile_definitions(
    omlx_m5_b2_moe_tests
    PRIVATE
    OMLX_M5_MOE_METALLIB_PATH="${omlx_m5_moe_metallib_PATH}"
    OMLX_M5_MXFP4_SMALL_T_METALLIB_PATH="${omlx_m5_mxfp4_small_t_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b2_moe_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b2_moe_tests
    omlx_m5_moe_metallib
    omlx_m5_mxfp4_small_t_metallib)
  add_test(
    NAME omlx_m5_b2_moe
    COMMAND omlx_m5_b2_moe_tests)
  set_tests_properties(omlx_m5_b2_moe PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b3_projection_tests
    tests/b3_projection_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_projection_tests
    PRIVATE
    OMLX_M5_QMV_T1_METALLIB_PATH="${omlx_m5_qmv_t1_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_projection_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_projection_tests
    omlx_m5_qmv_t1_metallib)
  add_test(
    NAME omlx_m5_b3_projection
    COMMAND omlx_m5_b3_projection_tests)
  set_tests_properties(omlx_m5_b3_projection PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b3_normalization_tests
    tests/b3_normalization_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_normalization_tests
    PRIVATE
    OMLX_M5_RMSNORM_PROJECTION_METALLIB_PATH="${omlx_m5_rmsnorm_projection_metallib_PATH}"
    OMLX_M5_MXFP4_SMALL_T_METALLIB_PATH="${omlx_m5_mxfp4_small_t_metallib_PATH}"
    OMLX_M5_QMV_T1_METALLIB_PATH="${omlx_m5_qmv_t1_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_normalization_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_normalization_tests
    omlx_m5_rmsnorm_projection_metallib
    omlx_m5_mxfp4_small_t_metallib
    omlx_m5_qmv_t1_metallib)
  add_test(
    NAME omlx_m5_b3_normalization
    COMMAND omlx_m5_b3_normalization_tests)
  set_tests_properties(omlx_m5_b3_normalization PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b3_attention_tests
    tests/b3_attention_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_attention_tests
    PRIVATE
    OMLX_M5_ATTENTION_POSTPROCESS_METALLIB_PATH="${omlx_m5_attention_postprocess_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_attention_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_attention_tests
    omlx_m5_attention_postprocess_metallib)
  add_test(
    NAME omlx_m5_b3_attention
    COMMAND omlx_m5_b3_attention_tests)
  set_tests_properties(omlx_m5_b3_attention PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_attention
  apps/inspect_attention.cpp)
target_include_directories(
  omlx_m5_inspect_attention
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_attention
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_attention
  omlx_m5_attention_postprocess_metallib
  omlx_m5_qmv_t1_metallib)

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b3_mlp_tests
    tests/b3_mlp_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_mlp_tests
    PRIVATE
    OMLX_M5_MLP_METALLIB_PATH="${omlx_m5_mlp_metallib_PATH}"
    OMLX_M5_MXFP4_SMALL_T_METALLIB_PATH="${omlx_m5_mxfp4_small_t_metallib_PATH}"
    OMLX_M5_QMV_T1_METALLIB_PATH="${omlx_m5_qmv_t1_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_mlp_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_mlp_tests
    omlx_m5_mlp_metallib
    omlx_m5_mxfp4_small_t_metallib
    omlx_m5_qmv_t1_metallib)
  add_test(
    NAME omlx_m5_b3_mlp
    COMMAND omlx_m5_b3_mlp_tests)
  set_tests_properties(omlx_m5_b3_mlp PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b3_gdn_tests
    tests/b3_gdn_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_gdn_tests
    PRIVATE
    OMLX_M5_GDN_LAYER_METALLIB_PATH="${omlx_m5_gdn_layer_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_gdn_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_gdn_tests
    omlx_m5_gdn_layer_metallib)
  add_test(
    NAME omlx_m5_b3_gdn
    COMMAND omlx_m5_b3_gdn_tests)
  set_tests_properties(omlx_m5_b3_gdn PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b3_vocab_tests
    tests/b3_vocab_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_vocab_tests
    PRIVATE
    OMLX_M5_VOCAB_METALLIB_PATH="${omlx_m5_vocab_metallib_PATH}"
    OMLX_M5_QMV_T1_METALLIB_PATH="${omlx_m5_qmv_t1_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_vocab_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_vocab_tests
    omlx_m5_vocab_metallib
    omlx_m5_qmv_t1_metallib)
  add_test(
    NAME omlx_m5_b3_vocab
    COMMAND omlx_m5_b3_vocab_tests)
  set_tests_properties(omlx_m5_b3_vocab PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b3_schedule_tests
    tests/b3_schedule_tests.cpp)
  target_compile_definitions(
    omlx_m5_b3_schedule_tests
    PRIVATE
    OMLX_M5_CLASSIC_METALLIB_PATH="${omlx_m5_classic_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b3_schedule_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b3_schedule_tests
    omlx_m5_classic_metallib)
  add_test(
    NAME omlx_m5_b3_schedule
    COMMAND omlx_m5_b3_schedule_tests)
  set_tests_properties(omlx_m5_b3_schedule PROPERTIES LABELS extended)

  add_executable(
    omlx_m5_b4_icb_canary_tests
    tests/b4_icb_canary_tests.cpp)
  target_compile_definitions(
    omlx_m5_b4_icb_canary_tests
    PRIVATE
    OMLX_M5_ICB_CANARY_METALLIB_PATH="${omlx_m5_icb_canary_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b4_icb_canary_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b4_icb_canary_tests
    omlx_m5_icb_canary_metallib)
  add_test(
    NAME omlx_m5_b4_icb_canary
    COMMAND omlx_m5_b4_icb_canary_tests)
  set_tests_properties(omlx_m5_b4_icb_canary PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_icb_canary
  apps/inspect_icb_canary.cpp)
target_include_directories(
  omlx_m5_inspect_icb_canary
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  omlx_m5_inspect_icb_canary
  PRIVATE
  OMLX_M5_ICB_CANARY_METALLIB_PATH="${omlx_m5_icb_canary_metallib_PATH}")
target_link_libraries(
  omlx_m5_inspect_icb_canary
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_icb_canary
  omlx_m5_icb_canary_metallib)

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b4_parameter_abi_tests
    tests/b4_parameter_abi_tests.cpp)
  target_compile_definitions(
    omlx_m5_b4_parameter_abi_tests
    PRIVATE
    OMLX_M5_ICB_CANARY_METALLIB_PATH="${omlx_m5_icb_canary_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b4_parameter_abi_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b4_parameter_abi_tests
    omlx_m5_icb_canary_metallib)
  add_test(
    NAME omlx_m5_b4_parameter_abi
    COMMAND omlx_m5_b4_parameter_abi_tests)
  set_tests_properties(omlx_m5_b4_parameter_abi PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_parameter_abi
  apps/inspect_parameter_abi.cpp)
target_include_directories(
  omlx_m5_inspect_parameter_abi
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  omlx_m5_inspect_parameter_abi
  PRIVATE
  OMLX_M5_ICB_CANARY_METALLIB_PATH="${omlx_m5_icb_canary_metallib_PATH}")
target_link_libraries(
  omlx_m5_inspect_parameter_abi
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_parameter_abi
  omlx_m5_icb_canary_metallib)

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b4_topology_profile_tests
    tests/b4_topology_profile_tests.cpp)
  target_link_libraries(
    omlx_m5_b4_topology_profile_tests
    PRIVATE
    omlx_m5_runtime)
  add_test(
    NAME omlx_m5_b4_topology_profile
    COMMAND omlx_m5_b4_topology_profile_tests)
  set_tests_properties(omlx_m5_b4_topology_profile PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_topology_profiles
  apps/inspect_topology_profiles.cpp)
target_include_directories(
  omlx_m5_inspect_topology_profiles
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_topology_profiles
  PRIVATE
  omlx_m5_runtime)

if(NOT Python_EXECUTABLE)
  find_package(Python 3.11 COMPONENTS Interpreter REQUIRED)
endif()
set(OMLX_M5_HAS_NUMPY OFF)
if(OMLX_M5_BUILD_MLX_FIXTURES)
  set(OMLX_M5_HAS_NUMPY ON)
else()
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import numpy"
    RESULT_VARIABLE _omlx_m5_numpy_result
    OUTPUT_QUIET
    ERROR_QUIET)
  if(_omlx_m5_numpy_result EQUAL 0)
    set(OMLX_M5_HAS_NUMPY ON)
  else()
    message(
      STATUS
      "numpy not found in ${Python_EXECUTABLE}; skipping B4 Python fixture tests")
  endif()
endif()
set(OMLX_M5_B4_PROGRAM_FIXTURE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/b4-program")
set(OMLX_M5_B4_PROGRAM_FIXTURE
    "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}/fixture.omlxm5")
set(OMLX_M5_B4_PROGRAM_FIXTURE_CONFIG
    "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}/source/config.json")
set(OMLX_M5_B4_PROGRAM_FIXTURE_STAMP
    "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}/fixture.stamp")
if(OMLX_M5_HAS_NUMPY)
  add_custom_command(
    OUTPUT
    "${OMLX_M5_B4_PROGRAM_FIXTURE_STAMP}"
    BYPRODUCTS
    "${OMLX_M5_B4_PROGRAM_FIXTURE}"
    "${OMLX_M5_B4_PROGRAM_FIXTURE_CONFIG}"
    COMMAND
    "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_b4_program_fixture.py"
    --output-dir
    "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}"
    DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_b4_program_fixture.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/m5_artifact.py"
    COMMENT "Generating the B4 Qwen Program fixture"
    VERBATIM)
  add_custom_target(
    omlx_m5_b4_program_fixture
    DEPENDS "${OMLX_M5_B4_PROGRAM_FIXTURE_STAMP}")

  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_executable(
      omlx_m5_b4_qwen_program_tests
      tests/b4_qwen_program_tests.cpp)
    target_link_libraries(
      omlx_m5_b4_qwen_program_tests
      PRIVATE
      omlx_m5_runtime)
    target_compile_definitions(
      omlx_m5_b4_qwen_program_tests
      PRIVATE
      OMLX_M5_QWEN_AR_METALLIB_PATH="${omlx_m5_qwen_ar_metallib_PATH}")
    add_dependencies(
      omlx_m5_b4_qwen_program_tests
      omlx_m5_b4_program_fixture
      omlx_m5_qwen_ar_metallib)
    add_test(
      NAME omlx_m5_b4_qwen_program
      COMMAND
      omlx_m5_b4_qwen_program_tests
      "${OMLX_M5_B4_PROGRAM_FIXTURE}"
      "${OMLX_M5_B4_PROGRAM_FIXTURE_CONFIG}")
    set_tests_properties(omlx_m5_b4_qwen_program PROPERTIES LABELS extended)

    add_executable(
      omlx_m5_b4_ar_tests
      tests/b4_ar_tests.cpp)
    target_compile_definitions(
      omlx_m5_b4_ar_tests
      PRIVATE
      OMLX_M5_QWEN_AR_METALLIB_PATH="${omlx_m5_qwen_ar_metallib_PATH}")
    target_link_libraries(
      omlx_m5_b4_ar_tests
      PRIVATE
      omlx_m5_runtime)
    add_dependencies(
      omlx_m5_b4_ar_tests
      omlx_m5_b4_program_fixture
      omlx_m5_qwen_ar_metallib)
    add_test(
      NAME omlx_m5_b4_ar
      COMMAND
      omlx_m5_b4_ar_tests
      "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}")
    set_tests_properties(omlx_m5_b4_ar PROPERTIES LABELS extended)
  endif()
endif()

set(OMLX_M5_B5_DFLASH2_FIXTURE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/b5-dflash2")
set(OMLX_M5_B5_DFLASH2_FIXTURE
    "${OMLX_M5_B5_DFLASH2_FIXTURE_DIR}/dflash2-fixture.omlxm5")
set(OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG
    "${OMLX_M5_B5_DFLASH2_FIXTURE_DIR}/source/config.json")
set(OMLX_M5_B5_DFLASH2_ORACLE
    "${OMLX_M5_B5_DFLASH2_FIXTURE_DIR}/oracle.json")
set(OMLX_M5_B5_DFLASH2_STAMP_PATH
    "${OMLX_M5_B5_DFLASH2_FIXTURE_DIR}/fixture.stamp")
set(OMLX_M5_B5_DFLASH2_FIXTURE_STAMP "${OMLX_M5_B5_DFLASH2_STAMP_PATH}")

set(OMLX_M5_B5_REAL_DFLASH2_DIR
    "${CMAKE_SOURCE_DIR}/models/z-lab/Qwen3.8-27B-DFlash2"
    CACHE PATH
    "Real Qwen3.8-27B DFlash2 companion checkpoint used by B5 integration tests")
set(OMLX_M5_B5_REAL_DFLASH2_ARTIFACT_DIR
    "${CMAKE_SOURCE_DIR}/.cache/b5/real")
set(OMLX_M5_B5_REAL_DFLASH2_ARTIFACT
    "${OMLX_M5_B5_REAL_DFLASH2_ARTIFACT_DIR}/qwen38-27b-dflash2.omlxm5")

if(OMLX_M5_BUILD_MLX_FIXTURES)
  add_custom_command(
    OUTPUT "${OMLX_M5_B5_DFLASH2_FIXTURE_STAMP}"
    BYPRODUCTS
    "${OMLX_M5_B5_DFLASH2_FIXTURE}"
    "${OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG}"
    "${OMLX_M5_B5_DFLASH2_ORACLE}"
    COMMAND
    "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_b5_dflash2_fixture.py"
    --output-dir
    "${OMLX_M5_B5_DFLASH2_FIXTURE_DIR}"
    DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_b5_dflash2_fixture.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/m5_artifact.py"
    COMMENT "Generating the B5 true DFlash2 fixture and dflash-mlx oracle"
    VERBATIM)
  add_custom_target(
    omlx_m5_b5_dflash2_fixture
    DEPENDS "${OMLX_M5_B5_DFLASH2_FIXTURE_STAMP}")

  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_executable(
      omlx_m5_b5_dflash_program_tests
      tests/b5_dflash_program_tests.cpp)
    target_compile_definitions(
      omlx_m5_b5_dflash_program_tests
      PRIVATE
      OMLX_M5_QWEN_AR_METALLIB_PATH="${omlx_m5_qwen_ar_metallib_PATH}"
      OMLX_M5_DFLASH2_PROGRAM_METALLIB_PATH="${omlx_m5_dflash2_program_metallib_PATH}")
    target_link_libraries(
      omlx_m5_b5_dflash_program_tests
      PRIVATE
      omlx_m5_runtime)
    add_dependencies(
      omlx_m5_b5_dflash_program_tests
      omlx_m5_b4_program_fixture
      omlx_m5_qwen_ar_metallib
      omlx_m5_b5_dflash2_fixture
      omlx_m5_dflash2_program_metallib)
    add_test(
      NAME omlx_m5_b5_dflash_program
      COMMAND
      omlx_m5_b5_dflash_program_tests
      "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}"
      "${OMLX_M5_B5_DFLASH2_FIXTURE}"
      "${OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG}")
    set_tests_properties(omlx_m5_b5_dflash_program PROPERTIES LABELS extended)

    add_executable(
      omlx_m5_b5_dflash2_program_tests
      tests/b5_dflash2_program_tests.cpp)
    target_include_directories(
      omlx_m5_b5_dflash2_program_tests
      PRIVATE
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_compile_definitions(
      omlx_m5_b5_dflash2_program_tests
      PRIVATE
      OMLX_M5_DFLASH2_PROGRAM_METALLIB_PATH="${omlx_m5_dflash2_program_metallib_PATH}")
    target_link_libraries(
      omlx_m5_b5_dflash2_program_tests
      PRIVATE
      omlx_m5_runtime)
    add_dependencies(
      omlx_m5_b5_dflash2_program_tests
      omlx_m5_b5_dflash2_fixture
      omlx_m5_dflash2_program_metallib)

    if(EXISTS "${OMLX_M5_B5_REAL_DFLASH2_DIR}/config.json" AND
       EXISTS "${OMLX_M5_B5_REAL_DFLASH2_DIR}/model.safetensors" AND
       EXISTS "${OMLX_M5_B5_REAL_DFLASH2_DIR}/REVISION")
      add_custom_command(
        OUTPUT "${OMLX_M5_B5_REAL_DFLASH2_ARTIFACT}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
                "${OMLX_M5_B5_REAL_DFLASH2_ARTIFACT_DIR}"
        COMMAND
        "${Python_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/m5_artifact.py"
        convert
        --source "${OMLX_M5_B5_REAL_DFLASH2_DIR}"
        --output "${OMLX_M5_B5_REAL_DFLASH2_ARTIFACT}"
        --source-repo z-lab/Qwen3.8-27B-DFlash2
        --expected-revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4
        --profile dflash2_bf16
        DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/m5_artifact.py"
        "${OMLX_M5_B5_REAL_DFLASH2_DIR}/config.json"
        "${OMLX_M5_B5_REAL_DFLASH2_DIR}/model.safetensors"
        "${OMLX_M5_B5_REAL_DFLASH2_DIR}/REVISION"
        COMMENT "Converting the real Qwen3.8-27B DFlash2 companion artifact"
        VERBATIM)
      add_custom_target(
        omlx_m5_b5_real_dflash2_artifact
        DEPENDS "${OMLX_M5_B5_REAL_DFLASH2_ARTIFACT}")
      add_dependencies(
        omlx_m5_b5_dflash2_program_tests
        omlx_m5_b5_real_dflash2_artifact)
      add_test(
        NAME omlx_m5_b5_dflash2_program
        COMMAND
        omlx_m5_b5_dflash2_program_tests
        "${OMLX_M5_B5_DFLASH2_FIXTURE}"
        "${OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG}"
        "${OMLX_M5_B5_DFLASH2_ORACLE}"
        "${OMLX_M5_B5_REAL_DFLASH2_ARTIFACT}"
        "${OMLX_M5_B5_REAL_DFLASH2_DIR}/config.json")
      set_tests_properties(omlx_m5_b5_dflash2_program PROPERTIES LABELS extended)
    else()
      message(
        STATUS
        "B5 real DFlash2 companion checkpoint not found at ${OMLX_M5_B5_REAL_DFLASH2_DIR}; real-companion test is unavailable")
    endif()
  endif()

  add_executable(
    omlx_m5_inspect_dflash_program
    apps/inspect_dflash_program.cpp)
  target_include_directories(
    omlx_m5_inspect_dflash_program
    PRIVATE
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_definitions(
    omlx_m5_inspect_dflash_program
    PRIVATE
    OMLX_M5_QWEN_AR_METALLIB_PATH="${omlx_m5_qwen_ar_metallib_PATH}"
    OMLX_M5_DFLASH2_PROGRAM_METALLIB_PATH="${omlx_m5_dflash2_program_metallib_PATH}")
  target_link_libraries(
    omlx_m5_inspect_dflash_program
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_inspect_dflash_program
    omlx_m5_b4_program_fixture
    omlx_m5_b5_dflash2_fixture
    omlx_m5_qwen_ar_metallib
    omlx_m5_dflash2_program_metallib)
endif()

add_executable(
  m5rt_runner
  apps/m5rt_runner.cpp)
target_include_directories(
  m5rt_runner
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  m5rt_runner
  PRIVATE
  OMLX_M5_QWEN_AR_METALLIB_PATH="${omlx_m5_qwen_ar_metallib_PATH}")
target_link_libraries(
  m5rt_runner
  PRIVATE
  omlx_m5_core_runtime)
add_dependencies(
  m5rt_runner
  omlx_m5_qwen_ar_metallib)

if(OMLX_M5_BUILD_MLX_FIXTURES)
  add_executable(
    omlx_m5_b6_native_backend_tests
    tests/b6_native_backend_tests.cpp)
  target_link_libraries(
    omlx_m5_b6_native_backend_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b6_native_backend_tests
    omlx_m5_b4_program_fixture
    omlx_m5_b5_dflash2_fixture
    omlx_m5_qwen_ar_metallib
    omlx_m5_dflash2_program_metallib)
  add_test(
    NAME omlx_m5_b6_native_backend
    COMMAND
    omlx_m5_b6_native_backend_tests
    "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}"
    "${omlx_m5_qwen_ar_metallib_PATH}"
    "${OMLX_M5_B5_DFLASH2_FIXTURE}"
    "${OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG}"
    "${omlx_m5_dflash2_program_metallib_PATH}")
  set_tests_properties(omlx_m5_b6_native_backend PROPERTIES LABELS core)
endif()

add_executable(
  mseries_backendd
  apps/mseries_backendd.cpp)
target_include_directories(
  mseries_backendd
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  mseries_backendd
  PRIVATE
  NINFER_METAL_DISPLAY_VERSION="${NINFER_METAL_DISPLAY_VERSION}"
  NINFER_METAL_CODENAME="${NINFER_METAL_CODENAME}"
  NINFER_METAL_SEMVER="${NINFER_METAL_SEMVER}"
  NINFER_METAL_CORE_ABI=${NINFER_METAL_CORE_ABI})
target_link_libraries(
  mseries_backendd
  PRIVATE
  omlx_m5_core_runtime)
add_dependencies(
  mseries_backendd
  omlx_m5_qwen_ar_metallib
  omlx_m5_dflash2_program_metallib)

if(OMLX_M5_BUILD_MLX_FIXTURES)
  add_test(
    NAME omlx_m5_provider_sidecar
    COMMAND
    ${Python_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/provider_sidecar_smoke.py
    $<TARGET_FILE:mseries_backendd>
    "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}"
    "${omlx_m5_qwen_ar_metallib_PATH}"
    "${OMLX_M5_B5_DFLASH2_FIXTURE}"
    "${OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG}"
    "${omlx_m5_dflash2_program_metallib_PATH}")
  set_tests_properties(omlx_m5_provider_sidecar PROPERTIES LABELS core)
endif()

if(OMLX_M5_HAS_NUMPY)
  add_executable(
    omlx_m5_inspect_qwen_program
    apps/inspect_qwen_program.cpp)
  target_include_directories(
    omlx_m5_inspect_qwen_program
    PRIVATE
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(
    omlx_m5_inspect_qwen_program
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_inspect_qwen_program
    omlx_m5_b4_program_fixture)
endif()

add_executable(
  omlx_m5_inspect_layer_schedule
  apps/inspect_layer_schedule.cpp)
target_include_directories(
  omlx_m5_inspect_layer_schedule
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_layer_schedule
  PRIVATE
  omlx_m5_runtime)

add_executable(
  omlx_m5_inspect_command_batch
  apps/inspect_command_batch.cpp)
target_include_directories(
  omlx_m5_inspect_command_batch
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_definitions(
  omlx_m5_inspect_command_batch
  PRIVATE
  OMLX_M5_CLASSIC_METALLIB_PATH="${omlx_m5_classic_metallib_PATH}")
target_link_libraries(
  omlx_m5_inspect_command_batch
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_command_batch
  omlx_m5_classic_metallib)

add_executable(
  omlx_m5_inspect_vocab
  apps/inspect_vocab.cpp)
target_include_directories(
  omlx_m5_inspect_vocab
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_vocab
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_vocab
  omlx_m5_vocab_metallib
  omlx_m5_qmv_t1_metallib
  omlx_m5_rmsnorm_projection_metallib)

add_executable(
  omlx_m5_inspect_gdn
  apps/inspect_gdn.cpp)
target_include_directories(
  omlx_m5_inspect_gdn
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_gdn
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_gdn
  omlx_m5_gdn_layer_metallib
  omlx_m5_qmv_t1_metallib)

add_executable(
  omlx_m5_inspect_mlp
  apps/inspect_mlp.cpp)
target_include_directories(
  omlx_m5_inspect_mlp
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_mlp
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_mlp
  omlx_m5_mlp_metallib
  omlx_m5_mxfp4_small_t_metallib
  omlx_m5_qmv_t1_metallib
  omlx_m5_moe_metallib)

add_executable(
  omlx_m5_inspect_normalization
  apps/inspect_normalization.cpp)
target_include_directories(
  omlx_m5_inspect_normalization
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_normalization
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_normalization
  omlx_m5_rmsnorm_projection_metallib
  omlx_m5_mxfp4_small_t_metallib
  omlx_m5_qmv_t1_metallib)

add_executable(
  omlx_m5_inspect_projection
  apps/inspect_projection.cpp)
target_include_directories(
  omlx_m5_inspect_projection
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_projection
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_projection
  omlx_m5_qmv_t1_metallib)

add_executable(
  omlx_m5_inspect_moe
  apps/inspect_moe.cpp)
target_include_directories(
  omlx_m5_inspect_moe
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_moe
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_moe
  omlx_m5_moe_metallib
  omlx_m5_mxfp4_small_t_metallib)

if(TARGET omlx_m5_mxfp4_tensorops_metallib)
  add_executable(
    omlx_m5_inspect_mxfp4_small_t
    apps/inspect_mxfp4_small_t.cpp)
  target_include_directories(
    omlx_m5_inspect_mxfp4_small_t
    PRIVATE
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(
    omlx_m5_inspect_mxfp4_small_t
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_inspect_mxfp4_small_t
    omlx_m5_mxfp4_small_t_metallib
    omlx_m5_mxfp4_tensorops_metallib)

  add_executable(
    omlx_m5_inspect_qmm_broad
    apps/inspect_qmm_broad.cpp)
  target_compile_definitions(
    omlx_m5_inspect_qmm_broad
    PRIVATE
    OMLX_M5_QMM_BROAD_METALLIB_PATH="${omlx_m5_qmm_broad_metallib_PATH}"
    OMLX_M5_MXFP4_SMALL_T_METALLIB_PATH="${omlx_m5_mxfp4_small_t_metallib_PATH}"
    OMLX_M5_MXFP4_TENSOROPS_METALLIB_PATH="${omlx_m5_mxfp4_tensorops_metallib_PATH}")
  target_include_directories(
    omlx_m5_inspect_qmm_broad
    PRIVATE
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(
    omlx_m5_inspect_qmm_broad
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_inspect_qmm_broad
    omlx_m5_qmm_broad_metallib
    omlx_m5_mxfp4_small_t_metallib
    omlx_m5_mxfp4_tensorops_metallib)
endif()

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(
    omlx_m5_b1_registry_tests
    tests/b1_registry_tests.cpp)
  target_compile_definitions(
    omlx_m5_b1_registry_tests
    PRIVATE
    OMLX_M5_CLASSIC_METALLIB_PATH="${omlx_m5_classic_metallib_PATH}")
  target_link_libraries(
    omlx_m5_b1_registry_tests
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(
    omlx_m5_b1_registry_tests
    omlx_m5_classic_metallib)
  add_test(
    NAME omlx_m5_b1_registry
    COMMAND omlx_m5_b1_registry_tests)
  set_tests_properties(omlx_m5_b1_registry PROPERTIES LABELS extended)
endif()

add_executable(
  omlx_m5_inspect_runtime
  apps/inspect_runtime.cpp)
target_include_directories(
  omlx_m5_inspect_runtime
  PRIVATE
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(
  omlx_m5_inspect_runtime
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_inspect_runtime
  omlx_m5_classic_metallib)

if(OMLX_M5_BUILD_PROBES)
  set(_omlx_m5_probe_nax_path "${omlx_m5_nax_metallib_PATH}")
  if(NOT _omlx_m5_probe_nax_path AND TARGET omlx_m5_mxfp4_nax_metallib)
    set(_omlx_m5_probe_nax_path "${omlx_m5_mxfp4_nax_metallib_PATH}")
  endif()
  add_executable(
    omlx_m5_probe
    probes/m5_probe.mm)
  target_compile_options(
    omlx_m5_probe
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror)
  target_compile_definitions(
    omlx_m5_probe
    PRIVATE
    OMLX_M5_CLASSIC_METALLIB_PATH="${omlx_m5_classic_metallib_PATH}"
    OMLX_M5_NAX_METALLIB_PATH="${_omlx_m5_probe_nax_path}")
  target_link_libraries(
    omlx_m5_probe
    PRIVATE
    omlx_m5_runtime)
  add_dependencies(omlx_m5_probe omlx_m5_classic_metallib)
  if(TARGET omlx_m5_nax_metallib)
    add_dependencies(omlx_m5_probe omlx_m5_nax_metallib)
  elseif(TARGET omlx_m5_mxfp4_nax_metallib)
    add_dependencies(omlx_m5_probe omlx_m5_mxfp4_nax_metallib)
  endif()
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(
      NAME omlx_m5_probe_smoke
      COMMAND omlx_m5_probe --bytes 4194304 --iterations 2)
    set_tests_properties(omlx_m5_probe_smoke PROPERTIES LABELS extended)
  endif()
  add_executable(
    omlx_m5_nax_qmm_probe
    probes/nax_qmm_probe.mm)
  target_compile_options(
    omlx_m5_nax_qmm_probe
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror)
  target_compile_definitions(
    omlx_m5_nax_qmm_probe
    PRIVATE
    OMLX_M5_NAX_METALLIB_PATH="${omlx_m5_nax_metallib_PATH}")
  target_link_libraries(
    omlx_m5_nax_qmm_probe
    PRIVATE
    omlx_m5_runtime)
  if(TARGET omlx_m5_nax_metallib)
    add_dependencies(omlx_m5_nax_qmm_probe omlx_m5_nax_metallib)
  endif()
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(
      NAME omlx_m5_nax_qmm_probe_boundary
      COMMAND
        omlx_m5_nax_qmm_probe
        --m 1
        --n 64
        --k 64
        --bits 5
        --iterations 1)
    set_tests_properties(omlx_m5_nax_qmm_probe_boundary PROPERTIES LABELS extended)
  endif()
  add_executable(
    omlx_m5_hw_counter_probe
    tools/hw_counter_probe.cpp)
  target_include_directories(
    omlx_m5_hw_counter_probe
    PRIVATE
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(
    omlx_m5_hw_counter_probe
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror)
  target_compile_definitions(
    omlx_m5_hw_counter_probe
    PRIVATE
    OMLX_M5_CLASSIC_METALLIB_PATH="${omlx_m5_classic_metallib_PATH}"
    OMLX_M5_NAX_METALLIB_PATH="${omlx_m5_nax_metallib_PATH}")
  target_link_libraries(
    omlx_m5_hw_counter_probe
    PRIVATE
    omlx_m5_core_runtime)
  add_dependencies(omlx_m5_hw_counter_probe omlx_m5_classic_metallib)
  if(TARGET omlx_m5_nax_metallib)
    add_dependencies(omlx_m5_hw_counter_probe omlx_m5_nax_metallib)
  endif()
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(
      NAME omlx_m5_hw_counter_probe_smoke
      COMMAND omlx_m5_hw_counter_probe --mode enumerate --iterations 2)
    set_tests_properties(omlx_m5_hw_counter_probe_smoke PROPERTIES LABELS extended)
  endif()
endif()

if(OMLX_M5_BUILD_PYTHON)
  find_package(
    Python 3.11
    COMPONENTS Interpreter Development.Module
    REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE OMLX_M5_NANOBIND_RESULT)
  if(NOT OMLX_M5_NANOBIND_RESULT EQUAL 0)
    message(
      FATAL_ERROR
      "nanobind is required for OMLX_M5_BUILD_PYTHON=ON; install nanobind==2.15.0 in ${Python_EXECUTABLE}")
  endif()
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(
    omlx_m5_native
    NB_STATIC
    STABLE_ABI
    bindings/python_module.cpp)
  target_link_libraries(
    omlx_m5_native
    PRIVATE
    omlx_m5_core_runtime)
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(
      NAME omlx_m5_python_binding
      COMMAND
        "${Python_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_binding_smoke.py"
        "$<TARGET_FILE_DIR:omlx_m5_native>")
    set_tests_properties(omlx_m5_python_binding PROPERTIES LABELS extended)
  endif()
  add_dependencies(
    omlx_m5_native
    omlx_m5_qwen_ar_metallib
    omlx_m5_dflash2_program_metallib)
  if(OMLX_M5_BUILD_MLX_FIXTURES)
    add_dependencies(
      omlx_m5_native
      omlx_m5_b4_program_fixture
      omlx_m5_b5_dflash2_fixture)
    if(OMLX_M5_BUILD_EXTENDED_TESTS)
      add_test(
        NAME omlx_m5_python_native_binding
        COMMAND
          "${Python_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_binding_native.py"
          "$<TARGET_FILE_DIR:omlx_m5_native>"
          "${OMLX_M5_B4_PROGRAM_FIXTURE_DIR}"
          "${omlx_m5_qwen_ar_metallib_PATH}"
          "${OMLX_M5_B5_DFLASH2_FIXTURE}"
          "${OMLX_M5_B5_DFLASH2_FIXTURE_CONFIG}"
          "${omlx_m5_dflash2_program_metallib_PATH}")
      set_tests_properties(omlx_m5_python_native_binding PROPERTIES LABELS extended)
    endif()
  endif()
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(
      NAME omlx_m5_b0_artifact_roundtrip
      COMMAND
        "${Python_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/b0_artifact_roundtrip.py"
        --cpp-inspector
        "$<TARGET_FILE:omlx_m5_inspect_artifact>"
        --golden
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/b0_golden_vectors.json")
    set_tests_properties(
      omlx_m5_b0_artifact_roundtrip
      PROPERTIES
      TIMEOUT 120
      LABELS extended)
    add_test(
      NAME omlx_m5_b1_materialization_roundtrip
      COMMAND
        "${Python_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/b1_materialization_roundtrip.py"
        --inspector
        "$<TARGET_FILE:omlx_m5_inspect_materialization>")
    set_tests_properties(
      omlx_m5_b1_materialization_roundtrip
      PROPERTIES
      TIMEOUT 120
      LABELS extended)
  endif()
endif()

# Full-model mathematical qualification, separate from the historical control fixture.
add_custom_target(omlx_m5_qwen_forward_resources)
add_dependencies(omlx_m5_qwen_forward_resources
  omlx_m5_attention_exact_metallib
  omlx_m5_position_sampling_metallib
  omlx_m5_row_exact_metallib
  omlx_m5_dflash_forward_metallib
  omlx_m5_attention_split_kv_metallib
  omlx_m5_target_verify_gpu_metallib
  omlx_m5_quantized_matrix_metallib
  omlx_m5_qwen_forward_metallib omlx_m5_vocab_metallib omlx_m5_qmv_t1_metallib
  omlx_m5_qmm_small_t_metallib omlx_m5_qmm_broad_metallib omlx_m5_mxfp4_small_t_metallib
  omlx_m5_rmsnorm_projection_metallib omlx_m5_attention_postprocess_metallib
  omlx_m5_qwen_vision_metallib
  omlx_m5_gdn_layer_metallib omlx_m5_mlp_metallib omlx_m5_moe_metallib)
if(TARGET omlx_m5_mxfp4_nax_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_mxfp4_nax_metallib)
endif()
if(TARGET omlx_m5_affine_nax_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_affine_nax_metallib)
endif()
if(TARGET omlx_m5_bf16_nax_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_bf16_nax_metallib)
endif()
if(TARGET omlx_m5_moe_nax_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_moe_nax_metallib)
endif()
if(TARGET omlx_m5_attention_affine4_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_attention_affine4_metallib)
endif()
if(TARGET omlx_m5_attention_nax_prefill_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_attention_nax_prefill_metallib)
endif()
if(TARGET omlx_m5_attention_sage2_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_attention_sage2_metallib)
endif()
if(TARGET omlx_m5_attention_minference_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_attention_minference_metallib)
endif()
if(TARGET omlx_m5_gdn_chunk_nax_metallib)
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_gdn_chunk_nax_metallib)
endif()

omlx_m5_compile_metallib(omlx_m5_bounded_batch_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/bounded_batch.metal"
  "omlx_m5_bounded_batch.metallib" "15.0")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_bounded_batch_metallib)

omlx_m5_compile_metallib(omlx_m5_mtp_forward_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mtp_forward.metal"
  "omlx_m5_mtp_forward.metallib" "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_mtp_forward_metallib)

omlx_m5_compile_metallib(omlx_m5_lora_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/lora.metal"
  "omlx_m5_lora.metallib" "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_lora_metallib)

omlx_m5_compile_metallib(omlx_m5_mla_attention_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mla_attention.metal"
  "omlx_m5_mla_attention.metallib" "15.0"
  EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rope_yarn_common.h")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_mla_attention_metallib)

omlx_m5_compile_metallib(omlx_m5_attention_page_score_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention_page_score.metal"
  "omlx_m5_attention_page_score.metallib" "15.0")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_attention_page_score_metallib)

# [MODEL:DeepSeek-V4.1-Flash] Isolated Metal kernel compilations
omlx_m5_compile_metallib(omlx_m5_deepseek_v41_hc_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_v41_hc.metal"
  "omlx_m5_deepseek_v41_hc.metallib" "15.0")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_deepseek_v41_hc_metallib)

omlx_m5_compile_metallib(omlx_m5_deepseek_v41_mla_csa2_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_v41_mla_csa2.metal"
  "omlx_m5_deepseek_v41_mla_csa2.metallib" "15.0")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_deepseek_v41_mla_csa2_metallib)

omlx_m5_compile_metallib(omlx_m5_deepseek_v41_moe_gate_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_v41_moe_gate.metal"
  "omlx_m5_deepseek_v41_moe_gate.metallib" "15.0")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_deepseek_v41_moe_gate_metallib)

omlx_m5_compile_metallib(omlx_m5_deepseek_v41_engram_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_v41_engram.metal"
  "omlx_m5_deepseek_v41_engram.metallib" "15.0")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_deepseek_v41_engram_metallib)

if(OMLX_M5_MACOS_SDK_VERSION VERSION_GREATER_EQUAL 27.0)
  omlx_m5_compile_metallib(omlx_m5_mivt_moe_decode_metallib
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_moe_decode.metal"
    "omlx_m5_mivt_moe_decode.metallib" "27.0"
    EXTRA_FLAGS -std=metal4.0
    EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_common.h"
                  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_mivt_moe_decode_metallib)

  omlx_m5_compile_metallib(omlx_m5_mivt_verify_nax_metallib
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_verify_nax.metal"
    "omlx_m5_mivt_verify_nax.metallib" "27.0"
    EXTRA_FLAGS -std=metal4.0
    EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_common.h"
                  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_mivt_verify_nax_metallib)

  omlx_m5_compile_metallib(omlx_m5_mivt_wxa8_nax_metallib
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_wxa8_nax.metal"
    "omlx_m5_mivt_wxa8_nax.metallib" "27.0"
    EXTRA_FLAGS -std=metal4.0
    EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_common.h"
                  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_mivt_wxa8_nax_metallib)

  omlx_m5_compile_metallib(omlx_m5_deepseek_v41_backend_metallib
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_v41_backend.metal"
    "omlx_m5_deepseek_v41_backend.metallib" "27.0"
    EXTRA_FLAGS -std=metal4.0
    EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mivt_common.h"
                  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h"
                  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fp4_codec.h")
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_deepseek_v41_backend_metallib)
endif()

add_dependencies(mseries_backendd omlx_m5_qwen_forward_resources)
if(TARGET omlx_m5_native)
  add_dependencies(omlx_m5_native omlx_m5_qwen_forward_resources)
endif()
add_dependencies(m5rt_runner omlx_m5_qwen_forward_resources)
if(TARGET omlx_m5_hw_counter_probe)
  add_dependencies(omlx_m5_hw_counter_probe omlx_m5_qwen_forward_resources)
endif()

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(omlx_m5_tf_row_exact_tests tests/tf_row_exact_tests.cpp)
  target_include_directories(omlx_m5_tf_row_exact_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_tf_row_exact_tests PRIVATE omlx_m5_runtime)
  add_dependencies(omlx_m5_tf_row_exact_tests omlx_m5_row_exact_metallib
    omlx_m5_quantized_matrix_metallib
    omlx_m5_qmv_t1_metallib omlx_m5_qmm_small_t_metallib omlx_m5_qmm_broad_metallib
    omlx_m5_mxfp4_small_t_metallib omlx_m5_qwen_forward_metallib)
  add_test(NAME omlx_m5_p02_tf_row_exact COMMAND $<TARGET_FILE:omlx_m5_tf_row_exact_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_p02_tf_row_exact PROPERTIES LABELS extended)
endif()

# [MODEL:DeepSeek-V4.1-Flash] Stage 2 unit/Metal tests & Tiny-Config PyTorch parity runner
add_executable(omlx_m5_dsv41_stage2_tests tests/dsv41_stage2_tests.cpp)
target_link_libraries(omlx_m5_dsv41_stage2_tests PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_dsv41_stage2_tests
  omlx_m5_deepseek_v41_hc_metallib
  omlx_m5_deepseek_v41_mla_csa2_metallib
  omlx_m5_deepseek_v41_moe_gate_metallib
  omlx_m5_deepseek_v41_engram_metallib)
add_test(NAME omlx_m5_dsv41_stage2 COMMAND $<TARGET_FILE:omlx_m5_dsv41_stage2_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_dsv41_stage2 PROPERTIES LABELS core)

add_executable(omlx_m5_dsv41_stage2_runner tests/dsv41_stage2_oracle_runner.cpp)
target_include_directories(omlx_m5_dsv41_stage2_runner PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_dsv41_stage2_runner PRIVATE omlx_m5_runtime)

# [MODEL:DeepSeek-V4.1-Flash] Stage 3 Row-Interleaved Engram SSD Offload & 0-ULP GPU tests
add_executable(omlx_m5_dsv41_stage3_tests tests/dsv41_stage3_tests.cpp)
target_link_libraries(omlx_m5_dsv41_stage3_tests PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_dsv41_stage3_tests omlx_m5_deepseek_v41_engram_metallib)
add_test(NAME omlx_m5_dsv41_stage3 COMMAND $<TARGET_FILE:omlx_m5_dsv41_stage3_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_dsv41_stage3 PROPERTIES LABELS core)

# [MODEL:DeepSeek-V4.1-Flash] Stage 5 Tri-State MIVT2.5e Metal 4 Microkernels & SharedEvent Engram
if(TARGET omlx_m5_mivt_moe_decode_metallib AND
   TARGET omlx_m5_mivt_verify_nax_metallib AND
   TARGET omlx_m5_mivt_wxa8_nax_metallib)
  add_executable(omlx_m5_dsv41_stage5_tests tests/dsv41_stage5_tests.mm)
  target_include_directories(omlx_m5_dsv41_stage5_tests PRIVATE
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_features(omlx_m5_dsv41_stage5_tests PRIVATE cxx_std_20)
  target_compile_options(omlx_m5_dsv41_stage5_tests PRIVATE
    -Wall -Wextra -Wpedantic -Werror
    "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
  target_link_libraries(omlx_m5_dsv41_stage5_tests PRIVATE
    omlx_m5_runtime
    "-framework Foundation"
    "-framework Metal")
  add_dependencies(omlx_m5_dsv41_stage5_tests
    omlx_m5_mivt_moe_decode_metallib
    omlx_m5_mivt_verify_nax_metallib
    omlx_m5_mivt_wxa8_nax_metallib
    omlx_m5_deepseek_v41_engram_metallib)
  add_test(NAME omlx_m5_dsv41_stage5 COMMAND $<TARGET_FILE:omlx_m5_dsv41_stage5_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}" --mode unit)
  set_tests_properties(omlx_m5_dsv41_stage5 PROPERTIES LABELS core)
endif()

# [MODEL:DeepSeek-V4.1-Flash] Stage 6 UMA/KV/SharedPinned/NvmeKvTier Suite
add_executable(omlx_m5_dsv41_stage6_tests tests/dsv41_stage6_tests.mm)
target_include_directories(omlx_m5_dsv41_stage6_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_features(omlx_m5_dsv41_stage6_tests PRIVATE cxx_std_20)
target_compile_options(omlx_m5_dsv41_stage6_tests PRIVATE
  -Wall -Wextra -Wpedantic -Werror
  "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(omlx_m5_dsv41_stage6_tests PRIVATE
  omlx_m5_runtime
  "-framework Foundation"
  "-framework Metal")
add_test(NAME omlx_m5_dsv41_stage6 COMMAND $<TARGET_FILE:omlx_m5_dsv41_stage6_tests>
  --mode unit)
set_tests_properties(omlx_m5_dsv41_stage6 PROPERTIES LABELS core)

# [MODEL:DeepSeek-V4.1-Flash] Stage 7 GPU-Resident MIVT2.5e + DSpark + Engram End-to-End Backend Suite
add_executable(omlx_m5_dsv41_stage7_tests tests/dsv41_stage7_tests.mm)
target_include_directories(omlx_m5_dsv41_stage7_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_features(omlx_m5_dsv41_stage7_tests PRIVATE cxx_std_20)
target_compile_options(omlx_m5_dsv41_stage7_tests PRIVATE
  -Wall -Wextra -Wpedantic -Werror
  "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(omlx_m5_dsv41_stage7_tests PRIVATE
  omlx_m5_runtime
  "-framework Foundation"
  "-framework Metal")
add_dependencies(omlx_m5_dsv41_stage7_tests omlx_m5_qwen_forward_resources)
add_test(NAME omlx_m5_dsv41_stage7 COMMAND $<TARGET_FILE:omlx_m5_dsv41_stage7_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}" --mode unit)
set_tests_properties(omlx_m5_dsv41_stage7 PROPERTIES LABELS core)

add_executable(omlx_m5_p03_selector_tests tests/p03_selector_tests.cpp)
target_include_directories(omlx_m5_p03_selector_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_p03_selector_tests PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_p03_selector_tests omlx_m5_dflash_forward_metallib)
add_test(NAME omlx_m5_p03_selector COMMAND $<TARGET_FILE:omlx_m5_p03_selector_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_p03_selector PROPERTIES LABELS core)

if(OMLX_M5_BUILD_EXTENDED_TESTS)
  add_executable(omlx_m5_p05_page_pool_tests tests/p05_page_pool_tests.cpp)
  target_link_libraries(omlx_m5_p05_page_pool_tests PRIVATE omlx_m5_runtime)
  add_dependencies(omlx_m5_p05_page_pool_tests omlx_m5_attention_postprocess_metallib)
  add_test(NAME omlx_m5_p05_page_pool COMMAND $<TARGET_FILE:omlx_m5_p05_page_pool_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_p05_page_pool PROPERTIES LABELS extended)
endif()

add_executable(omlx_m5_tf_attention_exact_tests tests/tf_attention_exact_tests.cpp)
target_include_directories(omlx_m5_tf_attention_exact_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_tf_attention_exact_tests PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_tf_attention_exact_tests omlx_m5_attention_exact_metallib)
add_test(NAME omlx_m5_p06_tf_attention_exact COMMAND $<TARGET_FILE:omlx_m5_tf_attention_exact_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_p06_tf_attention_exact PROPERTIES LABELS core)

add_executable(omlx_m5_benchmark_p06_qk_fusion apps/benchmark_qk_fusion.cpp)
target_include_directories(omlx_m5_benchmark_p06_qk_fusion PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_benchmark_p06_qk_fusion PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_benchmark_p06_qk_fusion
  omlx_m5_attention_postprocess_metallib)

add_executable(omlx_m5_benchmark_dflash_slice apps/benchmark_dflash_slice.cpp)
target_include_directories(omlx_m5_benchmark_dflash_slice PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_benchmark_dflash_slice PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_benchmark_dflash_slice omlx_m5_qwen_forward_resources)

add_executable(omlx_m5_benchmark_projection_candidates apps/benchmark_projection_candidates.cpp)
target_include_directories(omlx_m5_benchmark_projection_candidates PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_benchmark_projection_candidates PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_benchmark_projection_candidates omlx_m5_qwen_forward_resources)
add_dependencies(omlx_m5_benchmark_projection_candidates omlx_m5_quantized_matrix_metallib)

add_executable(omlx_m5_inspect_forward_routes apps/inspect_forward_routes.cpp)
target_include_directories(omlx_m5_inspect_forward_routes PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_inspect_forward_routes PRIVATE omlx_m5_runtime)

add_executable(omlx_m5_benchmark_gdn_prefill apps/benchmark_gdn_prefill.cpp)
target_include_directories(omlx_m5_benchmark_gdn_prefill PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_benchmark_gdn_prefill PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_benchmark_gdn_prefill omlx_m5_qwen_forward_resources
  omlx_m5_gdn_candidate_io_metallib omlx_m5_gdn_prefill_candidates_metallib)

add_executable(omlx_m5_benchmark_long_kv_attention apps/benchmark_long_kv_attention.cpp)
target_include_directories(omlx_m5_benchmark_long_kv_attention PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_benchmark_long_kv_attention PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_benchmark_long_kv_attention omlx_m5_qwen_forward_resources)
add_dependencies(omlx_m5_benchmark_long_kv_attention
  omlx_m5_attention_contiguous_control_metallib)
add_dependencies(omlx_m5_benchmark_long_kv_attention omlx_m5_attention_split_kv_metallib)

add_executable(omlx_m5_benchmark_p10_batch apps/benchmark_p10_batch.cpp)
target_include_directories(omlx_m5_benchmark_p10_batch PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_benchmark_p10_batch PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_benchmark_p10_batch omlx_m5_qwen_forward_resources)

if(TARGET omlx_m5_p11_fp4_native_metallib)
  add_executable(omlx_m5_p11_tensor_canary apps/p11_tensor_canary.mm)
  target_include_directories(omlx_m5_p11_tensor_canary PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_p11_tensor_canary PRIVATE omlx_m5_runtime)
  target_compile_options(omlx_m5_p11_tensor_canary PRIVATE -fobjc-arc)
  add_dependencies(omlx_m5_p11_tensor_canary omlx_m5_p11_fp4_native_metallib)
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(NAME omlx_m5_p11_tensor_canary COMMAND $<TARGET_FILE:omlx_m5_p11_tensor_canary>
      "${OMLX_M5_METAL_OUTPUT_DIR}/omlx_m5_p11_fp4_native.metallib")
    set_tests_properties(omlx_m5_p11_tensor_canary PROPERTIES LABELS extended)
  endif()
endif()

if(TARGET omlx_m5_affine_lane_metallib)
  add_executable(omlx_m5_tf_affine_lane_tests tests/tf_affine_lane_tests.cpp)
  target_include_directories(omlx_m5_tf_affine_lane_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_tf_affine_lane_tests PRIVATE omlx_m5_runtime)
  add_dependencies(omlx_m5_tf_affine_lane_tests omlx_m5_affine_lane_metallib)
  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_test(NAME omlx_m5_p11_tf_affine_lane COMMAND $<TARGET_FILE:omlx_m5_tf_affine_lane_tests>
      "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_p11_tf_affine_lane PROPERTIES LABELS extended)
  endif()
endif()

add_executable(omlx_m5_p11_layout_inventory apps/p11_layout_inventory.cpp)
target_include_directories(omlx_m5_p11_layout_inventory PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_p11_layout_inventory PRIVATE omlx_m5_runtime)

add_executable(omlx_m5_export_p12_routes apps/export_p12_routes.cpp)
target_include_directories(omlx_m5_export_p12_routes PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_link_libraries(omlx_m5_export_p12_routes PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_export_p12_routes omlx_m5_qwen_forward_resources)

# Reconfigure when execution sources change, then bind the compiled runtime to
# the same source identity used by checkpoint and route provenance.
file(GLOB_RECURSE OMLX_M5_EXECUTION_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/*.mm"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.in" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*")
list(APPEND OMLX_M5_EXECUTION_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
list(SORT OMLX_M5_EXECUTION_SOURCES)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${OMLX_M5_EXECUTION_SOURCES})
set(OMLX_M5_EXECUTION_HASH_INPUT "${CMAKE_CXX_COMPILER_ID}:${CMAKE_CXX_COMPILER_VERSION}:${CMAKE_BUILD_TYPE}:${CMAKE_CXX_FLAGS}")
foreach(OMLX_M5_EXECUTION_SOURCE IN LISTS OMLX_M5_EXECUTION_SOURCES)
  file(SHA256 "${OMLX_M5_EXECUTION_SOURCE}" OMLX_M5_EXECUTION_FILE_HASH)
  file(RELATIVE_PATH OMLX_M5_EXECUTION_RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${OMLX_M5_EXECUTION_SOURCE}")
  string(APPEND OMLX_M5_EXECUTION_HASH_INPUT "\n${OMLX_M5_EXECUTION_RELATIVE}:${OMLX_M5_EXECUTION_FILE_HASH}")
endforeach()
string(SHA256 OMLX_M5_EXECUTION_SOURCE_ID "${OMLX_M5_EXECUTION_HASH_INPUT}")
configure_file(src/execution_build_identity.h.in generated/execution_build_identity.h @ONLY)
target_include_directories(omlx_m5_core_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

add_executable(omlx_m5_step2_wide_nax_tests tests/step2_wide_nax_tests.cpp)
target_include_directories(omlx_m5_step2_wide_nax_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(omlx_m5_step2_wide_nax_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(omlx_m5_step2_wide_nax_tests PRIVATE omlx_m5_core_runtime)
add_dependencies(omlx_m5_step2_wide_nax_tests omlx_m5_qwen_forward_resources)
if(TARGET omlx_m5_mxfp4_nax_metallib)
  add_dependencies(omlx_m5_step2_wide_nax_tests
    omlx_m5_mxfp4_nax_metallib
    omlx_m5_affine_nax_metallib
    omlx_m5_bf16_nax_metallib)
endif()
add_test(NAME omlx_m5_step2_wide_nax COMMAND $<TARGET_FILE:omlx_m5_step2_wide_nax_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_step2_wide_nax PROPERTIES LABELS core)

add_executable(omlx_m5_lora_dual_mode_tests tests/lora_dual_mode_tests.cpp)
target_include_directories(omlx_m5_lora_dual_mode_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(omlx_m5_lora_dual_mode_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(omlx_m5_lora_dual_mode_tests PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_lora_dual_mode_tests omlx_m5_qwen_forward_resources)
add_test(NAME omlx_m5_lora_dual_mode COMMAND $<TARGET_FILE:omlx_m5_lora_dual_mode_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_lora_dual_mode PROPERTIES LABELS core)

add_executable(omlx_m5_deepseek_mla_tests tests/deepseek_mla_tests.cpp)
target_include_directories(omlx_m5_deepseek_mla_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(omlx_m5_deepseek_mla_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(omlx_m5_deepseek_mla_tests PRIVATE omlx_m5_runtime)
add_dependencies(omlx_m5_deepseek_mla_tests omlx_m5_qwen_forward_resources)
add_test(NAME omlx_m5_deepseek_mla COMMAND $<TARGET_FILE:omlx_m5_deepseek_mla_tests>
  "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_deepseek_mla PROPERTIES LABELS core)

if(TARGET omlx_m5_attention_nax_prefill_metallib AND TARGET omlx_m5_attention_affine4_metallib)
  add_executable(omlx_m5_m2_gqa_flash_tests tests/m2_gqa_flash_tests.cpp)
  target_include_directories(omlx_m5_m2_gqa_flash_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_m2_gqa_flash_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_m2_gqa_flash_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_m2_gqa_flash_tests
    omlx_m5_attention_nax_prefill_metallib
    omlx_m5_attention_affine4_metallib)
  add_test(NAME omlx_m5_m2_gqa_flash COMMAND $<TARGET_FILE:omlx_m5_m2_gqa_flash_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_m2_gqa_flash PROPERTIES LABELS core)
endif()

if(TARGET omlx_m5_attention_sage2_metallib AND TARGET omlx_m5_attention_minference_metallib)
  add_executable(omlx_m5_m2_sage2_minference_tests tests/m2_sage2_minference_tests.cpp)
  target_include_directories(omlx_m5_m2_sage2_minference_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_m2_sage2_minference_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_m2_sage2_minference_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_m2_sage2_minference_tests
    omlx_m5_attention_nax_prefill_metallib
    omlx_m5_attention_affine4_metallib
    omlx_m5_attention_sage2_metallib
    omlx_m5_attention_minference_metallib)
  add_test(NAME omlx_m5_m2_sage2_minference COMMAND $<TARGET_FILE:omlx_m5_m2_sage2_minference_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_m2_sage2_minference PROPERTIES LABELS core)
endif()

if(OMLX_M5_BUILD_MLX_FIXTURES)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution/fixture.stamp"
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_qwen_execution_fixture.py"
      --output-dir "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_qwen_execution_fixture.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/qwen_reference.py" "${CMAKE_CURRENT_SOURCE_DIR}/tools/m5_artifact.py"
    VERBATIM)
  add_custom_target(omlx_m5_qwen_execution_fixture
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution/fixture.stamp")

  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution/fixture.stamp"
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_dflash_execution_fixture.py"
      --output-dir "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution"
      --target "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution/affine"
    DEPENDS omlx_m5_qwen_execution_fixture "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_dflash_execution_fixture.py"
    VERBATIM)
  add_custom_target(omlx_m5_dflash_execution_fixture
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution/fixture.stamp")

  add_dependencies(omlx_m5_b6_native_backend_tests
    omlx_m5_qwen_forward_resources
    omlx_m5_qwen_execution_fixture
    omlx_m5_dflash_execution_fixture)
  if(TARGET omlx_m5_native)
    add_dependencies(omlx_m5_native
      omlx_m5_qwen_execution_fixture
      omlx_m5_dflash_execution_fixture)
  endif()

  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_executable(omlx_m5_qwen_forward_tests tests/qwen_forward_tests.cpp)
    target_include_directories(omlx_m5_qwen_forward_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_qwen_forward_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_qwen_forward_tests
      omlx_m5_moe_metallib
      omlx_m5_qwen_forward_metallib omlx_m5_vocab_metallib omlx_m5_qmv_t1_metallib
      omlx_m5_qmm_small_t_metallib omlx_m5_qmm_broad_metallib
      omlx_m5_mxfp4_small_t_metallib omlx_m5_rmsnorm_projection_metallib
      omlx_m5_attention_postprocess_metallib omlx_m5_gdn_layer_metallib omlx_m5_mlp_metallib
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_qwen_forward COMMAND "${Python_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_qwen_execution.py" $<TARGET_FILE:omlx_m5_qwen_forward_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution" "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_qwen_forward PROPERTIES
      RESOURCE_LOCK qwen_execution_fixture
      LABELS extended)

    add_executable(omlx_m5_p02_route_tests tests/p02_route_tests.cpp)
    target_include_directories(omlx_m5_p02_route_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p02_route_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p02_route_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_p02_route_ab COMMAND $<TARGET_FILE:omlx_m5_p02_route_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution" "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_p02_route_ab PROPERTIES LABELS extended)
  endif()

  add_executable(omlx_m5_dflash_forward_tests tests/dflash_forward_tests.cpp)
  target_include_directories(omlx_m5_dflash_forward_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_dflash_forward_tests PRIVATE omlx_m5_runtime)
  add_dependencies(omlx_m5_dflash_forward_tests omlx_m5_qwen_forward_resources omlx_m5_dflash_execution_fixture)
  add_test(NAME omlx_m5_dflash_forward COMMAND "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_dflash_execution.py" $<TARGET_FILE:omlx_m5_dflash_forward_tests>
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution" "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(
    omlx_m5_dflash_forward
    PROPERTIES
    RESOURCE_LOCK dflash_execution_fixture
    LABELS core)

  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_executable(omlx_m5_p04_verify_tests tests/p04_target_verify_tests.cpp)
    target_include_directories(omlx_m5_p04_verify_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p04_verify_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p04_verify_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_p04_verify COMMAND $<TARGET_FILE:omlx_m5_p04_verify_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
      "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_p04_verify PROPERTIES LABELS extended)

    add_executable(omlx_m5_p05_qwen_paging_tests tests/p05_qwen_paging_tests.cpp)
    target_include_directories(omlx_m5_p05_qwen_paging_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p05_qwen_paging_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p05_qwen_paging_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_p05_qwen_paging COMMAND $<TARGET_FILE:omlx_m5_p05_qwen_paging_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution" "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_p05_qwen_paging PROPERTIES LABELS extended)
  endif()

  add_executable(omlx_m5_tf_gdn_state_tests tests/tf_gdn_state_tests.cpp)
  target_include_directories(omlx_m5_tf_gdn_state_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_tf_gdn_state_tests PRIVATE omlx_m5_runtime)
  add_dependencies(omlx_m5_tf_gdn_state_tests omlx_m5_qwen_forward_resources omlx_m5_qwen_execution_fixture)
  add_test(NAME omlx_m5_p07_tf_state COMMAND $<TARGET_FILE:omlx_m5_tf_gdn_state_tests>
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution" "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_p07_tf_state PROPERTIES LABELS core)

  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_executable(omlx_m5_p06_attention_tests tests/p06_attention_tests.cpp)
    target_include_directories(omlx_m5_p06_attention_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p06_attention_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p06_attention_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_p06_attention COMMAND $<TARGET_FILE:omlx_m5_p06_attention_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution" "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_p06_attention PROPERTIES LABELS extended)
  endif()

  add_executable(omlx_m5_p08_prefix_tests tests/p08_prefix_tests.cpp)
  target_include_directories(omlx_m5_p08_prefix_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_p08_prefix_tests PRIVATE omlx_m5_runtime)
  add_dependencies(omlx_m5_p08_prefix_tests omlx_m5_qwen_forward_resources
    omlx_m5_qwen_execution_fixture omlx_m5_dflash_execution_fixture)
  add_test(NAME omlx_m5_p08_prefix COMMAND $<TARGET_FILE:omlx_m5_p08_prefix_tests>
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
    "${OMLX_M5_METAL_OUTPUT_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution")
  set_tests_properties(omlx_m5_p08_prefix PROPERTIES LABELS core)

  if(OMLX_M5_BUILD_EXTENDED_TESTS)
    add_executable(omlx_m5_p09_concurrency_tests tests/p09_concurrency_tests.cpp)
    target_include_directories(omlx_m5_p09_concurrency_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p09_concurrency_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p09_concurrency_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture omlx_m5_dflash_execution_fixture)
    add_test(NAME omlx_m5_p09_concurrency COMMAND $<TARGET_FILE:omlx_m5_p09_concurrency_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
      "${OMLX_M5_METAL_OUTPUT_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution")
    add_test(NAME omlx_m5_p10_batch COMMAND $<TARGET_FILE:omlx_m5_p09_concurrency_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
      "${OMLX_M5_METAL_OUTPUT_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution" --p10)
    set_tests_properties(omlx_m5_p09_concurrency omlx_m5_p10_batch PROPERTIES LABELS extended)

    add_executable(omlx_m5_p10_batch_state_tests tests/p10_batch_state_tests.cpp)
    target_include_directories(omlx_m5_p10_batch_state_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p10_batch_state_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p10_batch_state_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_p10_batch_state COMMAND $<TARGET_FILE:omlx_m5_p10_batch_state_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
      "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_p10_batch_state PROPERTIES LABELS extended)

    add_executable(omlx_m5_p12_route_tests tests/p12_route_tests.cpp)
    target_include_directories(omlx_m5_p12_route_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_p12_route_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_p12_route_tests omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_p12_route COMMAND $<TARGET_FILE:omlx_m5_p12_route_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution/moe-mxfp4"
      "${OMLX_M5_METAL_OUTPUT_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/p12-control-trace.json")
    add_test(NAME omlx_m5_p12_route_affine COMMAND $<TARGET_FILE:omlx_m5_p12_route_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution/moe-affine"
      "${OMLX_M5_METAL_OUTPUT_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/p12-control-affine.json")
    set_tests_properties(omlx_m5_p12_route omlx_m5_p12_route_affine PROPERTIES LABELS extended)

    add_executable(omlx_m5_w2_ninfer_features_tests tests/w2_ninfer_features_tests.cpp)
    target_include_directories(omlx_m5_w2_ninfer_features_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_compile_options(omlx_m5_w2_ninfer_features_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(omlx_m5_w2_ninfer_features_tests PRIVATE omlx_m5_core_runtime)
    add_dependencies(omlx_m5_w2_ninfer_features_tests
      omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture
      omlx_m5_dflash_execution_fixture)
    add_test(NAME omlx_m5_w2_ninfer_features COMMAND $<TARGET_FILE:omlx_m5_w2_ninfer_features_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/dflash-execution"
      "${OMLX_M5_METAL_OUTPUT_DIR}"
      "${Python_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(omlx_m5_w2_ninfer_features PROPERTIES LABELS extended)
  endif()

  if(TARGET omlx_m5_gdn_chunk_nax_metallib)
    add_executable(omlx_m5_gdn_chunk_nax_tests tests/gdn_chunk_nax_tests.cpp)
    target_include_directories(omlx_m5_gdn_chunk_nax_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_compile_options(omlx_m5_gdn_chunk_nax_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(omlx_m5_gdn_chunk_nax_tests PRIVATE omlx_m5_core_runtime)
    add_dependencies(omlx_m5_gdn_chunk_nax_tests
      omlx_m5_qwen_forward_resources
      omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_gdn_chunk_nax COMMAND $<TARGET_FILE:omlx_m5_gdn_chunk_nax_tests>
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
      "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_gdn_chunk_nax PROPERTIES LABELS core)
  endif()

  add_executable(omlx_m5_mtp_forward_tests tests/mtp_forward_tests.cpp)
  target_include_directories(omlx_m5_mtp_forward_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_mtp_forward_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_mtp_forward_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_mtp_forward_tests
    omlx_m5_qwen_forward_resources
    omlx_m5_qwen_execution_fixture)
  add_test(NAME omlx_m5_step5_mtp_forward COMMAND $<TARGET_FILE:omlx_m5_mtp_forward_tests>
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
    "${OMLX_M5_METAL_OUTPUT_DIR}"
    "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(omlx_m5_step5_mtp_forward PROPERTIES LABELS core)

  add_executable(omlx_m5_step4_moe_ar_tests tests/step4_moe_ar_tests.cpp)
  target_include_directories(omlx_m5_step4_moe_ar_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_step4_moe_ar_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_step4_moe_ar_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_step4_moe_ar_tests
    omlx_m5_qwen_forward_resources
    omlx_m5_qwen_execution_fixture)
  if(TARGET omlx_m5_moe_nax_metallib)
    add_dependencies(omlx_m5_step4_moe_ar_tests omlx_m5_moe_nax_metallib)
  endif()
  if(TARGET omlx_m5_mxfp4_nax_metallib)
    add_dependencies(omlx_m5_step4_moe_ar_tests omlx_m5_mxfp4_nax_metallib)
  endif()
  if(TARGET omlx_m5_affine_nax_metallib)
    add_dependencies(omlx_m5_step4_moe_ar_tests omlx_m5_affine_nax_metallib)
  endif()
  add_test(NAME omlx_m5_step4_moe_ar COMMAND $<TARGET_FILE:omlx_m5_step4_moe_ar_tests>
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution"
    "${OMLX_M5_METAL_OUTPUT_DIR}"
    "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(omlx_m5_step4_moe_ar PROPERTIES LABELS core)
endif()

# Standalone OpenAI server (`ninfer-metal-serve`), embedded web UI, and serve
# tests now live in the top-level `serve/` product directory (`serve/CMakeLists.txt`).

# Module 1: Route A W4A8 Dense & MoE Metal 4 NAX kernels & standalone verification tests.
if(OMLX_M5_BUILD_NAX_METALLIB AND
   OMLX_M5_MACOS_SDK_VERSION VERSION_GREATER_EQUAL 27.0)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a8_nax.metal")
    omlx_m5_compile_metallib(
      omlx_m5_w4a8_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a8_nax.metal"
      "omlx_m5_w4a8_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_w4a8_nax_metallib)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a8_moe_nax.metal")
    omlx_m5_compile_metallib(
      omlx_m5_w4a8_moe_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a8_moe_nax.metal"
      "omlx_m5_w4a8_moe_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_w4a8_moe_nax_metallib)
  endif()
  if(TARGET omlx_m5_w4a8_nax_metallib AND TARGET omlx_m5_w4a8_moe_nax_metallib)
    add_executable(omlx_m5_w4a8_nax_tests tests/w4a8_nax_tests.cpp)
    target_include_directories(omlx_m5_w4a8_nax_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_compile_options(omlx_m5_w4a8_nax_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(omlx_m5_w4a8_nax_tests PRIVATE omlx_m5_core_runtime)
    add_dependencies(omlx_m5_w4a8_nax_tests
      omlx_m5_qwen_forward_resources
      omlx_m5_w4a8_nax_metallib
      omlx_m5_w4a8_moe_nax_metallib
      omlx_m5_affine_nax_metallib
      omlx_m5_mxfp4_nax_metallib
      omlx_m5_moe_nax_metallib)
    if(TARGET omlx_m5_gdn_chunk_nax_metallib)
      add_dependencies(omlx_m5_w4a8_nax_tests omlx_m5_gdn_chunk_nax_metallib)
    endif()
    add_test(NAME omlx_m5_w4a8_nax COMMAND $<TARGET_FILE:omlx_m5_w4a8_nax_tests>
      "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_w4a8_nax PROPERTIES LABELS core)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a4_nax.metal")
    omlx_m5_compile_metallib(
      omlx_m5_w4a4_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a4_nax.metal"
      "omlx_m5_w4a4_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_w4a4_nax_metallib)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a4_moe_nax.metal")
    omlx_m5_compile_metallib(
      omlx_m5_w4a4_moe_nax_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w4a4_moe_nax.metal"
      "omlx_m5_w4a4_moe_nax.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_w4a4_moe_nax_metallib)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxfp4_w4a8_ab_microbench.metal" AND
     EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxfp4_w4a8_ab_microbench.mm")
    omlx_m5_compile_metallib(
      omlx_m5_mxfp4_w4a8_ab_microbench_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxfp4_w4a8_ab_microbench.metal"
      "omlx_m5_mxfp4_w4a8_ab_microbench.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h")
    add_executable(
      omlx_m5_mxfp4_w4a8_ab_microbench
      tests/mxfp4_w4a8_ab_microbench.mm)
    target_compile_features(omlx_m5_mxfp4_w4a8_ab_microbench PRIVATE cxx_std_20)
    target_compile_options(
      omlx_m5_mxfp4_w4a8_ab_microbench
      PRIVATE
      -Wall
      -Wextra
      -Wpedantic
      -Werror
      "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
    target_link_libraries(
      omlx_m5_mxfp4_w4a8_ab_microbench
      PRIVATE
      "-framework Foundation"
      "-framework Metal")
    add_dependencies(
      omlx_m5_mxfp4_w4a8_ab_microbench
      omlx_m5_mxfp4_w4a8_ab_microbench_metallib)
  endif()
endif()

# Module 4b: Native Dual-ANE Fixed-Chunk Output-Channel-Split Co-Execution Engine
omlx_m5_compile_metallib(
  omlx_m5_ane_pack_unpack_metallib
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ane_pack_unpack.metal"
  "omlx_m5_ane_pack_unpack.metallib"
  "15.0"
  EXTRA_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_ane_pack_unpack_metallib)

target_sources(
  omlx_m5_core_runtime
  PRIVATE
  src/ane/ane_dual_offload.mm)
target_include_directories(
  omlx_m5_core_runtime
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(omlx_m5_ane_dual_offload INTERFACE)
target_include_directories(
  omlx_m5_ane_dual_offload
  INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(
  omlx_m5_ane_dual_offload
  INTERFACE
  omlx_m5_core_runtime)

add_executable(
  omlx_m5_ane_dual_offload_tests
  tests/ane_dual_offload_tests.mm)
target_include_directories(
  omlx_m5_ane_dual_offload_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_features(omlx_m5_ane_dual_offload_tests PRIVATE cxx_std_20)
target_compile_options(
  omlx_m5_ane_dual_offload_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror
  "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(
  omlx_m5_ane_dual_offload_tests
  PRIVATE
  omlx_m5_ane_dual_offload
  omlx_m5_core_runtime)
add_dependencies(
  omlx_m5_ane_dual_offload_tests
  omlx_m5_ane_pack_unpack_metallib
  omlx_m5_qwen_forward_resources)
add_test(
  NAME omlx_m5_ane_dual_offload
  COMMAND
    $<TARGET_FILE:omlx_m5_ane_dual_offload_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}")
set_tests_properties(omlx_m5_ane_dual_offload PROPERTIES LABELS core)

# Module 3: Hybrid 48-GDN + 16-Full-Attn Cross-Chunk Reuse (`GDN-CacheBlend`).
target_sources(
  omlx_m5_core_runtime
  PRIVATE
  src/chunk_blend_cache.cpp)

if(OMLX_M5_BUILD_NAX_METALLIB AND
   OMLX_M5_MACOS_SDK_VERSION VERSION_GREATER_EQUAL 27.0)
  omlx_m5_compile_metallib(
    omlx_m5_cache_blend_metallib
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/cache_blend.metal"
    "omlx_m5_cache_blend.metallib"
    "27.0"
    EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h")
  add_dependencies(omlx_m5_qwen_forward_resources omlx_m5_cache_blend_metallib)

  add_executable(
    omlx_m5_cache_blend_hybrid_tests
    tests/cache_blend_hybrid_tests.cpp)
  target_include_directories(
    omlx_m5_cache_blend_hybrid_tests
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(
    omlx_m5_cache_blend_hybrid_tests
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror)
  target_link_libraries(
    omlx_m5_cache_blend_hybrid_tests
    PRIVATE
    omlx_m5_core_runtime)
  add_dependencies(
    omlx_m5_cache_blend_hybrid_tests
    omlx_m5_cache_blend_metallib
    omlx_m5_gdn_chunk_nax_metallib
    omlx_m5_gdn_layer_metallib
    omlx_m5_attention_affine4_metallib
    omlx_m5_attention_postprocess_metallib)
  add_test(
    NAME omlx_m5_cache_blend_hybrid
    COMMAND
      $<TARGET_FILE:omlx_m5_cache_blend_hybrid_tests>
      "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_cache_blend_hybrid PROPERTIES LABELS core)
endif()

# Module 5 (`omlx_m5_prefill_matrix_bench`) links `omlx_m5_serve_lib` and is built by `serve/CMakeLists.txt`.

# Wave 2: Unified End-to-End All-Modes Prefill Integration Test
if(OMLX_M5_BUILD_NAX_METALLIB AND
   OMLX_M5_MACOS_SDK_VERSION VERSION_GREATER_EQUAL 27.0)
  add_executable(
    omlx_m5_prefill_all_modes_e2e_tests
    tests/prefill_all_modes_e2e_tests.cpp)
  target_include_directories(
    omlx_m5_prefill_all_modes_e2e_tests
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(
    omlx_m5_prefill_all_modes_e2e_tests
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror)
  target_link_libraries(
    omlx_m5_prefill_all_modes_e2e_tests
    PRIVATE
    omlx_m5_core_runtime)
  add_dependencies(
    omlx_m5_prefill_all_modes_e2e_tests
    omlx_m5_qwen_forward_resources)
  add_test(
    NAME omlx_m5_prefill_all_modes_e2e
    COMMAND
      $<TARGET_FILE:omlx_m5_prefill_all_modes_e2e_tests>
      "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_prefill_all_modes_e2e PROPERTIES LABELS core)

  add_executable(
    omlx_m5_m3_mivfp4_tristate_tests
    tests/m3_mivfp4_tristate_tests.cpp)
  target_include_directories(
    omlx_m5_m3_mivfp4_tristate_tests
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(
    omlx_m5_m3_mivfp4_tristate_tests
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror)
  target_link_libraries(
    omlx_m5_m3_mivfp4_tristate_tests
    PRIVATE
    omlx_m5_core_runtime)
  add_dependencies(
    omlx_m5_m3_mivfp4_tristate_tests
    omlx_m5_qwen_forward_resources)
  add_test(
    NAME omlx_m5_m3_mivfp4_tristate
    COMMAND
      $<TARGET_FILE:omlx_m5_m3_mivfp4_tristate_tests>
      "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_m3_mivfp4_tristate PROPERTIES LABELS core)

  # WP3 Global Apple10 <= 16.0 KiB Static TG SRAM & 0-Byte Register-Spill CI Audit Gate (all 15 prefill metallibs)
  if(TARGET omlx_m5_affine_nax_metallib AND
     TARGET omlx_m5_mxfp4_nax_metallib AND
     TARGET omlx_m5_moe_nax_metallib AND
     TARGET omlx_m5_bf16_nax_metallib AND
     TARGET omlx_m5_qwen_vision_metallib AND
     TARGET omlx_m5_w4a8_nax_metallib AND
     TARGET omlx_m5_w4a8_moe_nax_metallib AND
     TARGET omlx_m5_w4a4_nax_metallib AND
     TARGET omlx_m5_w4a4_moe_nax_metallib AND
     TARGET omlx_m5_attention_nax_prefill_metallib AND
     TARGET omlx_m5_attention_affine4_metallib AND
     TARGET omlx_m5_attention_sage2_metallib AND
     TARGET omlx_m5_attention_minference_metallib AND
     TARGET omlx_m5_gdn_chunk_nax_metallib AND
     TARGET omlx_m5_cache_blend_metallib AND
     TARGET omlx_m5_ane_pack_unpack_metallib)
    add_executable(
      omlx_m5_prefill_sram_spill_audit_tests
      tests/prefill_sram_spill_audit_tests.mm)
    target_include_directories(
      omlx_m5_prefill_sram_spill_audit_tests
      PRIVATE
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_compile_features(omlx_m5_prefill_sram_spill_audit_tests PRIVATE cxx_std_20)
    target_compile_options(
      omlx_m5_prefill_sram_spill_audit_tests
      PRIVATE
      -Wall
      -Wextra
      -Wpedantic
      -Werror
      "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
    target_link_libraries(
      omlx_m5_prefill_sram_spill_audit_tests
      PRIVATE
      "-framework Foundation"
      "-framework Metal")
    add_dependencies(
      omlx_m5_prefill_sram_spill_audit_tests
      omlx_m5_affine_nax_metallib
      omlx_m5_mxfp4_nax_metallib
      omlx_m5_moe_nax_metallib
      omlx_m5_bf16_nax_metallib
      omlx_m5_qwen_vision_metallib
      omlx_m5_w4a8_nax_metallib
      omlx_m5_w4a8_moe_nax_metallib
      omlx_m5_w4a4_nax_metallib
      omlx_m5_w4a4_moe_nax_metallib
      omlx_m5_attention_nax_prefill_metallib
      omlx_m5_attention_affine4_metallib
      omlx_m5_attention_sage2_metallib
      omlx_m5_attention_minference_metallib
      omlx_m5_gdn_chunk_nax_metallib
      omlx_m5_cache_blend_metallib
      omlx_m5_ane_pack_unpack_metallib)
    if(TARGET omlx_m5_mivt_moe_decode_metallib AND
       TARGET omlx_m5_mivt_verify_nax_metallib AND
       TARGET omlx_m5_mivt_wxa8_nax_metallib)
      add_dependencies(
        omlx_m5_prefill_sram_spill_audit_tests
        omlx_m5_mivt_moe_decode_metallib
        omlx_m5_mivt_verify_nax_metallib
        omlx_m5_mivt_wxa8_nax_metallib)
    endif()
    add_test(
      NAME omlx_m5_prefill_sram_spill_audit
      COMMAND
        $<TARGET_FILE:omlx_m5_prefill_sram_spill_audit_tests>
        "${OMLX_M5_METAL_OUTPUT_DIR}")
    set_tests_properties(omlx_m5_prefill_sram_spill_audit PROPERTIES LABELS core)
  endif()
endif()

add_executable(
  omlx_m5_universal_capability_tests
  tests/universal_capability_tests.cpp)
target_include_directories(
  omlx_m5_universal_capability_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_universal_capability_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_universal_capability_tests
  PRIVATE
  omlx_m5_core_runtime)
add_dependencies(
  omlx_m5_universal_capability_tests
  omlx_m5_qwen_forward_resources
  mseries_backendd)
add_test(
  NAME omlx_m5_universal_capability
  COMMAND
    $<TARGET_FILE:omlx_m5_universal_capability_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}"
    $<TARGET_FILE:mseries_backendd>)
set_tests_properties(omlx_m5_universal_capability PROPERTIES LABELS core)

# KV acceleration (ActKV-Lite P1 + KVMem P2) pure C++20/Metal 4 unit & runtime tests
add_executable(
  omlx_m5_kv_arch_adapter_tests
  tests/test_kv_arch_adapter.cpp)
target_compile_options(
  omlx_m5_kv_arch_adapter_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_kv_arch_adapter_tests
  PRIVATE
  omlx_m5_runtime)
add_test(
  NAME omlx_m5_kv_arch_adapter
  COMMAND omlx_m5_kv_arch_adapter_tests)
set_tests_properties(omlx_m5_kv_arch_adapter PROPERTIES LABELS core)

add_executable(
  omlx_m5_kv_page_pool_actkv_tests
  tests/test_kv_page_pool_actkv.cpp)
target_include_directories(
  omlx_m5_kv_page_pool_actkv_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(
  omlx_m5_kv_page_pool_actkv_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_kv_page_pool_actkv_tests
  PRIVATE
  omlx_m5_runtime)
add_test(
  NAME omlx_m5_kv_page_pool_actkv
  COMMAND omlx_m5_kv_page_pool_actkv_tests)
set_tests_properties(omlx_m5_kv_page_pool_actkv PROPERTIES LABELS core)

add_executable(
  omlx_m5_nvme_kv_tier_tests
  tests/test_nvme_kv_tier.cpp)
target_include_directories(
  omlx_m5_nvme_kv_tier_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(
  omlx_m5_nvme_kv_tier_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_nvme_kv_tier_tests
  PRIVATE
  omlx_m5_runtime)
add_test(
  NAME omlx_m5_nvme_kv_tier
  COMMAND omlx_m5_nvme_kv_tier_tests)
set_tests_properties(omlx_m5_nvme_kv_tier PROPERTIES LABELS core)

add_executable(
  omlx_m5_kv_accel_runtime_tests
  tests/test_kv_accel_runtime.cpp)
target_include_directories(
  omlx_m5_kv_accel_runtime_tests
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
target_compile_options(
  omlx_m5_kv_accel_runtime_tests
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Werror)
target_link_libraries(
  omlx_m5_kv_accel_runtime_tests
  PRIVATE
  omlx_m5_runtime)
add_dependencies(
  omlx_m5_kv_accel_runtime_tests
  omlx_m5_qwen_forward_resources
  mseries_backendd)
add_test(
  NAME omlx_m5_kv_accel_runtime
  COMMAND
    $<TARGET_FILE:omlx_m5_kv_accel_runtime_tests>
    "${OMLX_M5_METAL_OUTPUT_DIR}"
    $<TARGET_FILE:mseries_backendd>)
set_tests_properties(omlx_m5_kv_accel_runtime PROPERTIES LABELS core)

if(Python_EXECUTABLE)
  add_test(
    NAME omlx_m5_universal_e2e_pipeline
    COMMAND
      ${CMAKE_COMMAND} -E env
      "OMLX_M5_DAEMON_BIN=$<TARGET_FILE:mseries_backendd>"
      ${Python_EXECUTABLE} -m pytest
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_universal_e2e_pipeline.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_capability_repack_planner.py"
      -q)
  set_tests_properties(omlx_m5_universal_e2e_pipeline PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND TARGET omlx_m5_moe_nax_metallib)
  add_executable(omlx_m5_qwen4_primitives tests/qwen4_primitives.mm)
  target_compile_options(omlx_m5_qwen4_primitives PRIVATE -fobjc-arc)
  target_link_libraries(omlx_m5_qwen4_primitives PRIVATE omlx_m5_core_runtime "-framework Foundation" "-framework Metal")
  add_dependencies(omlx_m5_qwen4_primitives omlx_m5_qwen_forward_metallib omlx_m5_moe_nax_metallib omlx_m5_gdn_layer_metallib omlx_m5_w4a8_moe_nax_metallib)
  add_test(NAME omlx_m5_qwen4_primitives COMMAND omlx_m5_qwen4_primitives
    "${omlx_m5_qwen_forward_metallib_PATH}" "${omlx_m5_moe_nax_metallib_PATH}" "${omlx_m5_gdn_layer_metallib_PATH}" "${omlx_m5_w4a8_moe_nax_metallib_PATH}")
  set_tests_properties(omlx_m5_qwen4_primitives PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND TARGET omlx_m5_qwen_forward_resources)
  add_executable(omlx_m5_qwen4_qsa_opt_tests tests/qwen4_qsa_opt_tests.mm)
  target_compile_options(omlx_m5_qwen4_qsa_opt_tests PRIVATE -fobjc-arc)
  target_link_libraries(omlx_m5_qwen4_qsa_opt_tests PRIVATE omlx_m5_core_runtime "-framework Foundation" "-framework Metal")
  add_dependencies(omlx_m5_qwen4_qsa_opt_tests omlx_m5_qwen_forward_resources)
  add_test(NAME omlx_m5_qwen4_qsa_opt COMMAND omlx_m5_qwen4_qsa_opt_tests "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_qwen4_qsa_opt PROPERTIES LABELS core)

  add_executable(omlx_m5_qwen4_select_bench tests/qwen4_select_bench.mm)
  target_include_directories(omlx_m5_qwen4_select_bench PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_qwen4_select_bench PRIVATE -fobjc-arc)
  target_link_libraries(omlx_m5_qwen4_select_bench PRIVATE omlx_m5_core_runtime "-framework Foundation" "-framework Metal")
  add_dependencies(omlx_m5_qwen4_select_bench omlx_m5_qwen_forward_resources)

  add_executable(omlx_m5_prompt_lookup_tests tests/prompt_lookup_tests.cpp)
  target_include_directories(omlx_m5_prompt_lookup_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(omlx_m5_prompt_lookup_tests PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME omlx_m5_prompt_lookup COMMAND omlx_m5_prompt_lookup_tests)
  set_tests_properties(omlx_m5_prompt_lookup PROPERTIES LABELS core)

  add_executable(omlx_m5_qwen4_moe_s4_bench tests/qwen4_moe_s4_bench.cpp)
  target_include_directories(omlx_m5_qwen4_moe_s4_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_link_libraries(omlx_m5_qwen4_moe_s4_bench PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_qwen4_moe_s4_bench omlx_m5_qwen_forward_resources)
  if(TARGET omlx_m5_w4a8_moe_nax_metallib)
    add_dependencies(omlx_m5_qwen4_moe_s4_bench omlx_m5_w4a8_moe_nax_metallib)
  endif()
  if(TARGET omlx_m5_moe_nax_metallib)
    add_dependencies(omlx_m5_qwen4_moe_s4_bench omlx_m5_moe_nax_metallib)
  endif()

  # Standalone Stage 9 Step 9-4b diagnostic metallib & bench (NOT linked into omlx_m5_qwen_forward_resources).
  if(TARGET omlx_m5_moe_nax_metallib)
    omlx_m5_compile_metallib(
      omlx_m5_qwen4_moe_s94b_diag_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_moe_s94b_diag.metal"
      "omlx_m5_qwen4_moe_s94b_diag.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fp4_codec.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    add_executable(omlx_m5_qwen4_moe_s94b_bench tests/qwen4_moe_s94b_bench.cpp)
    target_include_directories(omlx_m5_qwen4_moe_s94b_bench PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_qwen4_moe_s94b_bench PRIVATE omlx_m5_core_runtime)
    add_dependencies(omlx_m5_qwen4_moe_s94b_bench
      omlx_m5_moe_nax_metallib
      omlx_m5_qwen4_moe_s94b_diag_metallib)
  endif()

  # Standalone Stage 9 Step 9-5a diagnostic metallib & bench (NOT linked into omlx_m5_qwen_forward_resources).
  if(TARGET omlx_m5_gdn_layer_metallib)
    omlx_m5_compile_metallib(
      omlx_m5_qwen4_gdn_s95a_diag_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_gdn_s95a_diag.metal"
      "omlx_m5_qwen4_gdn_s95a_diag.metallib"
      "15.0"
      EXTRA_FLAGS
        -Wno-c++17-extensions
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_tree_shared.h")
    add_executable(omlx_m5_qwen4_gdn_s95a_bench tests/qwen4_gdn_s95a_bench.cpp)
    target_include_directories(omlx_m5_qwen4_gdn_s95a_bench PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_qwen4_gdn_s95a_bench PRIVATE omlx_m5_core_runtime)
    add_dependencies(omlx_m5_qwen4_gdn_s95a_bench
      omlx_m5_gdn_layer_metallib
      omlx_m5_qwen4_gdn_s95a_diag_metallib)
  endif()

  # Standalone Stage 9 Step 9-6a diagnostic metallib & bench (NOT linked into omlx_m5_qwen_forward_resources).
  if(TARGET omlx_m5_affine_nax_metallib)
    omlx_m5_compile_metallib(
      omlx_m5_qwen4_lin_s96a_diag_metallib
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qwen4_lin_s96a_diag.metal"
      "omlx_m5_qwen4_lin_s96a_diag.metallib"
      "27.0"
      EXTRA_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common_math.h"
                    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fwht64.h")
    add_executable(omlx_m5_qwen4_lin_s96a_bench tests/qwen4_lin_s96a_bench.cpp)
    target_include_directories(omlx_m5_qwen4_lin_s96a_bench PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_link_libraries(omlx_m5_qwen4_lin_s96a_bench PRIVATE omlx_m5_core_runtime)
    add_dependencies(omlx_m5_qwen4_lin_s96a_bench
      omlx_m5_affine_nax_metallib
      omlx_m5_qwen4_lin_s96a_diag_metallib)
  endif()
endif()

if(BUILD_TESTING AND Python_EXECUTABLE AND TARGET omlx_m5_qwen_forward_resources)
  add_executable(omlx_m5_qwen4_rollback tests/qwen4_rollback.cpp)
  target_link_libraries(omlx_m5_qwen4_rollback PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_qwen4_rollback omlx_m5_qwen_forward_resources omlx_m5_mivfp4_encoder)
  set(_qwen4_fixture "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen4")
  add_test(NAME omlx_m5_qwen4_encoder_fixture
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4_exp.py" "${_qwen4_fixture}")
  set_tests_properties(omlx_m5_qwen4_encoder_fixture PROPERTIES
    FIXTURES_SETUP qwen4_fixture
    LABELS core
    ENVIRONMENT "MIV_METAL_ENCODER_DIR=${OMLX_M5_ENCODER_OUTPUT_DIR};MIV_TEST_METAL_ENCODER_DIR=${OMLX_M5_ENCODER_OUTPUT_DIR}")
  add_test(NAME omlx_m5_qwen4_rollback COMMAND omlx_m5_qwen4_rollback "${_qwen4_fixture}" "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_qwen4_rollback PROPERTIES FIXTURES_REQUIRED qwen4_fixture LABELS core)
  set(_qwen4_tree_fixture "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen4_tree")
  add_test(NAME omlx_m5_qwen4_tree_fixture
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_qwen4_tree_fixture.py" "${_qwen4_tree_fixture}")
  set_tests_properties(omlx_m5_qwen4_tree_fixture PROPERTIES
    FIXTURES_SETUP qwen4_tree_fixture
    LABELS core
    ENVIRONMENT "MIV_METAL_ENCODER_DIR=${OMLX_M5_ENCODER_OUTPUT_DIR};MIV_TEST_METAL_ENCODER_DIR=${OMLX_M5_ENCODER_OUTPUT_DIR}")
  add_executable(omlx_m5_qwen4_tree_tests tests/qwen4_tree_tests.cpp)
  target_include_directories(omlx_m5_qwen4_tree_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_qwen4_tree_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_qwen4_tree_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_qwen4_tree_tests omlx_m5_qwen_forward_resources omlx_m5_mivfp4_encoder)
  add_test(NAME omlx_m5_qwen4_tree_tests COMMAND omlx_m5_qwen4_tree_tests "${_qwen4_tree_fixture}" "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_qwen4_tree_tests PROPERTIES FIXTURES_REQUIRED qwen4_tree_fixture LABELS core)
  add_executable(omlx_m5_qwen4_concurrency_tests tests/qwen4_concurrency_tests.cpp)
  target_include_directories(omlx_m5_qwen4_concurrency_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_qwen4_concurrency_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_qwen4_concurrency_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_qwen4_concurrency_tests omlx_m5_qwen_forward_resources omlx_m5_mivfp4_encoder)
  add_test(NAME omlx_m5_qwen4_concurrency COMMAND omlx_m5_qwen4_concurrency_tests "${_qwen4_fixture}" "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_qwen4_concurrency PROPERTIES FIXTURES_REQUIRED qwen4_fixture LABELS core)
  add_executable(omlx_m5_qwen4_prefill_opt_tests tests/qwen4_prefill_opt_tests.mm)
  target_compile_options(omlx_m5_qwen4_prefill_opt_tests PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_qwen4_prefill_opt_tests PRIVATE omlx_m5_core_runtime "-framework Foundation" "-framework Metal")
  add_dependencies(omlx_m5_qwen4_prefill_opt_tests omlx_m5_qwen_forward_resources omlx_m5_mivfp4_encoder)
  if(TARGET omlx_m5_w4a8_nax_metallib)
    add_dependencies(omlx_m5_qwen4_prefill_opt_tests omlx_m5_w4a8_nax_metallib)
  endif()
  add_test(NAME omlx_m5_qwen4_prefill_opt COMMAND omlx_m5_qwen4_prefill_opt_tests "${_qwen4_fixture}" "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_qwen4_prefill_opt PROPERTIES FIXTURES_REQUIRED qwen4_fixture LABELS core)
  if(TARGET omlx_m5_qwen_execution_fixture)
    add_executable(omlx_m5_decode_feedback_tests tests/decode_feedback_tests.cpp)
    target_include_directories(omlx_m5_decode_feedback_tests PRIVATE ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
    target_compile_options(omlx_m5_decode_feedback_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_libraries(omlx_m5_decode_feedback_tests PRIVATE omlx_m5_runtime)
    add_dependencies(omlx_m5_decode_feedback_tests omlx_m5_qwen_forward_resources
      omlx_m5_mivfp4_encoder omlx_m5_qwen_execution_fixture)
    add_test(NAME omlx_m5_decode_feedback COMMAND $<TARGET_FILE:omlx_m5_decode_feedback_tests>
      "${_qwen4_fixture}" "${OMLX_M5_METAL_OUTPUT_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/fixtures/qwen-execution")
    set_tests_properties(omlx_m5_decode_feedback PROPERTIES FIXTURES_REQUIRED qwen4_fixture LABELS core)
  endif()
endif()

if(BUILD_TESTING AND Python_EXECUTABLE AND TARGET omlx_m5_inspect_materialization)
  add_test(
    NAME omlx_m5_checkpoint_snapshot_contracts
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_checkpoint_snapshot_contracts.py"
      "$<TARGET_FILE:omlx_m5_inspect_materialization>"
  )
  set_tests_properties(omlx_m5_checkpoint_snapshot_contracts PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND Python_EXECUTABLE)
  add_test(
    NAME omlx_m5_host_scheduler_tests
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_host_scheduler_and_adaptive_guard.py"
  )
  set_tests_properties(omlx_m5_host_scheduler_tests PROPERTIES LABELS core)
  if(DEFINED OMLX_M5_ENCODER_OUTPUT_DIR)
    set_tests_properties(
      omlx_m5_host_scheduler_tests
      PROPERTIES ENVIRONMENT "MIV_METAL_ENCODER_DIR=${OMLX_M5_ENCODER_OUTPUT_DIR}"
    )
  endif()
endif()

if(BUILD_TESTING AND TARGET omlx_m5_core_runtime)
  add_executable(omlx_m5_spec_controller_tests tests/spec_controller_tests.cpp)
  target_include_directories(omlx_m5_spec_controller_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_options(omlx_m5_spec_controller_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_spec_controller_tests PRIVATE omlx_m5_core_runtime)
  add_test(NAME omlx_m5_spec_controller COMMAND omlx_m5_spec_controller_tests)
  set_tests_properties(omlx_m5_spec_controller PROPERTIES LABELS core)

  add_executable(omlx_m5_multi_sku_adaptation_tests tests/multi_sku_adaptation_tests.cpp)
  target_include_directories(omlx_m5_multi_sku_adaptation_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_multi_sku_adaptation_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_multi_sku_adaptation_tests PRIVATE omlx_m5_core_runtime)
  add_test(NAME omlx_m5_multi_sku_adaptation COMMAND omlx_m5_multi_sku_adaptation_tests)
  set_tests_properties(omlx_m5_multi_sku_adaptation PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND TARGET omlx_m5_qwen_forward_metallib)
  add_executable(omlx_m5_qwen4_hc_ple_opt_tests tests/qwen4_hc_ple_opt_tests.mm)
  target_include_directories(omlx_m5_qwen4_hc_ple_opt_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_options(omlx_m5_qwen4_hc_ple_opt_tests PRIVATE -fobjc-arc -Wall -Wextra -Werror)
  target_link_libraries(omlx_m5_qwen4_hc_ple_opt_tests PRIVATE omlx_m5_core_runtime "-framework Foundation" "-framework Metal")
  add_dependencies(omlx_m5_qwen4_hc_ple_opt_tests omlx_m5_qwen_forward_metallib)
  add_test(NAME omlx_m5_qwen4_hc_ple_opt COMMAND omlx_m5_qwen4_hc_ple_opt_tests
    "${omlx_m5_qwen_forward_metallib_PATH}")
  set_tests_properties(omlx_m5_qwen4_hc_ple_opt PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND TARGET omlx_m5_core_runtime)
  add_executable(omlx_m5_vision_config_tests tests/vision_config_tests.cpp)
  target_include_directories(omlx_m5_vision_config_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_vision_config_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_vision_config_tests PRIVATE omlx_m5_core_runtime)
  add_test(NAME omlx_m5_vision_config COMMAND omlx_m5_vision_config_tests)
  set_tests_properties(omlx_m5_vision_config PROPERTIES LABELS core)

  add_executable(omlx_m5_vision_preprocess_tests tests/vision_preprocess_tests.mm)
  target_include_directories(omlx_m5_vision_preprocess_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_options(omlx_m5_vision_preprocess_tests PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_vision_preprocess_tests PRIVATE
    omlx_m5_core_runtime
    "-framework CoreFoundation"
    "-framework CoreGraphics"
    "-framework ImageIO"
    "-framework UniformTypeIdentifiers")
  add_test(NAME omlx_m5_vision_preprocess COMMAND omlx_m5_vision_preprocess_tests)
  set_tests_properties(omlx_m5_vision_preprocess PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND TARGET omlx_m5_qwen_vision_metallib)
  add_executable(omlx_m5_qwen_vision_tests tests/qwen_vision_tests.cpp)
  target_include_directories(omlx_m5_qwen_vision_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_qwen_vision_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(omlx_m5_qwen_vision_tests PRIVATE omlx_m5_core_runtime)
  add_dependencies(omlx_m5_qwen_vision_tests omlx_m5_qwen_vision_metallib)
  add_test(NAME omlx_m5_qwen_vision COMMAND omlx_m5_qwen_vision_tests
    "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_qwen_vision PROPERTIES LABELS core)
endif()

if(BUILD_TESTING AND TARGET omlx_m5_qwen_forward_metallib AND
   TARGET omlx_m5_attention_exact_metallib AND TARGET omlx_m5_qwen_vision_metallib)
  add_executable(omlx_m5_vision_mrope_tests
    tests/vision_mrope_tests.mm
    ../serve/src/serve/tokenizer.cpp
    ../serve/src/serve/unicode.cpp
    third_party/utf8proc/utf8proc.c)
  target_include_directories(omlx_m5_vision_mrope_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/serve/src
    ${OMLX_M5_THIRD_PARTY_INCLUDE_DIR})
  target_compile_options(omlx_m5_vision_mrope_tests PRIVATE
    -fobjc-arc -Wall -Wextra -Werror)
  target_link_libraries(omlx_m5_vision_mrope_tests PRIVATE
    omlx_m5_core_runtime
    "-framework Foundation"
    "-framework Metal")
  add_dependencies(omlx_m5_vision_mrope_tests
    omlx_m5_qwen_forward_metallib
    omlx_m5_attention_exact_metallib
    omlx_m5_qwen_vision_metallib)
  add_test(NAME omlx_m5_vision_mrope COMMAND omlx_m5_vision_mrope_tests
    "${OMLX_M5_METAL_OUTPUT_DIR}")
  set_tests_properties(omlx_m5_vision_mrope PROPERTIES LABELS core)
endif()
