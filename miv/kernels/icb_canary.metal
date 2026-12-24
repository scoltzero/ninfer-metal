#include <metal_stdlib>

using namespace metal;

struct IcbCanaryParameters {
  uint addend;
  uint multiplier;
  uint xor_mask;
  uint element_count;
};

kernel void omlx_m5_icb_stage_a(
    device const uint *source [[buffer(0)]],
    device uint *middle [[buffer(1)]],
    constant IcbCanaryParameters &parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  if (index < parameters.element_count) {
    middle[index] = source[index] + parameters.addend;
  }
}

kernel void omlx_m5_icb_stage_b(
    device const uint *middle [[buffer(0)]],
    device uint *output [[buffer(1)]],
    constant IcbCanaryParameters &parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  if (index < parameters.element_count) {
    output[index] =
        (middle[index] * parameters.multiplier) ^ parameters.xor_mask;
  }
}

struct IcbBenchParams {
  float scale;
  float bias;
  uint element_count;
  uint iters;
  uint mask;
  uint pad0;
};

kernel void omlx_m5_icb_bench_float4_one(
    device const float4 *in [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant IcbBenchParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < p.element_count) {
    out[gid] = in[gid] * p.scale + p.bias;
  }
}

kernel void omlx_m5_icb_bench_float4_loop(
    device const float4 *in [[buffer(0)]],
    device float4 *out [[buffer(1)]],
    constant IcbBenchParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < p.element_count) {
    float4 v = in[gid];
    const uint m = p.mask;
    for (uint i = 0u; i < p.iters; ++i) {
      const float4 tap = in[(gid + i) & m];
      v = v * p.scale + tap * p.bias;
    }
    out[gid] = v;
  }
}
