// One decode row. Each selected expert keeps its native packed row stride.
template <uint Bits, uint Group>
inline float qwen4_affine_dot(device const bfloat *x, device const uchar *codes,
                              device const bfloat *scales,
                              device const bfloat *biases, ulong row,
                              uint width, uint lane) {
  const uint groups = width / Group;
  device const uchar *w = codes + row * (width * Bits / 8);
  float acc = 0;
  for (uint g = 0; g < groups; ++g) {
    float xs = 0, dot = 0;
    for (uint d = lane; d < Group; d += 32) {
      uint col = g * Group + d;
      uint c = Bits == 8 ? w[col] : (uint(w[col / 2]) >> ((col & 1) * 4)) & 15;
      float v = float(x[col]);
      xs += v;
      dot = fma(v, float(c), dot);
    }
    acc += dot * float(scales[row * groups + g]) +
           xs * float(biases[row * groups + g]);
  }
  return simd_sum(acc);
}

kernel void qwen4_moe11_router(
    device const bfloat *x, device const bfloat *router, device const uchar *gc,
    device const bfloat *gs, device const bfloat *gb, device uint *ids,
    device bfloat *scores, device bfloat *shared_gate,
    constant ForwardRouterParams &p, uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint width = 2560;
  threadgroup bfloat logits[512];
  for (uint e = sg; e < 512; e += 8) {
    float dot = 0;
    for (uint j = lane; j < width; j += 32)
      dot = fma(float(x[j]), float(router[e * width + j]), dot);
    dot = simd_sum(dot);
    if (!lane)
      logits[e] = bfloat(dot);
  }
  if (sg == 0) {
    float val = qwen4_affine_dot<8, 64>(x, gc, gs, gb, 0, width, lane);
    if (!lane)
      shared_gate[0] = bfloat(val);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0)
    qwen4_route_row(logits, ids, scores, p, lane, 0);
}

kernel void qwen4_moe11_swiglu(
    device const bfloat *x, device const uint *ids, device const uchar *gc,
    device const bfloat *gs, device const bfloat *gb, device const uchar *uc,
    device const bfloat *us, device const bfloat *ub, device const uchar *sgc,
    device const bfloat *sgs, device const bfloat *sgb, device const uchar *suc,
    device const bfloat *sus, device const bfloat *sub, device bfloat *mid,
    device bfloat *shared_mid, uint lane [[thread_index_in_simdgroup]],
    uint3 g [[threadgroup_position_in_grid]]) {
  constexpr uint width = 2560, f = 640;
  uint slot = g.y / f, row = g.y % f;
  float gate, up;
  if (slot < 10) {
    ulong r = ulong(ids[slot]) * f + row;
    gate = qwen4_affine_dot<4, 64>(x, gc, gs, gb, r, width, lane);
    up = qwen4_affine_dot<4, 64>(x, uc, us, ub, r, width, lane);
  } else {
    gate = qwen4_affine_dot<8, 128>(x, sgc, sgs, sgb, row, width, lane);
    up = qwen4_affine_dot<8, 128>(x, suc, sus, sub, row, width, lane);
  }
  if (!lane) {
    float v = float(bfloat(gate));
    bfloat product =
        bfloat(float(bfloat(v / (1.f + exp(-v)))) * float(bfloat(up)));
    if (slot < 10)
      mid[slot * f + row] = product;
    else
      shared_mid[row] = product;
  }
}

kernel void
qwen4_moe11_down(device const bfloat *mid, device const bfloat *shared_mid,
                 device const uint *ids, device const bfloat *scores,
                 device const bfloat *shared_gate, device const uchar *dc,
                 device const bfloat *ds, device const bfloat *db,
                 device const uchar *sc, device const bfloat *ss,
                 device const bfloat *sb, device bfloat *out,
                 uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint3 g [[threadgroup_position_in_grid]]) {
  constexpr uint h = 2560, f = 640;
  threadgroup bfloat partial[11];
  for (uint slot = sg; slot < 11; slot += 8) {
    float value =
        slot == 10
            ? qwen4_affine_dot<8, 128>(shared_mid, sc, ss, sb, g.y, f, lane)
            : qwen4_affine_dot<4, 64>(mid + slot * f, dc, ds, db,
                                      ulong(ids[slot]) * h + g.y, f, lane);
    if (!lane) {
      float w = slot == 10
                    ? float(bfloat(1.f / (1.f + exp(-float(*shared_gate)))))
                    : float(scores[slot]);
      partial[slot] = bfloat(float(bfloat(value)) * w);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane && !sg) {
    float sum = 0;
    for (uint i = 0; i < 10; ++i)
      sum += float(partial[i]);
    out[g.y] = bfloat(float(bfloat(sum)) + float(partial[10]));
  }
}
