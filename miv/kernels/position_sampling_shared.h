#ifndef OMLX_POSITION_SAMPLING_SHARED_H
#define OMLX_POSITION_SAMPLING_SHARED_H

#ifdef __METAL_VERSION__

inline ulong position_mix(ulong v) {
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ul;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBul;
  return v ^ (v >> 31);
}
inline float position_uniform(ulong seed, ulong position, uint token,
                              ulong purpose) {
  ulong bits = position_mix(seed ^ purpose);
  bits = position_mix(bits ^ (position * 0xD1B54A32D192ED03ul));
  bits = position_mix(bits ^ ulong(token));
  return (float(bits >> 41) + 0.5f) * 0x1p-23f;
}
inline float position_gumbel(ulong seed, ulong pos, uint token, ulong purpose) {
  return -metal::log(-metal::log(position_uniform(seed, pos, token, purpose)));
}
inline uint position_is_bad_logit(float v) {
  return uint(metal::isnan(v) || v == INFINITY);
}

#define OMLX_PS_U64 ulong
#define OMLX_PS_U32 uint
#define OMLX_PS_INIT(v)

#else // !__METAL_VERSION__

#include <cstdint>

namespace omlx::m5 {
#define OMLX_PS_U64 std::uint64_t
#define OMLX_PS_U32 std::uint32_t
#define OMLX_PS_INIT(v) = (v)

#endif // __METAL_VERSION__

struct SelectorPositionKey {
  OMLX_PS_U64 seed OMLX_PS_INIT(0);
  OMLX_PS_U64 position OMLX_PS_INIT(0);
  OMLX_PS_U64 purpose OMLX_PS_INIT(0);
  OMLX_PS_U32 sample_top_k OMLX_PS_INIT(0);
  float top_p OMLX_PS_INIT(1.0F);
  float min_p OMLX_PS_INIT(0.0F);
  OMLX_PS_U32 pad OMLX_PS_INIT(0);
};
static_assert(sizeof(SelectorPositionKey) == 40,
              "SelectorPositionKey must be 40 bytes");

#undef OMLX_PS_U64
#undef OMLX_PS_U32
#undef OMLX_PS_INIT

#ifndef __METAL_VERSION__
} // namespace omlx::m5
#endif

#endif // OMLX_POSITION_SAMPLING_SHARED_H
