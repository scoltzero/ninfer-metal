#include "vision_preprocess.h"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#import <Accelerate/Accelerate.h>
#import <CommonCrypto/CommonDigest.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace omlx::m5 {
namespace {

constexpr std::size_t kMaxEncodedImageBytes = 20ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxRawImageDimension = 16384ULL;
constexpr std::uint64_t kMaxRawImagePixels = 64ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kThumbnailThresholdPixels = 16ULL * 1024ULL * 1024ULL;
constexpr std::size_t kThumbnailTargetMaxDim = 4096ULL;

[[nodiscard]] inline std::uint16_t float_to_bf16(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
  }
  const std::uint32_t lsb = (bits >> 16) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16);
}

template <typename T>
struct CFScopedRef {
  T ref = nullptr;
  CFScopedRef() = default;
  explicit CFScopedRef(T r) noexcept : ref(r) {}
  ~CFScopedRef() {
    if (ref != nullptr) {
      CFRelease(ref);
    }
  }
  CFScopedRef(const CFScopedRef &) = delete;
  CFScopedRef &operator=(const CFScopedRef &) = delete;
};

struct ImageHeaderInfo {
  int orientation = 1;
  std::size_t raw_w = 0;
  std::size_t raw_h = 0;
};

ImageHeaderInfo inspect_image_header(CGImageSourceRef source) noexcept {
  ImageHeaderInfo info;
  CFScopedRef<CFDictionaryRef> props(
      CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr));
  if (props.ref == nullptr) {
    return info;
  }
  if (const void *val =
          CFDictionaryGetValue(props.ref, kCGImagePropertyOrientation);
      val != nullptr && CFGetTypeID(val) == CFNumberGetTypeID()) {
    int ori = 1;
    if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberIntType, &ori) &&
        ori >= 1 && ori <= 8) {
      info.orientation = ori;
    }
  }
  auto read_dim = [&](CFStringRef key) -> std::size_t {
    const void *val = CFDictionaryGetValue(props.ref, key);
    if (val == nullptr || CFGetTypeID(val) != CFNumberGetTypeID()) {
      return 0;
    }
    std::int64_t v = 0;
    if (!CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type,
                          &v) ||
        v <= 0) {
      return 0;
    }
    return static_cast<std::size_t>(v);
  };
  info.raw_w = read_dim(kCGImagePropertyPixelWidth);
  info.raw_h = read_dim(kCGImagePropertyPixelHeight);
  return info;
}

CGAffineTransform exif_transform(int orientation, size_t width,
                                 size_t height) noexcept {
  const CGFloat w = static_cast<CGFloat>(width);
  const CGFloat h = static_cast<CGFloat>(height);
  CGAffineTransform t = CGAffineTransformIdentity;
  switch (orientation) {
    case 2:
      t = CGAffineTransformMakeTranslation(w, 0);
      t = CGAffineTransformScale(t, -1, 1);
      break;
    case 3:
      t = CGAffineTransformMakeTranslation(w, h);
      t = CGAffineTransformRotate(t, M_PI);
      break;
    case 4:
      t = CGAffineTransformMakeTranslation(0, h);
      t = CGAffineTransformScale(t, 1, -1);
      break;
    case 5:
      t = CGAffineTransformMakeTranslation(h, 0);
      t = CGAffineTransformRotate(t, M_PI_2);
      t = CGAffineTransformScale(t, -1, 1);
      t = CGAffineTransformTranslate(t, -h, 0);
      t = CGAffineTransformScale(t, 1, -1);
      break;
    case 6:
      t = CGAffineTransformMakeTranslation(0, w);
      t = CGAffineTransformRotate(t, -M_PI_2);
      break;
    case 7:
      t = CGAffineTransformMakeTranslation(h, 0);
      t = CGAffineTransformRotate(t, M_PI_2);
      t = CGAffineTransformScale(t, 1, -1);
      t = CGAffineTransformTranslate(t, 0, -w);
      break;
    case 8:
      t = CGAffineTransformMakeTranslation(h, 0);
      t = CGAffineTransformRotate(t, M_PI_2);
      break;
    default:
      break;
  }
  return t;
}

}  // namespace

std::vector<std::byte> decode_base64_image_data(std::string_view input) {
  // Strip optional `data:image/...;base64,` prefix.
  if (input.starts_with("data:")) {
    const auto comma = input.find(',');
    if (comma == std::string_view::npos) {
      throw std::invalid_argument("invalid data URI image payload");
    }
    const auto header = input.substr(0, comma);
    if (header.find(";base64") == std::string_view::npos) {
      throw std::invalid_argument("data URI image must use base64 encoding");
    }
    input = input.substr(comma + 1);
  }

  static constexpr auto kDecodeTable = []() {
    std::array<std::int8_t, 256> tbl{};
    tbl.fill(-1);
    for (int i = 0; i < 26; ++i) {
      tbl[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
      tbl[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
    }
    for (int i = 0; i < 10; ++i) {
      tbl[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
    }
    tbl[static_cast<std::size_t>('+')] = 62;
    tbl[static_cast<std::size_t>('/')] = 63;
    tbl[static_cast<std::size_t>('-')] = 62;  // URL-safe tolerance
    tbl[static_cast<std::size_t>('_')] = 63;
    return tbl;
  }();

  const std::size_t max_b64_len =
      ((kMaxEncodedImageBytes + 2ULL) / 3ULL) * 4ULL + 4096ULL;
  if (input.size() > max_b64_len) {
    throw std::invalid_argument("base64 image payload exceeds 20 MiB limit");
  }

  std::vector<std::byte> out;
  out.reserve(std::min<std::size_t>((input.size() * 3U) / 4U,
                                    kMaxEncodedImageBytes));
  std::uint32_t val = 0;
  int valb = -8;
  bool seen_pad = false;
  for (unsigned char ch : input) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      continue;
    }
    if (ch == '=') {
      seen_pad = true;
      continue;
    }
    if (seen_pad) {
      throw std::invalid_argument("unexpected character after base64 padding");
    }
    const std::int8_t d = kDecodeTable[ch];
    if (d < 0) {
      throw std::invalid_argument("invalid base64 character in image payload");
    }
    val = (val << 6) | static_cast<std::uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      if (out.size() >= kMaxEncodedImageBytes) {
        throw std::invalid_argument("decoded image payload exceeds 20 MiB limit");
      }
      out.push_back(static_cast<std::byte>((val >> valb) & 0xFFU));
      valb -= 8;
    }
  }
  if (out.empty()) {
    throw std::invalid_argument("empty decoded image payload");
  }
  return out;
}

ResizedImageDims qwen_vl_smart_resize(std::int32_t height, std::int32_t width,
                                      std::int32_t factor,
                                      std::int64_t min_pixels,
                                      std::int64_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0 || min_pixels <= 0 ||
      max_pixels < min_pixels) {
    throw std::invalid_argument("qwen_vl_smart_resize: invalid parameters");
  }
  const double max_dim = static_cast<double>(std::max(height, width));
  const double min_dim = static_cast<double>(std::min(height, width));
  if (max_dim / min_dim > 200.0) {
    throw std::invalid_argument(
        "qwen_vl_smart_resize: image aspect ratio exceeds 200:1 limit");
  }
  const double f = static_cast<double>(factor);
  std::int64_t h_bar =
      static_cast<std::int64_t>(std::llround(static_cast<double>(height) / f)) *
      factor;
  std::int64_t w_bar =
      static_cast<std::int64_t>(std::llround(static_cast<double>(width) / f)) *
      factor;
  h_bar = std::max<std::int64_t>(h_bar, factor);
  w_bar = std::max<std::int64_t>(w_bar, factor);

  if (h_bar * w_bar > max_pixels) {
    const double beta =
        std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                  static_cast<double>(max_pixels));
    h_bar = std::max<std::int64_t>(
        factor,
        static_cast<std::int64_t>(
            std::floor(static_cast<double>(height) / beta / f)) *
            factor);
    w_bar = std::max<std::int64_t>(
        factor,
        static_cast<std::int64_t>(
            std::floor(static_cast<double>(width) / beta / f)) *
            factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(
        static_cast<double>(min_pixels) /
        (static_cast<double>(height) * static_cast<double>(width)));
    h_bar =
        static_cast<std::int64_t>(
            std::ceil(static_cast<double>(height) * beta / f)) *
        factor;
    w_bar =
        static_cast<std::int64_t>(
            std::ceil(static_cast<double>(width) * beta / f)) *
        factor;
  }

  if (h_bar > std::numeric_limits<std::int32_t>::max() ||
      w_bar > std::numeric_limits<std::int32_t>::max()) {
    throw std::overflow_error("qwen_vl_smart_resize: resized dimension overflow");
  }
  return ResizedImageDims{
      .height = static_cast<std::int32_t>(h_bar),
      .width = static_cast<std::int32_t>(w_bar),
  };
}

PreprocessedVisionImage preprocess_vision_image(
    std::span<const std::byte> encoded_bytes, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override) {
  if (encoded_bytes.empty()) {
    throw std::invalid_argument("preprocess_vision_image: empty image bytes");
  }
  if (encoded_bytes.size() > kMaxEncodedImageBytes) {
    throw std::invalid_argument(
        "preprocess_vision_image: encoded image exceeds 20 MiB limit");
  }
  if (!cfg.enabled || cfg.patch_size <= 0 || cfg.temporal_patch_size <= 0 ||
      cfg.spatial_merge_size <= 0 || cfg.in_channels != 3) {
    throw std::invalid_argument(
        "preprocess_vision_image: invalid QwenVisionConfig");
  }

  PreprocessedVisionImage out;
  CC_SHA256(encoded_bytes.data(), static_cast<CC_LONG>(encoded_bytes.size()),
            out.sha256.data());

  CFScopedRef<CFDataRef> cf_data(CFDataCreateWithBytesNoCopy(
      kCFAllocatorDefault,
      reinterpret_cast<const UInt8 *>(encoded_bytes.data()),
      static_cast<CFIndex>(encoded_bytes.size()), kCFAllocatorNull));
  if (cf_data.ref == nullptr) {
    throw std::runtime_error("failed to wrap encoded image bytes in CFData");
  }
  CFScopedRef<CGImageSourceRef> source(
      CGImageSourceCreateWithData(cf_data.ref, nullptr));
  if (source.ref == nullptr || CGImageSourceGetCount(source.ref) == 0) {
    throw std::invalid_argument(
        "unsupported or corrupted image data in multimodal request");
  }

  const ImageHeaderInfo header = inspect_image_header(source.ref);
  auto validate_image_dims = [](size_t w, size_t h) {
    if (w == 0 || h == 0 || w > kMaxRawImageDimension ||
        h > kMaxRawImageDimension ||
        static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) >
            kMaxRawImagePixels) {
      throw std::invalid_argument("image dimensions out of supported range");
    }
  };

  const std::int64_t effective_max_pixels = std::clamp<std::int64_t>(
      max_pixels_override > 0 ? max_pixels_override : cfg.max_pixels,
      cfg.min_pixels, 16777216LL);
  std::optional<ResizedImageDims> planned_dst_dims;
  bool use_thumbnail_decode = false;
  std::size_t thumbnail_max_px = kThumbnailTargetMaxDim;
  if (header.raw_w > 0 && header.raw_h > 0) {
    validate_image_dims(header.raw_w, header.raw_h);
    const bool hdr_swap = (header.orientation >= 5 && header.orientation <= 8);
    const size_t hdr_src_w = hdr_swap ? header.raw_h : header.raw_w;
    const size_t hdr_src_h = hdr_swap ? header.raw_w : header.raw_h;
    planned_dst_dims = qwen_vl_smart_resize(
        static_cast<std::int32_t>(hdr_src_h),
        static_cast<std::int32_t>(hdr_src_w), cfg.resize_factor(),
        cfg.min_pixels, effective_max_pixels);
    const std::uint64_t hdr_pixels =
        static_cast<std::uint64_t>(header.raw_w) *
        static_cast<std::uint64_t>(header.raw_h);
    if (hdr_pixels > kThumbnailThresholdPixels) {
      use_thumbnail_decode = true;
      thumbnail_max_px = std::max<std::size_t>(
          kThumbnailTargetMaxDim,
          static_cast<std::size_t>(
              std::max(planned_dst_dims->width, planned_dst_dims->height)));
    }
  }

  CFScopedRef<CGImageRef> image;
  int orientation = header.orientation;
  if (use_thumbnail_decode) {
    const int max_px_int = static_cast<int>(
        std::min<std::size_t>(thumbnail_max_px, kMaxRawImageDimension));
    CFScopedRef<CFNumberRef> max_px_num(
        CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &max_px_int));
    const void *keys[] = {kCGImageSourceCreateThumbnailFromImageAlways,
                          kCGImageSourceCreateThumbnailWithTransform,
                          kCGImageSourceShouldCacheImmediately,
                          kCGImageSourceThumbnailMaxPixelSize};
    const void *vals[] = {kCFBooleanTrue, kCFBooleanTrue, kCFBooleanTrue,
                          max_px_num.ref};
    CFScopedRef<CFDictionaryRef> thumb_opts(CFDictionaryCreate(
        kCFAllocatorDefault, keys, vals, 4, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks));
    image.ref = CGImageSourceCreateThumbnailAtIndex(source.ref, 0, thumb_opts.ref);
    orientation = 1; // Transform was already applied by ImageIO thumbnailing.
  } else {
    image.ref = CGImageSourceCreateImageAtIndex(source.ref, 0, nullptr);
  }
  if (image.ref == nullptr) {
    throw std::invalid_argument("failed to decode image frame");
  }

  const size_t raw_w = CGImageGetWidth(image.ref);
  const size_t raw_h = CGImageGetHeight(image.ref);
  validate_image_dims(raw_w, raw_h);
  const bool swap_wh = (orientation >= 5 && orientation <= 8);
  const size_t src_w = swap_wh ? raw_h : raw_w;
  const size_t src_h = swap_wh ? raw_w : raw_h;

  std::vector<std::uint8_t> src_rgba(src_w * src_h * 4U, 255U);
  CFScopedRef<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
  if (srgb.ref == nullptr) {
    throw std::runtime_error("failed to allocate sRGB CGColorSpace");
  }
  {
    CFScopedRef<CGContextRef> ctx(CGBitmapContextCreate(
        src_rgba.data(), src_w, src_h, 8, src_w * 4U, srgb.ref,
        static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
            static_cast<uint32_t>(kCGBitmapByteOrder32Big)));
    if (ctx.ref == nullptr) {
      throw std::runtime_error("failed to create CGBitmapContext for image decode");
    }
    CGContextSetRGBFillColor(ctx.ref, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(
        ctx.ref, CGRectMake(0, 0, static_cast<CGFloat>(src_w),
                            static_cast<CGFloat>(src_h)));
    if (orientation == 1) {
      CGContextDrawImage(
          ctx.ref, CGRectMake(0, 0, static_cast<CGFloat>(raw_w),
                              static_cast<CGFloat>(raw_h)),
          image.ref);
    } else if (orientation == 6) {
      CGContextTranslateCTM(ctx.ref, 0, static_cast<CGFloat>(src_h));
      CGContextRotateCTM(ctx.ref, -M_PI_2);
      CGContextDrawImage(ctx.ref, CGRectMake(0, 0, static_cast<CGFloat>(raw_w),
                                             static_cast<CGFloat>(raw_h)),
                         image.ref);
    } else if (orientation == 8) {
      CGContextTranslateCTM(ctx.ref, static_cast<CGFloat>(src_w), 0);
      CGContextRotateCTM(ctx.ref, M_PI_2);
      CGContextDrawImage(ctx.ref, CGRectMake(0, 0, static_cast<CGFloat>(raw_w),
                                             static_cast<CGFloat>(raw_h)),
                         image.ref);
    } else if (orientation == 3) {
      CGContextTranslateCTM(ctx.ref, static_cast<CGFloat>(src_w),
                            static_cast<CGFloat>(src_h));
      CGContextRotateCTM(ctx.ref, M_PI);
      CGContextDrawImage(ctx.ref, CGRectMake(0, 0, static_cast<CGFloat>(raw_w),
                                             static_cast<CGFloat>(raw_h)),
                         image.ref);
    } else {
      CGContextConcatCTM(ctx.ref, exif_transform(orientation, raw_w, raw_h));
      CGContextDrawImage(ctx.ref, CGRectMake(0, 0, static_cast<CGFloat>(raw_w),
                                             static_cast<CGFloat>(raw_h)),
                         image.ref);
    }
  }

  const ResizedImageDims dst_dims =
      planned_dst_dims.has_value()
          ? *planned_dst_dims
          : qwen_vl_smart_resize(static_cast<std::int32_t>(src_h),
                                 static_cast<std::int32_t>(src_w),
                                 cfg.resize_factor(), cfg.min_pixels,
                                 effective_max_pixels);

  const std::size_t dst_w = static_cast<std::size_t>(dst_dims.width);
  const std::size_t dst_h = static_cast<std::size_t>(dst_dims.height);
  std::vector<std::uint8_t> dst_rgba(dst_w * dst_h * 4U);

  if (dst_w == src_w && dst_h == src_h) {
    dst_rgba = std::move(src_rgba);
  } else {
    vImage_Buffer v_src{
        .data = src_rgba.data(),
        .height = static_cast<vImagePixelCount>(src_h),
        .width = static_cast<vImagePixelCount>(src_w),
        .rowBytes = src_w * 4U,
    };
    vImage_Buffer v_dst{
        .data = dst_rgba.data(),
        .height = static_cast<vImagePixelCount>(dst_h),
        .width = static_cast<vImagePixelCount>(dst_w),
        .rowBytes = dst_w * 4U,
    };
    const vImage_Error err = vImageScale_ARGB8888(
        &v_src, &v_dst, nullptr, kvImageHighQualityResampling);
    if (err != kvImageNoError) {
      throw std::runtime_error("vImageScale_ARGB8888 failed: " +
                               std::to_string(err));
    }
  }

  const std::int32_t P = cfg.patch_size;
  const std::int32_t Tp = cfg.temporal_patch_size;
  const std::int32_t M = cfg.spatial_merge_size;
  out.grid_t = 1;
  out.grid_h = dst_dims.height / P;
  out.grid_w = dst_dims.width / P;

  const std::int32_t mh = out.grid_h / M;
  const std::int32_t mw = out.grid_w / M;
  const std::size_t patch_dim = static_cast<std::size_t>(cfg.patch_dim());
  const std::size_t n_patches = out.num_patches();
  out.patches_bf16.resize(n_patches * patch_dim);

  // Precompute normalized BF16 LUT for each channel and byte [0..255].
  std::array<std::array<std::uint16_t, 256>, 3> lut{};
  constexpr float kInv255 = 1.0F / 255.0F;
  for (int c = 0; c < 3; ++c) {
    const float inv_std = 1.0F / cfg.image_std[static_cast<std::size_t>(c)];
    const float mean = cfg.image_mean[static_cast<std::size_t>(c)];
    for (int v = 0; v < 256; ++v) {
      const float norm = (static_cast<float>(v) * kInv255 - mean) * inv_std;
      lut[static_cast<std::size_t>(c)][static_cast<std::size_t>(v)] =
          float_to_bf16(norm);
    }
  }

  // Pack in exact Qwen-VL patch order:
  // (grid_t=1, mh, mw, M_h, M_w, C=3, Tp=2, P_h=16, P_w=16)
  std::size_t patch_idx = 0;
  for (std::int32_t by = 0; by < mh; ++by) {
    for (std::int32_t bx = 0; bx < mw; ++bx) {
      for (std::int32_t my = 0; my < M; ++my) {
        for (std::int32_t mx = 0; mx < M; ++mx) {
          const std::int32_t y0 = (by * M + my) * P;
          const std::int32_t x0 = (bx * M + mx) * P;
          std::uint16_t *dst_patch =
              out.patches_bf16.data() + patch_idx * patch_dim;
          for (int c = 0; c < 3; ++c) {
            const auto &c_lut = lut[static_cast<std::size_t>(c)];
            for (std::int32_t tp = 0; tp < Tp; ++tp) {
              std::uint16_t *dst_slice =
                  dst_patch +
                  (static_cast<std::size_t>(c) * Tp + tp) * P * P;
              if (tp == 0) {
                for (std::int32_t py = 0; py < P; ++py) {
                  const std::uint8_t *row_ptr =
                      dst_rgba.data() +
                      (static_cast<std::size_t>(y0 + py) * dst_w +
                       static_cast<std::size_t>(x0)) *
                          4U;
                  for (std::int32_t px = 0; px < P; ++px) {
                    dst_slice[static_cast<std::size_t>(py) * P + px] =
                        c_lut[row_ptr[static_cast<std::size_t>(px) * 4U + c]];
                  }
                }
              } else {
                // Static single-frame images duplicate frame 0 across Tp > 1.
                const std::uint16_t *src_slice =
                    dst_patch + static_cast<std::size_t>(c) * Tp * P * P;
                std::memcpy(dst_slice, src_slice,
                            static_cast<std::size_t>(P) * P *
                                sizeof(std::uint16_t));
              }
            }
          }
          ++patch_idx;
        }
      }
    }
  }

  return out;
}

PreprocessedVisionImage preprocess_vision_image_base64(
    std::string_view b64_or_data_uri, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override) {
  const auto bytes = decode_base64_image_data(b64_or_data_uri);
  return preprocess_vision_image(bytes, cfg, max_pixels_override);
}

std::array<std::uint8_t, 32>
sha256_bytes(std::span<const std::byte> data) noexcept {
  std::array<std::uint8_t, 32> digest{};
  CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest.data());
  return digest;
}

PreprocessedVisionImage inspect_vision_image_header_only(
    std::span<const std::byte> encoded_bytes, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override) {
  if (encoded_bytes.empty()) {
    throw std::invalid_argument(
        "inspect_vision_image_header_only: empty image bytes");
  }
  if (encoded_bytes.size() > kMaxEncodedImageBytes) {
    throw std::invalid_argument(
        "inspect_vision_image_header_only: encoded image exceeds 20 MiB limit");
  }
  if (!cfg.enabled || cfg.patch_size <= 0 || cfg.temporal_patch_size <= 0 ||
      cfg.spatial_merge_size <= 0 || cfg.in_channels != 3) {
    throw std::invalid_argument(
        "inspect_vision_image_header_only: invalid QwenVisionConfig");
  }

  PreprocessedVisionImage out;
  CC_SHA256(encoded_bytes.data(), static_cast<CC_LONG>(encoded_bytes.size()),
            out.sha256.data());

  CFScopedRef<CFDataRef> cf_data(CFDataCreateWithBytesNoCopy(
      kCFAllocatorDefault,
      reinterpret_cast<const UInt8 *>(encoded_bytes.data()),
      static_cast<CFIndex>(encoded_bytes.size()), kCFAllocatorNull));
  if (cf_data.ref == nullptr) {
    throw std::runtime_error("failed to wrap encoded image bytes in CFData");
  }
  CFScopedRef<CGImageSourceRef> source(
      CGImageSourceCreateWithData(cf_data.ref, nullptr));
  if (source.ref == nullptr || CGImageSourceGetCount(source.ref) == 0) {
    throw std::invalid_argument(
        "unsupported or corrupted image data in multimodal request");
  }

  const ImageHeaderInfo header = inspect_image_header(source.ref);
  if (header.raw_w == 0 || header.raw_h == 0) {
    out = preprocess_vision_image(encoded_bytes, cfg, max_pixels_override);
    out.patches_bf16.clear();
    out.patches_bf16.shrink_to_fit();
    return out;
  }

  if (header.raw_w > kMaxRawImageDimension ||
      header.raw_h > kMaxRawImageDimension ||
      static_cast<std::uint64_t>(header.raw_w) *
              static_cast<std::uint64_t>(header.raw_h) >
          kMaxRawImagePixels) {
    throw std::invalid_argument("image dimensions out of supported range");
  }

  const std::int64_t effective_max_pixels = std::clamp<std::int64_t>(
      max_pixels_override > 0 ? max_pixels_override : cfg.max_pixels,
      cfg.min_pixels, 16777216LL);
  const bool hdr_swap = (header.orientation >= 5 && header.orientation <= 8);
  const size_t hdr_src_w = hdr_swap ? header.raw_h : header.raw_w;
  const size_t hdr_src_h = hdr_swap ? header.raw_w : header.raw_h;
  const ResizedImageDims dst_dims = qwen_vl_smart_resize(
      static_cast<std::int32_t>(hdr_src_h),
      static_cast<std::int32_t>(hdr_src_w), cfg.resize_factor(), cfg.min_pixels,
      effective_max_pixels);
  out.grid_t = 1;
  out.grid_h = dst_dims.height / cfg.patch_size;
  out.grid_w = dst_dims.width / cfg.patch_size;
  return out;
}

PreprocessedVisionImage inspect_vision_image_header_only_base64(
    std::string_view b64_or_data_uri, const QwenVisionConfig &cfg,
    std::int64_t max_pixels_override) {
  const auto bytes = decode_base64_image_data(b64_or_data_uri);
  return inspect_vision_image_header_only(bytes, cfg, max_pixels_override);
}

}  // namespace omlx::m5
