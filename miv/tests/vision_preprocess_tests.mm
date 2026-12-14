#include "vision_preprocess.h"

#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void expect(bool cond, const char *msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

float bf16_to_f32(std::uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

std::vector<std::byte> make_test_image(std::size_t width, std::size_t height,
                                       CFStringRef uti,
                                       int exif_orientation = 1) {
  std::vector<std::uint8_t> rgba(width * height * 4U);
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const std::size_t idx = (y * width + x) * 4U;
      // Distinct spatial gradient + color channels to validate orientation & layout.
      rgba[idx + 0] = static_cast<std::uint8_t>((x * 255U) / std::max<std::size_t>(width - 1, 1));
      rgba[idx + 1] = static_cast<std::uint8_t>((y * 255U) / std::max<std::size_t>(height - 1, 1));
      rgba[idx + 2] = 64U;
      rgba[idx + 3] = 255U;
    }
  }
  CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  CGContextRef ctx = CGBitmapContextCreate(
      rgba.data(), width, height, 8, width * 4U, srgb,
      static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
          static_cast<uint32_t>(kCGBitmapByteOrder32Big));
  CGImageRef img = CGBitmapContextCreateImage(ctx);
  CFMutableDataRef out_data = CFDataCreateMutable(kCFAllocatorDefault, 0);
  CGImageDestinationRef dest =
      CGImageDestinationCreateWithData(out_data, uti, 1, nullptr);

  int ori = exif_orientation;
  CFNumberRef ori_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &ori);
  const void *keys[] = {kCGImagePropertyOrientation};
  const void *vals[] = {ori_num};
  CFDictionaryRef props = CFDictionaryCreate(
      kCFAllocatorDefault, keys, vals, 1, &kCFTypeDictionaryKeyCallBacks,
      &kCFTypeDictionaryValueCallBacks);
  CGImageDestinationAddImage(dest, img, props);
  expect(CGImageDestinationFinalize(dest), "CGImageDestinationFinalize failed");

  std::vector<std::byte> bytes(static_cast<std::size_t>(CFDataGetLength(out_data)));
  CFDataGetBytes(out_data, CFRangeMake(0, CFDataGetLength(out_data)),
                 reinterpret_cast<UInt8 *>(bytes.data()));

  CFRelease(props);
  CFRelease(ori_num);
  CFRelease(dest);
  CFRelease(out_data);
  CGImageRelease(img);
  CGContextRelease(ctx);
  CGColorSpaceRelease(srgb);
  return bytes;
}

std::string to_base64(std::span<const std::byte> data) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2U) / 3U) * 4U);
  for (std::size_t i = 0; i < data.size(); i += 3U) {
    const std::uint32_t b0 = static_cast<std::uint8_t>(data[i]);
    const std::uint32_t b1 =
        (i + 1U < data.size()) ? static_cast<std::uint8_t>(data[i + 1U]) : 0U;
    const std::uint32_t b2 =
        (i + 2U < data.size()) ? static_cast<std::uint8_t>(data[i + 2U]) : 0U;
    const std::uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kAlphabet[(triple >> 18) & 0x3FU]);
    out.push_back(kAlphabet[(triple >> 12) & 0x3FU]);
    out.push_back((i + 1U < data.size()) ? kAlphabet[(triple >> 6) & 0x3FU]
                                         : '=');
    out.push_back((i + 2U < data.size()) ? kAlphabet[triple & 0x3FU] : '=');
  }
  return out;
}

void test_smart_resize_cases() {
  const auto small = omlx::m5::qwen_vl_smart_resize(32, 32, 32, 65536, 2073600);
  expect(small.height * small.width >= 65536, "small image not upscaled to min_pixels");
  expect(small.height % 32 == 0 && small.width % 32 == 0, "small dims not multiple of 32");

  const auto fhd = omlx::m5::qwen_vl_smart_resize(1080, 1920, 32, 65536, 2073600);
  expect(fhd.height == 1056 && fhd.width == 1920,
         "1080p smart_resize mismatch");

  const auto uhd = omlx::m5::qwen_vl_smart_resize(2160, 3840, 32, 65536, 2073600);
  expect(static_cast<std::int64_t>(uhd.height) * uhd.width <= 2073600,
         "4K exceeded max_pixels");
  expect(uhd.height % 32 == 0 && uhd.width % 32 == 0, "4K dims not multiple of 32");

  bool threw = false;
  try {
    (void)omlx::m5::qwen_vl_smart_resize(5000, 20, 32, 65536, 2073600);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  expect(threw, "aspect ratio > 200 should throw");
}

void test_decode_resize_pack_and_override() {
  omlx::m5::QwenVisionConfig cfg;
  cfg.enabled = true;
  cfg.image_token_id = 248056;
  cfg.vision_start_token_id = 248053;
  cfg.vision_end_token_id = 248054;
  cfg.out_hidden_size = 2048;

  const auto png_bytes =
      make_test_image(640, 480, (__bridge CFStringRef)UTTypePNG.identifier);
  const auto p1 = omlx::m5::preprocess_vision_image(png_bytes, cfg);
  expect(p1.grid_t == 1 && p1.grid_h == 30 && p1.grid_w == 40,
         "640x480 grid dimensions mismatch");
  expect(p1.num_patches() == 1200, "640x480 patch count mismatch");
  expect(p1.num_visual_tokens(cfg.spatial_merge_size) == 300,
         "640x480 visual token count mismatch");
  expect(p1.patches_bf16.size() == 1200ULL * 1536ULL,
         "patch BF16 tensor length mismatch");

  // Determinism & data URI roundtrip
  const std::string data_uri = "data:image/png;base64," + to_base64(png_bytes);
  const auto p1_b64 = omlx::m5::preprocess_vision_image_base64(data_uri, cfg);
  expect(p1_b64.sha256 == p1.sha256, "SHA256 mismatch on base64 roundtrip");
  expect(p1_b64.patches_bf16 == p1.patches_bf16, "patch data mismatch on base64");

  // Lower resolution override reduces visual token count
  const auto p_low = omlx::m5::preprocess_vision_image(png_bytes, cfg, 131072);
  expect(p_low.num_visual_tokens(cfg.spatial_merge_size) <
             p1.num_visual_tokens(cfg.spatial_merge_size),
         "custom max_pixels_override did not reduce visual tokens");

  // Check JPEG + EXIF orientation=6 swaps landscape 512x256 -> portrait
  const auto jpg_rot = make_test_image(
      512, 256, (__bridge CFStringRef)UTTypeJPEG.identifier, 6);
  const auto p_rot = omlx::m5::preprocess_vision_image(jpg_rot, cfg);
  expect(p_rot.grid_h > p_rot.grid_w, "EXIF orientation 6 should transpose H/W");

  // Check temporal duplication across tp=0 and tp=1 (C=0: offset 0 vs 256)
  for (int i = 0; i < 256; ++i) {
    expect(p1.patches_bf16[i] == p1.patches_bf16[256 + i],
           "temporal_patch_size=2 frame duplication mismatch");
    const float v = bf16_to_f32(p1.patches_bf16[i]);
    expect(v >= -1.05F && v <= 1.05F, "normalized pixel value out of [-1, 1]");
  }
}

std::uint32_t png_crc32(const std::byte *data, std::size_t len) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= static_cast<std::uint8_t>(data[i]);
    for (int bit = 0; bit < 8; ++bit) {
      const std::uint32_t mask = -(crc & 1U);
      crc = (crc >> 1) ^ (0xEDB88320U & mask);
    }
  }
  return ~crc;
}

void write_be32(std::byte *dst, std::uint32_t v) noexcept {
  dst[0] = static_cast<std::byte>((v >> 24) & 0xFFU);
  dst[1] = static_cast<std::byte>((v >> 16) & 0xFFU);
  dst[2] = static_cast<std::byte>((v >> 8) & 0xFFU);
  dst[3] = static_cast<std::byte>(v & 0xFFU);
}

void test_limits_and_large_thumbnail() {
  omlx::m5::QwenVisionConfig cfg;
  cfg.enabled = true;
  cfg.image_token_id = 248056;
  cfg.vision_start_token_id = 248053;
  cfg.vision_end_token_id = 248054;
  cfg.out_hidden_size = 2048;

  // 1) >20 MiB raw bytes & base64 rejection
  {
    std::vector<std::byte> oversized(20ULL * 1024ULL * 1024ULL + 1U,
                                     std::byte{0x42});
    bool threw = false;
    try {
      (void)omlx::m5::preprocess_vision_image(oversized, cfg);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, ">20 MiB raw image payload should throw invalid_argument");

    std::string huge_b64(29ULL * 1024ULL * 1024ULL, 'A');
    threw = false;
    try {
      (void)omlx::m5::preprocess_vision_image_base64(huge_b64, cfg);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, ">20 MiB base64 payload should throw invalid_argument before decode");
  }

  // 2) >16384 dimension rejection
  {
    const auto wide_png =
        make_test_image(16385, 16, (__bridge CFStringRef)UTTypePNG.identifier);
    bool threw = false;
    try {
      (void)omlx::m5::preprocess_vision_image(wide_png, cfg);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, "width > 16384 should throw invalid_argument");
  }

  // 3) >64 MP image bomb detected from PNG IHDR header before pixel decode
  {
    auto bomb_png =
        make_test_image(32, 32, (__bridge CFStringRef)UTTypePNG.identifier);
    expect(bomb_png.size() >= 33U &&
               bomb_png[12] == std::byte{'I'} &&
               bomb_png[13] == std::byte{'H'} &&
               bomb_png[14] == std::byte{'D'} &&
               bomb_png[15] == std::byte{'R'},
           "PNG IHDR chunk should sit at offset 12");
    write_be32(bomb_png.data() + 16, 10000U);
    write_be32(bomb_png.data() + 20, 10000U);
    const std::uint32_t crc = png_crc32(bomb_png.data() + 12, 17U);
    write_be32(bomb_png.data() + 29, crc);
    bool threw = false;
    try {
      (void)omlx::m5::preprocess_vision_image(bomb_png, cfg);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, "100 MP image bomb should be rejected before pixel decode");
  }

  // 4) Valid >16 MP image (4600x4000 = 18.4 MP) with EXIF orientation=6
  // routes through bounded thumbnail decode without double-rotation.
  {
    const auto big_jpg = make_test_image(
        4600, 4000, (__bridge CFStringRef)UTTypeJPEG.identifier, 6);
    const auto pre = omlx::m5::preprocess_vision_image(big_jpg, cfg);
    expect(pre.grid_h > pre.grid_w,
           "20 MP EXIF orientation 6 thumbnail path should preserve rotated portrait aspect");
    expect(pre.num_patches() > 0 && pre.patches_bf16.size() == pre.num_patches() * std::size_t(cfg.patch_dim()),
           "20 MP thumbnail patch buffer size mismatch");
  }
}

void test_header_only_vision_inspection_parity() {
  omlx::m5::QwenVisionConfig cfg;
  cfg.enabled = true;
  cfg.image_token_id = 248056;
  cfg.vision_start_token_id = 248053;
  cfg.vision_end_token_id = 248054;
  cfg.out_hidden_size = 2048;

  for (int orientation : {1, 6}) {
    const auto png = make_test_image(
        640, 360, (__bridge CFStringRef)UTTypePNG.identifier, orientation);
    const auto full = omlx::m5::preprocess_vision_image(png, cfg);
    const auto hdr = omlx::m5::inspect_vision_image_header_only(png, cfg);
    expect(hdr.patches_bf16.empty(),
           "header-only vision inspection must not decode pixel patches");
    expect(hdr.sha256 == full.sha256 && hdr.sha256 == omlx::m5::sha256_bytes(png),
           "header-only SHA-256 mismatch");
    expect(hdr.grid_t == full.grid_t && hdr.grid_h == full.grid_h &&
               hdr.grid_w == full.grid_w,
           "header-only grid dimensions must match full preprocess");
    expect(hdr.num_visual_tokens(cfg.spatial_merge_size) ==
               full.num_visual_tokens(cfg.spatial_merge_size),
           "header-only visual token count mismatch");

    const std::string data_uri = "data:image/png;base64," + to_base64(png);
    const auto hdr_b64 =
        omlx::m5::inspect_vision_image_header_only_base64(data_uri, cfg);
    expect(hdr_b64.patches_bf16.empty(),
           "header-only base64 inspection must leave patches empty");
    expect(hdr_b64.sha256 == full.sha256 && hdr_b64.grid_h == full.grid_h &&
               hdr_b64.grid_w == full.grid_w,
           "header-only base64 parity mismatch");
  }
}

}  // namespace

int main(int argc, char **argv) {
  if (argc >= 5 && std::string_view(argv[1]) == "--dump-patches") {
    omlx::m5::QwenVisionConfig cfg;
    cfg.enabled = true;
    cfg.image_token_id = 248056;
    cfg.vision_start_token_id = 248053;
    cfg.vision_end_token_id = 248054;
    cfg.out_hidden_size = 2048;
    const std::int64_t mp = (argc >= 6) ? std::stoll(argv[5]) : 0LL;
    std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
    expect(in.is_open(), "failed to open input image");
    const auto sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> bytes(static_cast<std::size_t>(sz));
    in.read(reinterpret_cast<char *>(bytes.data()), sz);
    const auto pre = omlx::m5::preprocess_vision_image(bytes, cfg, mp);
    std::vector<float> f32(pre.patches_bf16.size());
    for (std::size_t i = 0; i < pre.patches_bf16.size(); ++i) {
      f32[i] = bf16_to_f32(pre.patches_bf16[i]);
    }
    std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(f32.data()),
              static_cast<std::streamsize>(f32.size() * sizeof(float)));
    std::ofstream meta(argv[4], std::ios::trunc);
    meta << pre.grid_t << " " << pre.grid_h << " " << pre.grid_w << " "
         << cfg.patch_dim() << "\n";
    return 0;
  }
  test_smart_resize_cases();
  test_decode_resize_pack_and_override();
  test_limits_and_large_thumbnail();
  test_header_only_vision_inspection_parity();
  std::cout << "omlx_m5_vision_preprocess_tests: PASS\n";
  return 0;
}
