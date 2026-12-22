#include "nvme_kv_tier.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace omlx::m5;

namespace {

void expect(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error("test_nvme_kv_tier failed: " + msg);
  }
}

std::filesystem::path make_temp_dir(const std::string &tag) {
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = std::filesystem::temp_directory_path() /
                   ("omlx_m5_nvme_test_" + tag + "_" +
                    std::to_string(::getpid()) + "_" + std::to_string(now));
  std::filesystem::create_directories(dir);
  return dir;
}

std::vector<std::byte> make_pattern(std::size_t size, std::uint32_t seed) {
  std::vector<std::byte> buf(size);
  std::uint32_t x = seed ? seed : 0x12345678U;
  for (std::size_t i = 0; i < size; ++i) {
    x ^= x << 13U;
    x ^= x >> 17U;
    x ^= x << 5U;
    buf[i] = static_cast<std::byte>(x & 0xFFU);
  }
  return buf;
}

void flip_file_byte(const std::filesystem::path &path, std::uint64_t offset) {
  std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
  expect(fs.good(), "failed to open file for corruption injection");
  fs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  char ch = 0;
  fs.read(&ch, 1);
  expect(fs.good(), "failed to read byte for corruption injection");
  ch = static_cast<char>(static_cast<unsigned char>(ch) ^ 0x5AU);
  fs.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
  fs.write(&ch, 1);
  fs.flush();
  expect(fs.good(), "failed to write corrupted byte");
}

void test_page_block_roundtrip_and_crc() {
  const auto dir = make_temp_dir("pages");
  try {
    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.quota_bytes_override = 1024ULL * 1024ULL; // 1 MiB
    cfg.page_block_bytes = 6000U;                 // Non-4K multiple -> pads to 8 KiB
    cfg.io_threads = 2U;

    NvmeKvTier tier(cfg);
    expect(tier.ready(), "tier must be ready");
#ifdef F_NOCACHE
    expect(tier.stats().nocache_enabled, "macOS F_NOCACHE must be enabled");
#endif

    // Sync roundtrip.
    const auto p0 = make_pattern(6000U, 101U);
    const auto h0 = tier.write_page_block(p0);
    expect(h0.valid(), "sync write handle valid");
    expect((h0.byte_offset % NvmeKvTier::kBlockAlignment) == 0ULL,
           "4 KiB aligned page block offset");
    expect(h0.byte_size == 6000U, "exact byte size");
    expect(h0.crc32 == NvmeKvTier::crc32(p0), "exact CRC32");

    std::vector<std::byte> out0(6000U);
    expect(tier.read_page_block(h0, out0), "sync read ok");
    expect(out0 == p0, "sync byte-for-byte match");

    // Concurrent async writes & reads.
    constexpr int kAsyncCount = 8;
    std::vector<std::vector<std::byte>> inputs;
    std::vector<std::future<NvmePageHandle>> w_futs;
    inputs.reserve(kAsyncCount);
    w_futs.reserve(kAsyncCount);
    for (int i = 0; i < kAsyncCount; ++i) {
      inputs.push_back(make_pattern(6000U, 200U + static_cast<std::uint32_t>(i)));
      w_futs.push_back(tier.write_page_block_async(inputs.back()));
    }
    std::vector<NvmePageHandle> handles;
    for (auto &f : w_futs) {
      handles.push_back(f.get());
      expect(handles.back().valid(), "async write handle valid");
    }
    NvmePreframedPageBuffer framed(6000U);
    std::copy(p0.begin(), p0.end(), framed.payload_data());
    expect(tier.write_preframed_page_block_async(std::move(framed),
                                                NvmeKvTier::crc32(p0)).get().valid(),
           "preframed page write handle valid");
    const auto writes = tier.stats();
    expect(writes.page_bytes_written == (kAsyncCount + 2ULL) * 8192ULL &&
               writes.session_bytes_written == 0ULL &&
               writes.total_bytes_written == writes.page_bytes_written,
           "page writes count the successful aligned records only");
    std::vector<std::vector<std::byte>> outputs(kAsyncCount,
                                                std::vector<std::byte>(6000U));
    std::vector<std::future<bool>> r_futs;
    for (int i = 0; i < kAsyncCount; ++i) {
      r_futs.push_back(tier.read_page_block_async(handles[i], outputs[i]));
    }
    for (int i = 0; i < kAsyncCount; ++i) {
      expect(r_futs[i].get(), "async read ok");
      expect(outputs[i] == inputs[i], "async byte-for-byte match");
    }

    // Inject payload bit flip on disk for h0 -> MUST detect CRC corruption and
    // degrade gracefully without throwing!
    std::atomic<std::uint64_t> evicted_slot{UINT64_MAX};
    tier.set_page_eviction_callback(
        [&](std::uint64_t slot) { evicted_slot.store(slot); });
    flip_file_byte(tier.page_file_path(), h0.byte_offset + 128ULL);
    std::vector<std::byte> bad_out(6000U);
    expect(!tier.read_page_block(h0, bad_out),
           "corrupted page block must return false");
    expect(tier.stats().crc_errors == 1ULL, "crc_errors incremented");
    expect(!tier.is_page_handle_valid(h0), "corrupted handle invalidated");
    expect(evicted_slot.load() == h0.slot_id,
           "eviction callback fired on CRC corruption");

    tier.shutdown();
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_session_checkpoint_roundtrip_and_crc() {
  const auto dir = make_temp_dir("session");
  try {
    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.quota_bytes_override = 4ULL * 1024ULL * 1024ULL;
    NvmeKvTier tier(cfg);

    NvmeSessionCheckpointData ckpt;
    ckpt.execution_identity = "qwen-hybrid-exec-id-v1";
    ckpt.prompt_hash = 0xCAFEBABE12345678ULL;
    ckpt.position = 4096U;
    ckpt.logical_rope_tokens = 8192U;
    ckpt.active_kv_tokens = 4096U;
    ckpt.kv_page_count = 64U;
    ckpt.kv_page_bytes = 32768U;
    ckpt.mtp_tokens = 4095U;
    ckpt.mtp_kv_page_count = 64U;
    ckpt.mtp_kv_page_bytes = 2048U;
    ckpt.sampled_token = 42U;
    ckpt.has_anchor_logits = true;
    ckpt.prompt_tokens = {1, 2, 3, 100, 200, 300, 999};
    ckpt.kv_pages_blob = make_pattern(12345U, 11U);
    ckpt.gdn_uma_slab_blob = make_pattern(24576U, 22U);
    ckpt.mtp_kv_blob = make_pattern(4096U, 33U);
    ckpt.mtp_pending_trunk = make_pattern(1024U, 44U);
    ckpt.anchor_logits = make_pattern(512U, 55U);
    ckpt.user_metadata = make_pattern(64U, 66U);

    constexpr std::uint64_t kSessKey = 0x0102030405060708ULL;
    expect(tier.write_session_async(kSessKey, ckpt).get(),
           "async session write ok");
    expect(tier.has_session(kSessKey), "session indexed");
    const auto writes = tier.stats();
    expect(writes.page_bytes_written == 0ULL &&
               writes.session_bytes_written == writes.session_used_bytes &&
               writes.total_bytes_written == writes.session_bytes_written &&
               writes.session_bytes_written > 0ULL,
           "session write bytes are attributed to the session archive");

    const auto restored = tier.read_session_async(kSessKey).get();
    expect(restored.has_value(), "async session read ok");
    expect(restored->execution_identity == ckpt.execution_identity, "identity");
    expect(restored->prompt_hash == ckpt.prompt_hash, "prompt_hash");
    expect(restored->position == ckpt.position, "position");
    expect(restored->logical_rope_tokens == ckpt.logical_rope_tokens,
           "logical_rope_tokens");
    expect(restored->active_kv_tokens == ckpt.active_kv_tokens,
           "active_kv_tokens");
    expect(restored->kv_page_count == ckpt.kv_page_count, "kv_page_count");
    expect(restored->kv_page_bytes == ckpt.kv_page_bytes, "kv_page_bytes");
    expect(restored->mtp_tokens == ckpt.mtp_tokens, "mtp_tokens");
    expect(restored->sampled_token == ckpt.sampled_token, "sampled_token");
    expect(restored->has_anchor_logits == ckpt.has_anchor_logits, "anchor flag");
    expect(restored->prompt_tokens == ckpt.prompt_tokens, "prompt_tokens");
    expect(std::ranges::equal(restored->kv_pages_span(), ckpt.kv_pages_blob),
           "kv_pages_span");
    expect(std::ranges::equal(restored->gdn_uma_slab_span(),
                              ckpt.gdn_uma_slab_blob),
           "gdn_uma_slab_span");
    expect(restored->mtp_kv_blob == ckpt.mtp_kv_blob, "mtp_kv_blob");
    expect(restored->mtp_pending_trunk == ckpt.mtp_pending_trunk,
           "mtp_pending_trunk");
    expect(restored->anchor_logits == ckpt.anchor_logits, "anchor_logits");
    expect(restored->user_metadata == ckpt.user_metadata, "user_metadata");
    expect(tier.stats().session_restores == 1ULL, "session_restores == 1");

    // Concurrent overlapping async writes to the SAME session_key across
    // multiple I/O worker threads must never collide on temp files or corrupt
    // disk_bytes / CRC state.
    {
      std::vector<std::future<bool>> race_futs;
      race_futs.reserve(16);
      for (int i = 0; i < 16; ++i) {
        NvmeSessionCheckpointData v = ckpt;
        v.position = 4096U + static_cast<std::uint32_t>(i);
        v.kv_pages_blob = make_pattern(
            4096U + static_cast<std::size_t>(i) * 513U,
            700U + static_cast<std::uint32_t>(i));
        race_futs.push_back(tier.write_session_async(kSessKey, std::move(v)));
      }
      for (auto &f : race_futs) {
        expect(f.get(), "concurrent same-key async session write must succeed");
      }
      const auto final_read = tier.read_session(kSessKey);
      expect(final_read.has_value(),
             "session must remain CRC-valid after concurrent same-key writes");
      expect(tier.stats().crc_errors == 0ULL,
             "zero CRC errors after concurrent same-key writes");
    }

    // Corrupt a payload byte in the session file on disk -> graceful miss!
    flip_file_byte(tier.session_file_path(kSessKey),
                   NvmeKvTier::kBlockAlignment + 200ULL);
    const auto bad = tier.read_session(kSessKey);
    expect(!bad.has_value(), "corrupted session must return nullopt");
    expect(tier.stats().crc_errors == 1ULL, "session crc_errors incremented");
    expect(!tier.has_session(kSessKey), "corrupted session removed from index");

    tier.shutdown();
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_quota_lru_eviction() {
  const auto dir = make_temp_dir("lru");
  try {
    // Each 4000 B page block occupies 1 aligned 4 KiB slot (64 B hdr + 4000 B
    // = 4064 B -> 4096 B). Set quota = 3 * 4096 = 12288 B so at most 3 fit!
    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.page_block_bytes = 4000U;
    cfg.quota_bytes_override = 3ULL * 4096ULL;
    NvmeKvTier tier(cfg);

    std::vector<std::uint64_t> evicted_slots;
    tier.set_page_eviction_callback(
        [&](std::uint64_t s) { evicted_slots.push_back(s); });

    const auto a = make_pattern(4000U, 1U);
    const auto b = make_pattern(4000U, 2U);
    const auto c = make_pattern(4000U, 3U);
    const auto d = make_pattern(4000U, 4U);

    const auto ha = tier.write_page_block(a);
    const auto hb = tier.write_page_block(b);
    const auto hc = tier.write_page_block(c);
    expect(ha.valid() && hb.valid() && hc.valid(), "3 blocks fit in quota");
    expect(tier.stats().used_bytes == 3ULL * 4096ULL, "quota full");

    // Touch A so B becomes the least-recently-used block!
    std::vector<std::byte> scratch(4000U);
    expect(tier.read_page_block(ha, scratch) && scratch == a, "touch A");

    // Writing D must LRU-evict B (not A or C) and stay within quota!
    const auto hd = tier.write_page_block(d);
    expect(hd.valid(), "D written after LRU eviction");
    expect(!tier.is_page_handle_valid(hb), "B was LRU-evicted");
    expect(!tier.read_page_block(hb, scratch), "reading evicted B returns false");
    expect(tier.is_page_handle_valid(ha) && tier.is_page_handle_valid(hc) &&
               tier.is_page_handle_valid(hd),
           "A, C, D remain valid");
    expect(tier.read_page_block(hd, scratch) && scratch == d, "D readable");
    expect(tier.stats().used_bytes <= cfg.quota_bytes_override,
           "used_bytes within quota");
    expect(tier.stats().lru_evictions == 1ULL, "exact 1 LRU eviction");
    expect(evicted_slots.size() == 1U && evicted_slots[0] == hb.slot_id,
           "LRU eviction callback reported B's slot");

    // Also verify session LRU eviction under quota.
    NvmeSessionCheckpointData s1;
    s1.kv_pages_blob = make_pattern(1000U, 10U); // 4K hdr + 4K payload = 8 KiB
    expect(tier.write_session(1ULL, s1), "session 1 fits by evicting pages");
    expect(tier.stats().used_bytes <= cfg.quota_bytes_override,
           "mixed session+page quota enforced");
    expect(tier.has_session(1ULL), "session 1 present");

    tier.shutdown();
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_orphan_cleanup_startup_and_shutdown() {
  const auto dir = make_temp_dir("orphan");
  try {
    // Create simulated crashed-process orphan files (PID 999998 is not alive).
    const auto orphan_pages = dir / "kvmem_p999998_1_pages.bin";
    const auto orphan_sess = dir / "kvmem_p999998_1_sess_0000000000000001.bin";
    const auto unrelated = dir / "keep_me.txt";
    {
      std::ofstream(orphan_pages) << "stale";
      std::ofstream(orphan_sess) << "stale";
      std::ofstream(unrelated) << "user";
    }

    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.quota_bytes_override = 1024ULL * 1024ULL;

    // Sibling live instance in same directory must NEVER have its files deleted!
    NvmeKvTier live_sibling(cfg);
    const auto sibling_page_file = live_sibling.page_file_path();
    expect(std::filesystem::exists(sibling_page_file), "sibling file exists");
    // Dead orphans already cleaned by live_sibling startup!
    expect(!std::filesystem::exists(orphan_pages) &&
               !std::filesystem::exists(orphan_sess),
           "dead-PID orphan files cleaned on startup");
    expect(live_sibling.stats().orphans_cleaned >= 2ULL,
           "orphans_cleaned counter recorded");
    expect(std::filesystem::exists(unrelated),
           "non-kvmem user file untouched");

    // Starting a second instance must NOT touch live_sibling's file.
    {
      NvmeKvTier second(cfg);
      const auto second_page_file = second.page_file_path();
      expect(std::filesystem::exists(sibling_page_file),
             "live sibling file preserved");
      expect(std::filesystem::exists(second_page_file), "second file exists");
    }
    // Destructor of `second` must have cleaned up its own files while leaving
    // `live_sibling` untouched.
    expect(std::filesystem::exists(sibling_page_file),
           "live sibling still intact after second shutdown");

    live_sibling.shutdown();
    expect(!std::filesystem::exists(sibling_page_file),
           "shutdown cleans up instance files cleanly");
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_yarn_tier_cache_isolation() {
  const auto dir = make_temp_dir("yarn_iso");
  try {
    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.quota_bytes_override = 4ULL * 1024ULL * 1024ULL;
    cfg.page_block_bytes = 4000U;
    NvmeKvTier tier(cfg);

    // 1. Page-level cold KV blocks stamped with (rope_scaling_mode, factor).
    const auto p_2x = make_pattern(4000U, 202U);
    const auto p_4x = make_pattern(4000U, 404U);
    const auto h_2x =
        tier.write_page_block(p_2x, RopeScalingMode::dynamic_yarn, 2.0);
    const auto h_4x =
        tier.write_page_block(p_4x, RopeScalingMode::dynamic_yarn, 4.0);
    expect(h_2x.valid() && h_4x.valid(), "both YaRN page blocks valid");
    expect(h_2x.rope_tier_hash != h_4x.rope_tier_hash,
           "distinct YaRN tiers stamp distinct rope_tier_hash");

    std::vector<std::byte> buf(4000U);
    // Reading 2.0x page under 4.0x or off MUST fail cleanly without bumping
    // crc_errors or destroying the valid 2.0x slot!
    expect(!tier.read_page_block(h_2x, buf, RopeScalingMode::dynamic_yarn, 4.0),
           "mismatched factor 4.0 must reject 2.0 page");
    expect(!tier.read_page_block(h_2x, buf, RopeScalingMode::off, 1.0),
           "mismatched mode off must reject dynamic_yarn page");
    expect(tier.stats().crc_errors == 0ULL,
           "YaRN tier mismatch must NOT be counted as CRC corruption");
    expect(tier.read_page_block(h_2x, buf, RopeScalingMode::dynamic_yarn, 2.0) &&
               buf == p_2x,
           "matching 2.0x read succeeds byte-for-byte after mismatch reject");
    expect(tier.read_page_block(h_4x, buf, RopeScalingMode::dynamic_yarn, 4.0) &&
               buf == p_4x,
           "matching 4.0x read succeeds byte-for-byte");

    // 2. Session-level checkpoints sharing the EXACT SAME base session_key
    // across distinct (rope_scaling_mode, effective_yarn_factor) tiers!
    constexpr std::uint64_t kSharedKey = 0xAABBCCDDEEFF0011ULL;
    NvmeSessionCheckpointData s_d1;
    s_d1.execution_identity = "same-prompt";
    s_d1.rope_scaling_mode = RopeScalingMode::dynamic_yarn;
    s_d1.rope_yarn_factor = 1.0;
    s_d1.kv_pages_blob = make_pattern(3000U, 1001U);

    NvmeSessionCheckpointData s_d2 = s_d1;
    s_d2.rope_yarn_factor = 2.0;
    s_d2.kv_pages_blob = make_pattern(3000U, 2002U);

    NvmeSessionCheckpointData s_s2 = s_d2;
    s_s2.rope_scaling_mode = RopeScalingMode::static_yarn;
    s_s2.kv_pages_blob = make_pattern(3000U, 3003U);

    expect(tier.write_session(kSharedKey, s_d1), "write dynamic_yarn 1.0");
    expect(tier.write_session(kSharedKey, s_d2), "write dynamic_yarn 2.0");
    expect(tier.write_session(kSharedKey, s_s2), "write static_yarn 2.0");
    expect(tier.stats().active_sessions == 3ULL,
           "all 3 YaRN tiers coexist under same base session_key");
    expect(tier.session_file_path(kSharedKey, RopeScalingMode::dynamic_yarn, 1.0) !=
               tier.session_file_path(kSharedKey, RopeScalingMode::dynamic_yarn, 2.0),
           "distinct YaRN tiers map to distinct NVMe session files");

    const auto r_d1 =
        tier.read_session(kSharedKey, RopeScalingMode::dynamic_yarn, 1.0);
    const auto r_d2 =
        tier.read_session(kSharedKey, RopeScalingMode::dynamic_yarn, 2.0);
    const auto r_s2 =
        tier.read_session(kSharedKey, RopeScalingMode::static_yarn, 2.0);
    expect(r_d1.has_value() &&
               std::ranges::equal(r_d1->kv_pages_span(), s_d1.kv_pages_blob) &&
               r_d1->rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
               r_d1->rope_yarn_factor == 1.0,
           "dynamic_yarn 1.0 session roundtrip exact");
    expect(r_d2.has_value() &&
               std::ranges::equal(r_d2->kv_pages_span(), s_d2.kv_pages_blob) &&
               r_d2->rope_scaling_mode == RopeScalingMode::dynamic_yarn &&
               r_d2->rope_yarn_factor == 2.0,
           "dynamic_yarn 2.0 session roundtrip exact");
    expect(r_s2.has_value() &&
               std::ranges::equal(r_s2->kv_pages_span(), s_s2.kv_pages_blob) &&
               r_s2->rope_scaling_mode == RopeScalingMode::static_yarn &&
               r_s2->rope_yarn_factor == 2.0,
           "static_yarn 2.0 session roundtrip exact");

    // Unwritten tiers for the same base key MUST miss cleanly!
    expect(!tier.read_session(kSharedKey, RopeScalingMode::dynamic_yarn, 4.0)
                .has_value(),
           "unwritten 4.0x tier misses");
    expect(!tier.read_session(kSharedKey, RopeScalingMode::off, 1.0).has_value(),
           "off 1.0x tier does not collide with dynamic_yarn 1.0x");
    expect(tier.stats().crc_errors == 0ULL, "zero CRC errors across YaRN tests");

    tier.shutdown();
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_multi_volume_priority_spillover_and_quotas() {
  const auto dir0 = make_temp_dir("mv0");
  const auto dir1 = make_temp_dir("mv1");
  try {
    auto make_cfg = [&]() {
      NvmeKvTierConfig cfg;
      cfg.persist_on_shutdown = true;
      cfg.io_threads = 2U;
      cfg.volumes = {
          NvmeVolumeConfig{
              .disk_path = dir0.string(),
              .quota_bytes_override = 32ULL * 1024ULL,
              .priority = 0U,
              .enabled = true,
          },
          NvmeVolumeConfig{
              .disk_path = dir1.string(),
              .quota_bytes_override = 1024ULL * 1024ULL,
              .priority = 1U,
              .enabled = true,
          },
      };
      return cfg;
    };

    const auto payload_a = make_pattern(20000U, 501U);
    const auto payload_b = make_pattern(20000U, 502U);
    constexpr std::uint64_t kKeyA = 0x1001ULL;
    constexpr std::uint64_t kKeyB = 0x1002ULL;

    {
      NvmeKvTier tier(make_cfg());
      expect(tier.ready(), "multi-volume tier ready");
      expect(tier.stats().volumes.size() == 2U, "two volumes configured");

      NvmeSessionCheckpointData ckpt_a;
      ckpt_a.execution_identity = "mv-a";
      ckpt_a.kv_pages_blob = payload_a;
      expect(tier.write_session(kKeyA, ckpt_a), "write session A to vol0");

      const auto st_after_a = tier.stats();
      expect(st_after_a.volumes[0].active_sessions == 1ULL &&
                 st_after_a.volumes[1].active_sessions == 0ULL,
             "session A placed on priority 0 volume");

      NvmeSessionCheckpointData ckpt_b;
      ckpt_b.execution_identity = "mv-b";
      ckpt_b.kv_pages_blob = payload_b;
      expect(tier.write_session(kKeyB, ckpt_b),
             "write session B spills to vol1 without failing");

      const auto st_after_b = tier.stats();
      expect(st_after_b.volumes[0].active_sessions == 1ULL &&
                 st_after_b.volumes[1].active_sessions == 1ULL,
             "session B spilled to priority 1 without migrating A");

      const auto ra = tier.read_session(kKeyA);
      const auto rb = tier.read_session(kKeyB);
      expect(ra.has_value() &&
                 std::ranges::equal(ra->kv_pages_span(), payload_a),
             "read session A across multi-volume tier");
      expect(rb.has_value() &&
                 std::ranges::equal(rb->kv_pages_span(), payload_b),
             "read session B across multi-volume tier");

      const std::array<std::uint64_t, 2> updated_quotas{
          64ULL * 1024ULL,
          2ULL * 1024ULL * 1024ULL,
      };
      tier.set_volume_quotas(updated_quotas);
      const auto st_updated = tier.stats();
      expect(st_updated.volumes[0].quota_bytes == updated_quotas[0] &&
                 st_updated.volumes[1].quota_bytes == updated_quotas[1] &&
                 tier.quota_bytes() == updated_quotas[0] + updated_quotas[1],
             "set_volume_quotas updates per-volume and aggregate quotas");
      tier.shutdown();
    }

    // Reopen persisted multi-volume manifests and verify both sessions reload.
    {
      NvmeKvTier reopened(make_cfg());
      expect(reopened.ready(), "reopened multi-volume tier ready");
      const auto loaded = reopened.load_persisted_index("");
      expect(loaded.size() == 2U && reopened.stats().active_sessions == 2ULL,
             "reopened multi-volume tier reloads both sessions");
      const auto ra = reopened.read_session(kKeyA);
      const auto rb = reopened.read_session(kKeyB);
      expect(ra.has_value() &&
                 std::ranges::equal(ra->kv_pages_span(), payload_a) &&
                 rb.has_value() &&
                 std::ranges::equal(rb->kv_pages_span(), payload_b),
             "reopened multi-volume sessions read byte-for-byte");
      reopened.shutdown();
    }
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir0, ec);
    std::filesystem::remove_all(dir1, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir0, ec);
  std::filesystem::remove_all(dir1, ec);
}

void test_cold_ttl_expiry_and_pinned_exemption() {
  const auto dir = make_temp_dir("cold_ttl");
  try {
    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.quota_bytes_override = 4ULL * 1024ULL * 1024ULL;
    cfg.io_threads = 2U;
    NvmeKvTier tier(cfg);
    expect(tier.ready(), "cold TTL tier ready");

    constexpr std::uint64_t kUnpinned = 0x2001ULL;
    constexpr std::uint64_t kPinned = 0x2002ULL;
    NvmeSessionCheckpointData s_unpinned;
    s_unpinned.execution_identity = "unpinned";
    s_unpinned.kv_pages_blob = make_pattern(16000U, 601U);
    s_unpinned.pinned = false;

    NvmeSessionCheckpointData s_pinned;
    s_pinned.execution_identity = "pinned";
    s_pinned.kv_pages_blob = make_pattern(16000U, 602U);
    s_pinned.pinned = true;

    expect(tier.write_session(kUnpinned, s_unpinned), "write unpinned");
    expect(tier.write_session(kPinned, s_pinned), "write pinned");

    const auto now_ms = std::uint64_t(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    const auto future_ms = now_ms + 4000ULL * 1000ULL;

    const auto ttl_exempt =
        tier.expire_cold_sessions(3600ULL, /*include_pinned=*/false, future_ms);
    expect(ttl_exempt.evicted_sessions == 1ULL &&
               ttl_exempt.freed_bytes > 0ULL &&
               ttl_exempt.removed_scoped_keys.size() == 1U &&
               ttl_exempt.removed_scoped_keys[0] ==
                   NvmeKvTier::scoped_session_key(
                       kUnpinned, RopeScalingMode::off, 1.0) &&
               !tier.has_session(kUnpinned) && tier.has_session(kPinned),
           "TTL with include_pinned=false removes only unpinned");

    // Re-write unpinned, verify clear_all_sessions(false) keeps pinned.
    expect(tier.write_session(kUnpinned, s_unpinned), "rewrite unpinned");
    const auto clr_unpinned = tier.clear_all_sessions(/*include_pinned=*/false);
    expect(clr_unpinned.evicted_sessions == 1ULL &&
               !tier.has_session(kUnpinned) && tier.has_session(kPinned),
           "clear_all_sessions(false) preserves pinned");

    // Expire including pinned removes pinned session.
    const auto ttl_all =
        tier.expire_cold_sessions(3600ULL, /*include_pinned=*/true, future_ms);
    expect(ttl_all.evicted_sessions == 1ULL && !tier.has_session(kPinned),
           "TTL with include_pinned=true removes pinned");

    // Verify evict_oldest_sessions_to_free evicts oldest unpinned session.
    expect(tier.write_session(kUnpinned, s_unpinned), "write U1 for free");
    NvmeSessionCheckpointData s_unpinned2 = s_unpinned;
    s_unpinned2.kv_pages_blob = make_pattern(16000U, 603U);
    constexpr std::uint64_t kUnpinned2 = 0x2003ULL;
    expect(tier.write_session(kUnpinned2, s_unpinned2), "write U2 for free");
    const auto ev_rep = tier.evict_oldest_sessions_to_free(
        10000ULL, std::nullopt, /*include_pinned=*/false);
    expect(ev_rep.evicted_sessions >= 1ULL && ev_rep.freed_bytes >= 10000ULL &&
               !tier.has_session(kUnpinned),
           "evict_oldest_sessions_to_free frees oldest unpinned session");

    const auto clr_all = tier.clear_all_sessions(/*include_pinned=*/true);
    expect(clr_all.evicted_sessions >= 1ULL &&
               tier.stats().active_sessions == 0ULL &&
               tier.stats().session_used_bytes == 0ULL,
           "clear_all_sessions(true) clears all remaining sessions");
    tier.shutdown();
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

void test_dormant_model_dir_inspect_and_reap() {
  const auto root = make_temp_dir("dormant");
  try {
    NvmeKvTierConfig cfg;
    cfg.disk_path = root.string();
    cfg.quota_bytes_override = 4ULL * 1024ULL * 1024ULL;
    cfg.persist_on_shutdown = true;
    cfg.model_digest = "qwen4_dormant_test_digest";

    constexpr std::uint64_t kU1 = 0x3001ULL;
    constexpr std::uint64_t kU2 = 0x3002ULL;
    constexpr std::uint64_t kP1 = 0x3003ULL;
    const auto p_blob = make_pattern(12000U, 703U);

    std::filesystem::path model_subdir;
    {
      NvmeKvTier tier(cfg);
      expect(tier.ready(), "dormant tier ready");
      model_subdir = tier.root_dir();

      NvmeSessionCheckpointData u;
      u.execution_identity = "dormant-u";
      u.kv_pages_blob = make_pattern(12000U, 701U);
      u.pinned = false;
      expect(tier.write_session(kU1, u), "write dormant U1");
      u.kv_pages_blob = make_pattern(12000U, 702U);
      expect(tier.write_session(kU2, u), "write dormant U2");

      NvmeSessionCheckpointData p;
      p.execution_identity = "dormant-p";
      p.kv_pages_blob = p_blob;
      p.pinned = true;
      expect(tier.write_session(kP1, p), "write dormant P1");
      tier.shutdown();
    }

    const auto summary_before =
        NvmeKvTier::inspect_dormant_model_dir(model_subdir);
    expect(summary_before.session_count == 3ULL &&
               summary_before.used_bytes > 0ULL &&
               summary_before.oldest_access_unix_ms > 0ULL,
           "inspect_dormant_model_dir reports all 3 sessions");

    const auto now_ms = std::uint64_t(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    const auto reap_rep = NvmeKvTier::reap_dormant_model_dir(
        model_subdir, /*cold_ttl_seconds=*/3600ULL, /*target_free_bytes=*/0ULL,
        /*include_pinned=*/false, now_ms + 4000ULL * 1000ULL);
    expect(reap_rep.evicted_sessions == 2ULL && reap_rep.freed_bytes > 0ULL &&
               reap_rep.removed_scoped_keys.size() == 2U,
           "reap_dormant_model_dir deletes 2 unpinned and keeps pinned");

    const auto summary_after =
        NvmeKvTier::inspect_dormant_model_dir(model_subdir);
    expect(summary_after.session_count == 1ULL,
           "inspect_dormant_model_dir sees 1 surviving pinned session");

    {
      NvmeKvTier reopened(cfg);
      expect(reopened.ready(), "reopened dormant tier ready");
      const auto loaded = reopened.load_persisted_index("");
      expect(loaded.size() == 1U && reopened.has_session(kP1) &&
                 !reopened.has_session(kU1) && !reopened.has_session(kU2),
             "reopened dormant tier preserves only pinned session");
      const auto rp = reopened.read_session(kP1);
      expect(rp.has_value() &&
                 std::ranges::equal(rp->kv_pages_span(), p_blob),
             "surviving pinned dormant session reads cleanly");
      reopened.shutdown();
    }
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
}

void test_external_volume_unmounted_guard() {
  const auto fake_ext = std::filesystem::path(
      "/Volumes/__miv_nonexistent_test_drive_xyz__/kvcache");
  expect(!NvmeKvTier::is_volume_mounted_for_path(fake_ext),
         "unmounted /Volumes path must report mounted=false");
  expect(!std::filesystem::exists(
             "/Volumes/__miv_nonexistent_test_drive_xyz__"),
         "is_volume_mounted_for_path must not create directories under /Volumes");

  const auto dir1 = make_temp_dir("ext_fallback");
  try {
    NvmeKvTierConfig cfg;
    cfg.io_threads = 2U;
    cfg.volumes = {
        NvmeVolumeConfig{
            .disk_path = fake_ext.string(),
            .quota_bytes_override = 1024ULL * 1024ULL,
            .priority = 0U,
            .enabled = true,
        },
        NvmeVolumeConfig{
            .disk_path = dir1.string(),
            .quota_bytes_override = 1024ULL * 1024ULL,
            .priority = 1U,
            .enabled = true,
        },
    };
    NvmeKvTier tier(cfg);
    expect(tier.ready(), "tier remains ready via mounted fallback volume");
    const auto st = tier.stats();
    expect(st.volumes.size() == 2U && !st.volumes[0].mounted &&
               !st.volumes[0].failure_reason.empty() && st.volumes[1].mounted,
           "unmounted volume flagged mounted=false with fallback ready");

    NvmeSessionCheckpointData ckpt;
    ckpt.execution_identity = "ext-fallback";
    ckpt.kv_pages_blob = make_pattern(8000U, 801U);
    expect(tier.write_session(0x4001ULL, ckpt),
           "write falls back to mounted volume");
    const auto read_back = tier.read_session(0x4001ULL);
    expect(read_back.has_value() &&
               std::ranges::equal(read_back->kv_pages_span(),
                                  ckpt.kv_pages_blob),
           "read succeeds on mounted fallback volume");
    tier.shutdown();
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir1, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir1, ec);
}

void test_session_v3_sparse_layer_major_and_crc() {
  const auto dir = make_temp_dir("v3sparse");
  try {
    NvmeKvTierConfig cfg;
    cfg.disk_path = dir.string();
    cfg.quota_bytes_override = 16ULL * 1024ULL * 1024ULL;
    cfg.persist_on_shutdown = true;
    cfg.model_digest = "qwen4_v3_sparse_test_digest";

    constexpr std::uint32_t kLayers = 4U;
    constexpr std::uint32_t kPages = 32U;
    constexpr std::uint64_t kPageLayerBytes = 4096U;
    const std::uint64_t raw_layer = std::uint64_t(kPages) * kPageLayerBytes;
    const std::uint64_t layer_stride = (raw_layer + 4095ULL) & ~4095ULL;
    const std::size_t total_kv_bytes =
        std::size_t(kLayers) * std::size_t(layer_stride);
    std::vector<std::byte> kv_blob(total_kv_bytes, std::byte{0});
    auto slice_pattern = [&](std::uint32_t li, std::uint32_t pg) {
      return make_pattern(std::size_t(kPageLayerBytes), li * 977U + pg * 31U + 7U);
    };
    for (std::uint32_t li = 0U; li < kLayers; ++li) {
      for (std::uint32_t pg = 0U; pg < kPages; ++pg) {
        const auto pat = slice_pattern(li, pg);
        std::memcpy(kv_blob.data() + std::uint64_t(li) * layer_stride +
                        std::uint64_t(pg) * kPageLayerBytes,
                    pat.data(), pat.size());
      }
    }

    constexpr std::uint64_t kSessKey = 0x55AA1234567890EFULL;
    std::filesystem::path model_subdir;
    {
      NvmeKvTier tier(cfg);
      expect(tier.ready(), "v3 sparse tier ready");
      model_subdir = tier.root_dir();

      NvmeSessionCheckpointData ckpt;
      ckpt.execution_identity = "qwen4-v3-sparse-id";
      ckpt.prompt_hash = 0x1122334455667788ULL;
      ckpt.position = kPages * 64U;
      ckpt.logical_rope_tokens = kPages * 64U;
      ckpt.active_kv_tokens = kPages * 64U;
      ckpt.kv_page_count = kPages;
      ckpt.kv_page_bytes = kPageLayerBytes * kLayers;
      ckpt.kv_pages_layer_major = true;
      ckpt.kv_layer_count = kLayers;
      ckpt.kv_page_layer_bytes = kPageLayerBytes;
      ckpt.kv_layer_stride_bytes = layer_stride;
      ckpt.prompt_tokens = {10, 20, 30, 40, 50};
      ckpt.kv_pages_blob = kv_blob;
      ckpt.gdn_uma_slab_blob = make_pattern(8192U, 303U);
      ckpt.kv_page_rope_positions.resize(kPages);
      for (std::uint32_t i = 0U; i < kPages; ++i) {
        ckpt.kv_page_rope_positions[i] = i * 64U;
      }
      expect(tier.write_session(kSessKey, ckpt), "write v3 layer-major session");

      const auto full = tier.read_session(kSessKey);
      expect(full.has_value() && full->kv_pages_layer_major &&
                 full->kv_layer_count == kLayers &&
                 full->kv_page_layer_bytes == kPageLayerBytes &&
                 full->kv_layer_stride_bytes == layer_stride &&
                 std::ranges::equal(full->kv_pages_span(), kv_blob),
             "full read_session preserves v3 layer-major KV blob exactly");
      tier.shutdown();
    }

    // Re-open with persisted index / crash-rebuild path and test sparse reader.
    {
      NvmeKvTier tier(cfg);
      expect(tier.ready(), "v3 sparse reopen ready");
      const auto metas = tier.load_persisted_index("qwen4-v3-sparse-id");
      expect(metas.size() == 1U && metas[0].content_key == kSessKey,
             "reopened tier rediscovers v3 session");

      const auto before = tier.stats();
      auto sparse = tier.read_session_sparse_metadata(kSessKey);
      expect(sparse.has_value() && sparse->kv_reader != nullptr,
             "read_session_sparse_metadata returns open reader");
      expect(sparse->kv_layer_count == kLayers &&
                 sparse->kv_page_count == kPages &&
                 sparse->kv_page_layer_bytes == kPageLayerBytes,
             "sparse metadata geometry matches");
      const auto after_meta = tier.stats();
      const std::uint64_t meta_bytes_read =
          after_meta.total_bytes_read - before.total_bytes_read;
      expect(meta_bytes_read * 100ULL < std::uint64_t(total_kv_bytes) * 15ULL,
             "sparse metadata read < 15% of total KV bytes");

      // Coalesced contiguous runs + single page read.
      const std::vector<std::uint32_t> req_pages{0U, 1U, 2U, 10U, 11U, 31U};
      std::vector<std::uint8_t> seen(kPages, 0U);
      const bool ok_multi = sparse->kv_reader->read_layer_pages(
          2U, req_pages,
          [&](std::uint32_t pg, std::span<const std::byte> slice) {
            const auto expected = slice_pattern(2U, pg);
            expect(slice.size() == expected.size() &&
                       std::ranges::equal(slice, expected),
                   "coalesced read_layer_pages slice matches byte-exactly");
            seen[pg] = 1U;
          });
      expect(ok_multi, "coalesced read_layer_pages succeeded");
      for (std::uint32_t pg : req_pages) {
        expect(seen[pg] == 1U, "coalesced read invoked consumer for every page");
      }

      const std::array<std::uint32_t, 1> single_pg{17U};
      bool seen_single = false;
      const bool ok_single = sparse->kv_reader->read_layer_pages(
          0U, single_pg,
          [&](std::uint32_t pg, std::span<const std::byte> slice) {
            expect(pg == 17U, "single page index matches");
            const auto expected = slice_pattern(0U, 17U);
            expect(std::ranges::equal(slice, expected),
                   "single page slice matches byte-exactly");
            seen_single = true;
          });
      expect(ok_single && seen_single, "single read_layer_pages succeeded");

      const auto after_read = tier.stats();
      expect(after_read.sparse_kv_bytes_read ==
                 (req_pages.size() + 1U) * kPageLayerBytes,
             "sparse_kv_bytes_read tracks exact slice bytes");
      expect(after_read.sparse_kv_slices_loaded == req_pages.size() + 1U,
             "sparse_kv_slices_loaded tracks exact slice count");

      // Flip 1 byte inside slice (layer=1, page=5) on disk and verify CRC fails.
      std::filesystem::path kvsc_path;
      for (const auto &ent : std::filesystem::directory_iterator(model_subdir)) {
        if (ent.path().extension() == ".kvsc") {
          kvsc_path = ent.path();
          break;
        }
      }
      expect(!kvsc_path.empty(), "found persisted v3 .kvsc file");
      const auto needle = slice_pattern(1U, 5U);
      {
        std::fstream fs(kvsc_path,
                        std::ios::in | std::ios::out | std::ios::binary);
        expect(fs.is_open(), "opened .kvsc for bit flip");
        std::vector<std::byte> file_buf(
            static_cast<std::size_t>(std::filesystem::file_size(kvsc_path)));
        fs.read(reinterpret_cast<char *>(file_buf.data()),
                static_cast<std::streamsize>(file_buf.size()));
        const auto pos_it = std::search(file_buf.begin(), file_buf.end(),
                                        needle.begin(), needle.end());
        expect(pos_it != file_buf.end(), "located slice (1,5) in .kvsc file");
        const auto flip_off = std::distance(file_buf.begin(), pos_it) + 123;
        fs.seekp(flip_off);
        const char flipped =
            static_cast<char>(static_cast<unsigned char>(file_buf[flip_off]) ^
                              0x40U);
        fs.write(&flipped, 1);
        fs.flush();
      }
      const std::array<std::uint32_t, 1> corrupt_pg{5U};
      bool consumer_called_on_corrupt = false;
      const bool ok_corrupt = sparse->kv_reader->read_layer_pages(
          1U, corrupt_pg,
          [&](std::uint32_t, std::span<const std::byte>) {
            consumer_called_on_corrupt = true;
          });
      expect(!ok_corrupt && !consumer_called_on_corrupt,
             "1-byte flip triggers per-slice CRC32 rejection");
      tier.shutdown();
    }
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

} // namespace

int main() {
  try {
    test_page_block_roundtrip_and_crc();
    test_session_checkpoint_roundtrip_and_crc();
    test_quota_lru_eviction();
    test_orphan_cleanup_startup_and_shutdown();
    test_yarn_tier_cache_isolation();
    test_multi_volume_priority_spillover_and_quotas();
    test_cold_ttl_expiry_and_pinned_exemption();
    test_dormant_model_dir_inspect_and_reap();
    test_external_volume_unmounted_guard();
    test_session_v3_sparse_layer_major_and_crc();
    std::cout << "test_nvme_kv_tier passed\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
