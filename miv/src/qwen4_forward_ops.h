// QwenForward::Impl methods. The shared layer scheduler owns projection,
// attention, recurrent and MoE execution for every Qwen architecture.
// Geometry-agnostic across Qwen4-35B-A3B (h=2048, f=512, shared_f=512,
// hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA) and
// Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320,
// 512x10 MoE, 36L GDN + 12L QSA): uses ple.width/ple.bits directly.
void stage_ple_block_rows(const Block &block,
                          std::span<const U64> rows,
                          bool skip_advise = false) const {
  if (rows.empty())
    return;
  const auto &ple = *block.ple;
  auto *codes_buf = const_cast<MetalBuffer *>(block.codes.buffer);
  if (ple.is_row_interleaved()) {
    const U64 need_bytes = U64(rows.size()) * ple.row_bytes();
    auto dst = codes_buf->mutable_view(block.codes.offset, need_bytes);
    ple.read_rows_interleaved_into(rows, dst, skip_advise);
    return;
  }
  // Issue sorted/coalesced MADV_WILLNEED (mmap) or F_RDADVISE (pread) up front
  // so NVMe/UBC queues all random N-gram pages asynchronously in parallel.
  if (rows.size() >= 16U) {
    ple.advise_rows(rows);
  }
  const std::size_t code_bytes = std::size_t(ple.width) * ple.bits / 8U;
  const std::size_t sb_bytes = std::size_t(ple.width / 32U) * 2U;
  auto *scales_buf = const_cast<MetalBuffer *>(block.scales.buffer);
  auto *biases_buf = const_cast<MetalBuffer *>(block.biases.buffer);
#if defined(__APPLE__)
  // Parallelize chunked page-faults / pread() when staging >= 24 N-gram rows
  // (e.g., Verify T=2..8 -> 32..128 rows, or prefill) to hide SSD random read
  // latency across GCD workers while writing disjoint slices (0-bit exact).
  if (rows.size() >= 24U) {
    constexpr std::size_t kMinChunkRows = 16U;
    constexpr std::size_t kMaxWorkers = 8U;
    const std::size_t workers = std::min<std::size_t>(
        kMaxWorkers, (rows.size() + kMinChunkRows - 1U) / kMinChunkRows);
    const std::size_t chunk_rows = (rows.size() + workers - 1U) / workers;
    std::vector<std::exception_ptr> errors(workers);
    std::exception_ptr *errors_ptr = errors.data();
    const PleNgramTable *ple_ptr = &ple;
    dispatch_apply(workers,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(std::size_t w) {
                     const std::size_t begin = w * chunk_rows;
                     if (begin >= rows.size())
                       return;
                     const std::size_t count =
                         std::min(chunk_rows, rows.size() - begin);
                     try {
                       auto packed =
                           ple_ptr->read_rows(rows.subspan(begin, count));
                       codes_buf->write(std::as_bytes(std::span(packed.codes)),
                                        U64(begin) * code_bytes);
                       scales_buf->write(
                           std::as_bytes(std::span(packed.scales)),
                           U64(begin) * sb_bytes);
                       biases_buf->write(
                           std::as_bytes(std::span(packed.biases)),
                           U64(begin) * sb_bytes);
                     } catch (...) {
                       errors_ptr[w] = std::current_exception();
                     }
                   });
    for (const auto &err : errors) {
      if (err)
        std::rethrow_exception(err);
    }
    return;
  }
#endif
  auto packed = ple.read_rows(rows);
  codes_buf->write(std::as_bytes(std::span(packed.codes)));
  scales_buf->write(std::as_bytes(std::span(packed.scales)));
  biases_buf->write(std::as_bytes(std::span(packed.biases)));
}

void stage_ple(std::span<const U32> tokens, U32 position,
               Impl *state_owner = nullptr, bool skip_advise = false) {
  Impl &so = state_owner ? *state_owner : *this;
  if (!so.ple_tokens.buffer || std::ranges::none_of(blocks, [](const Block &b) {
        return b.ple && !b.ple_resident;
      }))
    return;
  const U32 context = config.ngram_size - 1;
  std::vector<U32> prior(context, U32(config.eos_token_id));
  const U32 n = std::min(position, context);
  if (n) {
    auto bytes = so.ple_tokens.buffer->view(U64(position - n) * 4, U64(n) * 4);
    std::memcpy(prior.data() + context - n, bytes.data(), bytes.size());
    auto eos =
        std::find(prior.rbegin(), prior.rend(), U32(config.eos_token_id));
    if (eos != prior.rend())
      std::fill(prior.begin(), eos.base(), U32(config.eos_token_id));
  }
  for (const auto &block : blocks) {
    if (!block.ple || block.ple_resident)
      continue;
    auto history = prior;
    auto rows = block.ple->indices(tokens, history);
    stage_ple_block_rows(block, rows, skip_advise);
  }
  const_cast<MetalBuffer *>(so.ple_tokens.buffer)
      ->write(std::as_bytes(tokens), U64(position) * 4);
}

void stage_ple_tree(std::span<const U32> tokens, std::span<const U16> parents,
                    U32 position, bool skip_advise = true) {
  if (!ple_tokens.buffer || tokens.empty() ||
      std::ranges::none_of(blocks, [](const Block &b) {
        return b.ple && !b.ple_resident;
      }))
    return;
  const U32 context = U32(config.ngram_size - 1);
  const U32 n = std::min(position, context);
  std::vector<U32> raw_prior(n);
  if (n > 0U) {
    auto bytes = ple_tokens.buffer->view(U64(position - n) * 4ULL, U64(n) * 4ULL);
    std::memcpy(raw_prior.data(), bytes.data(), bytes.size());
  }
  for (const auto &block : blocks) {
    if (!block.ple || block.ple_resident)
      continue;
    auto rows = block.ple->tree_indices(tokens, parents, raw_prior);
    stage_ple_block_rows(block, rows, skip_advise);
  }
}

void stage_ple_packed(std::span<const PackedSlotSlice> slices) {
  if (slices.empty() || std::ranges::none_of(blocks, [](const Block &b) {
        return b.ple && !b.ple_resident;
      }))
    return;
  const U32 context = U32(config.ngram_size - 1);
  const U32 eos_id = U32(config.eos_token_id);
  std::vector<std::vector<U32>> priors(slices.size(),
                                       std::vector<U32>(context, eos_id));
  U64 total_tokens = 0;
  for (std::size_t s = 0; s < slices.size(); ++s) {
    Impl &sp = *slices[s].slot_program->impl_;
    if (!sp.ple_tokens.buffer)
      return;
    const U32 pos = sp.next_position;
    const U32 n = std::min(pos, context);
    if (n) {
      auto bytes = sp.ple_tokens.buffer->view(U64(pos - n) * 4, U64(n) * 4);
      std::memcpy(priors[s].data() + context - n, bytes.data(), bytes.size());
      auto eos = std::find(priors[s].rbegin(), priors[s].rend(), eos_id);
      if (eos != priors[s].rend())
        std::fill(priors[s].begin(), eos.base(), eos_id);
    }
    total_tokens += slices[s].tokens.size();
  }
  for (const auto &block : blocks) {
    if (!block.ple || block.ple_resident)
      continue;
    const U64 heads = U64(config.ple_embed_dim / block.ple->width);
    std::vector<U64> all_rows;
    all_rows.reserve(total_tokens * heads);
    for (std::size_t s = 0; s < slices.size(); ++s) {
      auto history = priors[s];
      auto slot_rows = block.ple->indices(slices[s].tokens, history);
      all_rows.insert(all_rows.end(), slot_rows.begin(), slot_rows.end());
    }
    stage_ple_block_rows(block, all_rows);
  }
  for (std::size_t s = 0; s < slices.size(); ++s) {
    Impl &sp = *slices[s].slot_program->impl_;
    const_cast<MetalBuffer *>(sp.ple_tokens.buffer)
        ->write(std::as_bytes(slices[s].tokens), U64(sp.next_position) * 4);
  }
}

struct PleShardDescGpu {
  U64 first_row = 0;
  U64 end_row = 0;
  U64 code_offset = 0;
  U64 scale_offset = 0;
  U64 bias_offset = 0;
  U32 code_seg = 0;
  U32 scale_seg = 0;
  U32 bias_seg = 0;
  U32 pad = 0;
};
static_assert(sizeof(PleShardDescGpu) == 56);

struct PleInterleavedShardDescGpu {
  U64 first_row = 0;
  U64 end_row = 0;
  U64 data_offset = 0;
  U32 data_seg = 0;
  U32 pad = 0;
};
static_assert(sizeof(PleInterleavedShardDescGpu) == 32);

static constexpr std::size_t kPleMaxSegmentsPerDispatch = 20u;
struct PleResidentBatch {
  U64 first_row = 0;
  U64 end_row = 0;
  U32 num_shards = 0;
  Ref descs{};
  std::array<Ref, kPleMaxSegmentsPerDispatch> segs{};
};
std::unordered_map<U32, std::vector<PleResidentBatch>> ple_resident_batches_;
std::vector<std::unique_ptr<MetalBuffer>> ple_desc_buffers_;

static constexpr U32 kHcSyncSlotCount = 128u;
static constexpr U64 kHcSyncSlotBytes = 64ULL;
std::unique_ptr<MetalBuffer> hc_sync_buf_;
std::unique_ptr<MetalBuffer> hc_normed_fwht_buf_;
U32 hc_sync_slot_cursor_ = 0u;
std::optional<bool> hc_all_t512_supported_;
std::optional<bool> hc_all_mivfp4_t512_supported_;
std::optional<bool> hc_all_mivfp4_bt_t512_supported_;
std::optional<bool> hc_all_q8_bt_t512_supported_;
std::optional<bool> hc_down_mivfp4_bt_supported_;

enum class HcT1Mode : U32 { FusedT512 = 0u, SplitHiOcc = 1u };

static HcT1Mode hc_t1_mode() noexcept {
  if (const char *env = std::getenv("OMLX_M5_HC_MODE");
      env != nullptr && std::string_view(env) == "split_hiocc") {
    return HcT1Mode::SplitHiOcc;
  }
  return HcT1Mode::FusedT512;
}

static bool hc_all_bt_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_ALL_BT");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_T512");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

static bool hc_mivfp4_fused_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_MIVFP4_FUSED");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

static bool hc_up_mix_bt_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_BT");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

static bool hc_80tg_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_80TG");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

const char *hc_fn_suffix() const noexcept {
  return (h == 2048U && U32(config.hc_lowrank) == 256U) ? "_h2048_r256" : "";
}

std::string hc_fn(std::string_view base) const {
  return std::string(base) + hc_fn_suffix();
}

bool hc_geom_supported() const noexcept {
  const U32 rank = U32(config.hc_lowrank);
  return config.hc_count == 4 &&
         ((h == 2560U && rank == 320U) || (h == 2048U && rank == 256U));
}

// [MODEL:Qwen3.8-Flash-Next] Disable toggle for fused 0-ULP 4-stream hc_dst mean tap.
static bool hc_mean_tap_fuse_disabled() noexcept {
  const char *v = std::getenv("OMLX_M5_DISABLE_HC_MEAN_TAP_FUSE");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool dflash2_use_post_ple_l1_tap() const noexcept {
  if (const char *env = std::getenv("OMLX_M5_QWEN4_DFLASH2_TAP_MODE");
      env != nullptr && *env != '\0') {
    const std::string_view sv(env);
    if (sv == "post_ple_l_plus_1" || sv == "post_ple_attn_hc_read" ||
        sv == "attn_hc_read_l_plus_1" || sv == "l_plus_1") {
      return true;
    }
    if (sv == "hc_stream_mean" || sv == "hc_mean" || sv == "stream_mean") {
      return false;
    }
  }
  if (prefill_options_.dflash2_qwen4_tap_mode == 2U) {
    return true;
  }
  if (prefill_options_.dflash2_qwen4_tap_mode == 1U) {
    return false;
  }
  // Auto route by DFlash2 draft training contract:
  // - [MODEL:Qwen4-35B-A3B] (h==2048, num_experts==256): SpecForge / SGLang PR #55681 L+1 post-PLE attn_hc_read tap
  // - Qwen3.8-Flash-Next (h==2560, num_experts==512): incoai layer-end 4-stream HC mean capture
  return h == 2048U && config.num_experts == 256;
}

bool hc_all_t512_eligible() {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_T512");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (!hc_all_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = hc_fn("qwen4_hc_all_q8_t512");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    hc_all_t512_supported_ = (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *hc_all_t512_supported_;
}

bool hc_all_mivfp4_t512_eligible() {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_T512");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (!hc_all_mivfp4_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = hc_fn("qwen4_hc_all_mivfp4_t512");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    hc_all_mivfp4_t512_supported_ =
        (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *hc_all_mivfp4_t512_supported_;
}

bool hc_all_mivfp4_bt_t512_eligible() {
  if (!hc_all_bt_enabled()) {
    return false;
  }
  if (!hc_all_mivfp4_bt_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const bool icb = context.capabilities().profile.compute_icb_eligible;
    const std::string fn_fwht = hc_fn("qwen4_hc_all_mivfp4_fwht_bt_t512");
    const std::string fn_mix = hc_fn("qwen4_hc_all_mivfp4_bt_t512");
    const auto p_fwht = context.warmup_pipeline(
        {.key = "qwen.forward." + fn_fwht,
         .library_key = lib_key,
         .function_name = fn_fwht,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers = icb});
    const auto p_mix = context.warmup_pipeline(
        {.key = "qwen.forward." + fn_mix,
         .library_key = lib_key,
         .function_name = fn_mix,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers = icb});
    hc_all_mivfp4_bt_t512_supported_ =
        (p_fwht.max_threads_per_threadgroup >= 512ULL &&
         p_mix.max_threads_per_threadgroup >= 512ULL);
  }
  return *hc_all_mivfp4_bt_t512_supported_;
}

bool hc_all_q8_bt_t512_eligible() {
  if (!hc_all_bt_enabled()) {
    return false;
  }
  if (!hc_all_q8_bt_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = hc_fn("qwen4_hc_all_q8_bt_t512");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    hc_all_q8_bt_t512_supported_ =
        (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *hc_all_q8_bt_t512_supported_;
}

bool hc_down_mivfp4_bt_eligible() {
  if (!hc_up_mix_bt_enabled()) {
    return false;
  }
  if (!hc_down_mivfp4_bt_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = hc_fn("qwen4_hc_down_inject_mivfp4_bt");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    hc_down_mivfp4_bt_supported_ =
        (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *hc_down_mivfp4_bt_supported_;
}

static U32 hc_all_physical_gpu_cores() noexcept {
#if defined(__APPLE__)
  static const U32 cached = []() noexcept -> U32 {
    CFMutableDictionaryRef matching = IOServiceMatching("AGXAccelerator");
    if (!matching)
      return 0u;
    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) !=
        KERN_SUCCESS)
      return 0u;
    U32 cores = 0u;
    while (io_object_t service = IOIteratorNext(iter)) {
      CFTypeRef prop = IORegistryEntryCreateCFProperty(
          service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (prop) {
        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
          int val = 0;
          if (CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberIntType,
                               &val) &&
              val > 0) {
            cores = static_cast<U32>(val);
          }
        }
        CFRelease(prop);
      }
      IOObjectRelease(service);
      if (cores > 0u)
        break;
    }
    IOObjectRelease(iter);
    return cores;
  }();
  return cached;
#else
  return 0u;
#endif
}

static U32 hc_all_select_grid_tgs(U32 configured_cores,
                                  U32 max_blks = 80u) noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_FUSED_ALL");
      env != nullptr && std::string_view(env) == "1") {
    return 0u;
  }
  const U32 phys = hc_all_physical_gpu_cores();
  return detail::forward::hc_all_select_grid_tgs_for_cores(
      phys, configured_cores, max_blks);
}

Ref ensure_hc_sync_buf() {
  if (!hc_sync_buf_) {
    auto buf = std::make_unique<MetalBuffer>(
        context.make_buffer(U64(kHcSyncSlotCount) * kHcSyncSlotBytes));
    buf->zero();
    hc_sync_buf_ = std::move(buf);
  }
  return Ref{hc_sync_buf_.get(), 0, hc_sync_buf_->size()};
}

Ref ensure_hc_normed_fwht_buf(U32 w) {
  // [MODEL:Qwen4-35B-A3B] Size HC pre-FWHT scratch to 64 rows for B=4..8 DFlash2 packed verify (M<=64).
  const U64 need = 64ULL * U64(w) * 2ULL;
  if (!hc_normed_fwht_buf_ || hc_normed_fwht_buf_->size() < need) {
    hc_normed_fwht_buf_ =
        std::make_unique<MetalBuffer>(context.make_private_buffer(need));
  }
  return Ref{hc_normed_fwht_buf_.get(), 0, hc_normed_fwht_buf_->size()};
}

const std::vector<PleResidentBatch> &get_ple_resident_batches(const Block &b) {
  if (const auto it = ple_resident_batches_.find(b.layer_index);
      it != ple_resident_batches_.end())
    return it->second;
  const auto &table = *b.ple;
  std::vector<PleResidentBatch> batches;
  std::size_t idx = 0;
  while (idx < table.shards.size()) {
    std::vector<const MetalBuffer *> unique_bufs;
    std::vector<PleShardDescGpu> split_descs;
    std::vector<PleInterleavedShardDescGpu> row_descs;
    const auto find_or_add = [&](const MetalBuffer *buf) -> std::optional<U32> {
      for (std::size_t k = 0; k < unique_bufs.size(); ++k)
        if (unique_bufs[k] == buf)
          return static_cast<U32>(k);
      if (unique_bufs.size() >= kPleMaxSegmentsPerDispatch)
        return std::nullopt;
      unique_bufs.push_back(buf);
      return static_cast<U32>(unique_bufs.size() - 1);
    };
    const U64 batch_first = table.shards[idx].first_row;
    U64 batch_end = batch_first;
    const auto &ple_w = ple_weights_for(table);
    const bool interleaved = table.is_row_interleaved();
    while (idx < table.shards.size()) {
      const auto &shard = table.shards[idx];
      const auto view = ple_w.parent_view(shard.object_id);
      if (interleaved) {
        const Ref d_ref = plane(view, "data");
        const auto d_seg = find_or_add(d_ref.buffer);
        if (!d_seg)
          break;
        row_descs.push_back({.first_row = shard.first_row,
                             .end_row = shard.end_row,
                             .data_offset = d_ref.offset,
                             .data_seg = *d_seg,
                             .pad = 0u});
      } else {
        const Ref c_ref = plane(view, table.bits == 4 ? "base_code" : "code");
        const Ref s_ref = plane(view, "scale");
        const Ref b_ref = plane(view, "bias");
        const std::size_t saved_bufs = unique_bufs.size();
        const auto c_seg = find_or_add(c_ref.buffer);
        const auto s_seg = c_seg ? find_or_add(s_ref.buffer) : std::nullopt;
        const auto b_seg = s_seg ? find_or_add(b_ref.buffer) : std::nullopt;
        if (!b_seg) {
          unique_bufs.resize(saved_bufs);
          break;
        }
        split_descs.push_back({.first_row = shard.first_row,
                               .end_row = shard.end_row,
                               .code_offset = c_ref.offset,
                               .scale_offset = s_ref.offset,
                               .bias_offset = b_ref.offset,
                               .code_seg = *c_seg,
                               .scale_seg = *s_seg,
                               .bias_seg = *b_seg,
                               .pad = 0u});
      }
      batch_end = shard.end_row;
      ++idx;
    }
    const std::size_t desc_count =
        interleaved ? row_descs.size() : split_descs.size();
    if (desc_count == 0)
      throw std::logic_error("PLE shard exceeds per-dispatch segment limit");
    auto desc_buf = std::make_unique<MetalBuffer>(
        interleaved ? context.upload(std::as_bytes(std::span(row_descs)))
                    : context.upload(std::as_bytes(std::span(split_descs))));
    PleResidentBatch batch{};
    batch.first_row = batch_first;
    batch.end_row = batch_end;
    batch.num_shards = static_cast<U32>(desc_count);
    batch.descs = Ref{desc_buf.get(), 0, desc_buf->size()};
    for (std::size_t k = 0; k < kPleMaxSegmentsPerDispatch; ++k) {
      batch.segs[k] = k < unique_bufs.size()
                          ? Ref{unique_bufs[k], 0, unique_bufs[k]->size()}
                          : zero;
    }
    ple_desc_buffers_.push_back(std::move(desc_buf));
    batches.push_back(std::move(batch));
  }
  return ple_resident_batches_.emplace(b.layer_index, std::move(batches))
      .first->second;
}

void hc_norm(Encoder &e, Ref x, const MaterializedWeightView &weight, Ref out,
             std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity),
            streams = U32(config.hc_count);
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{0U};
  const U32 tg_w = (h >= 256U) ? 256U : 32U;
  auto &d = e.emit("qwen_forward", "qwen4_group_norm",
                   {.width = tg_w, .height = U64(t) * streams}, {.width = tg_w},
                   {x, direct(weight, U64(h) * streams), out});
  e.dynamic(d, 3, words({t, h, streams, word(float(config.rms_norm_eps))}),
            tok_w0);
}

void hc_read(Encoder &e, const MaterializedWeightView &nw,
             const MaterializedWeightView &down,
             const MaterializedWeightView &up_w,
             const MaterializedWeightView *injection, bool deferred = false,
             bool use_w4a8 = false, bool *hc_in_up = nullptr,
             U32 *inj_slot = nullptr, std::optional<U32> explicit_t = {},
             Ref custom_hc_in = {},
             std::optional<bool> mix_a8_fwht = std::nullopt,
             Ref tap_features = {}, U32 tap_count = 0u,
             std::optional<U32> tap_index = std::nullopt,
             bool *tap_fused_out = nullptr) {
  if (tap_fused_out != nullptr) {
    *tap_fused_out = false;
  }
  const U32 t = explicit_t.value_or(e.profile.capacity),
            streams = config.hc_count, w = h * streams,
            rank = config.hc_lowrank;
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{0U};
  const auto is_hc_nax_v2 = [](const MaterializedWeightView &v) {
    return v.format == "oq_affine_q8_g64_bf16_v1" &&
           v.layout == "oq_nax_lane_g64_v2" && !v.has_fwht64();
  };
  const auto is_hc_mivfp4_v2 = [](const MaterializedWeightView &v) {
    return v.format == "mivfp4_gauss_g64_s16_v1" &&
           v.layout == "mivfp4_nax_lane_g64_v2";
  };
  const auto q8_eligible = [&](const MaterializedWeightView &v) {
    return (v.format == "oq_affine_q8_g64_bf16_v1" &&
            v.layout == "oq_rowsplit_k128_v1" && !v.has_fwht64()) ||
           is_hc_nax_v2(v);
  };
  const auto down_up_eligible = [&](const MaterializedWeightView &v) {
    return q8_eligible(v) || is_hc_mivfp4_v2(v);
  };
  const auto eff_k = [](const MaterializedWeightView &v) {
    return v.padded_k ? v.padded_k : v.in_features;
  };
  const auto hc_code = [&](const MaterializedWeightView &v) {
    return plane(v, (is_hc_nax_v2(v) || is_hc_mivfp4_v2(v)) ? "nax_codes"
                                                            : "code");
  };
  const auto hc_scale = [&](const MaterializedWeightView &v) {
    if (is_hc_mivfp4_v2(v))
      return plane(v, "nax_ms");
    return plane(v, is_hc_nax_v2(v) ? "nax_sb" : "scale");
  };
  const auto hc_bias = [&](const MaterializedWeightView &v) {
    if (is_hc_mivfp4_v2(v))
      return plane(v, "nax_ms");
    return plane(v, is_hc_nax_v2(v) ? "nax_sb" : "bias");
  };
  const bool down_mivfp4 = is_hc_mivfp4_v2(down);
  const bool up_mivfp4 = is_hc_mivfp4_v2(up_w);
  const bool any_mivfp4 = down_mivfp4 || up_mivfp4;
  // [MODEL:Qwen4-35B-A3B] Keep M<=64 non-W4A8 MIVFP4 packed verify on 8-row chunked bt HC kernels.
  // [MODEL:Qwen3.8-Flash-Next] Also unlock M<=64 non-W4A8 MIVFP4 bt HC kernels for H=2560, R=320.
  const bool fused_hc =
      (t <= 24 ||
       (t <= 64 && !use_w4a8 &&
        (!any_mivfp4 || (h == 2048U && rank == 256U) ||
         (h == 2560U && rank == 320U)))) &&
      hc_geom_supported() &&
      (!any_mivfp4 || hc_mivfp4_fused_enabled()) && down_up_eligible(down) &&
      down_up_eligible(up_w) && down.in_features == w &&
      down.row_count == rank && eff_k(down) == w && up_w.in_features == rank &&
      up_w.row_count == w && eff_k(up_w) % 64 == 0 &&
      (!up_mivfp4 || eff_k(up_w) == rank) &&
      (!injection ||
       (q8_eligible(*injection) && injection->in_features == w &&
        injection->row_count == streams && eff_k(*injection) == w));
  const bool can_fuse_norm =
      fused_hc &&
      ((!deferred && !injection) ||
       (hc_in_up != nullptr && inj_slot != nullptr &&
        hc_inject.bytes >= mul(U64(t) * streams * 2ULL, 2ULL)));
  if (can_fuse_norm) {
    const auto &inj = injection ? *injection : down;
    const U32 flags = U32(is_hc_nax_v2(down)) |
                      (U32(is_hc_nax_v2(inj)) << 1u) |
                      (U32(is_hc_nax_v2(up_w)) << 2u) |
                      (U32(down_mivfp4) << 3u) | (U32(up_mivfp4) << 4u) |
                      (U32(down.has_fwht64()) << 5u) |
                      (U32(up_w.has_fwht64()) << 6u);
    const bool src_is_up = (hc_in_up != nullptr) ? *hc_in_up : false;
    const Ref hc_src =
        custom_hc_in.buffer ? custom_hc_in : (src_is_up ? hc_up : hc_hidden);
    const Ref hc_dst = src_is_up ? hc_hidden : hc_up;
    const U32 cur_inj = (inj_slot != nullptr) ? *inj_slot : 0u;
    const U32 next_inj = cur_inj ^ 1u;
    const U32 inj_in_off = cur_inj * t * streams;
    const U32 inj_out_off = next_inj * t * streams;
    const U32 max_blks_t512 =
        (h == 2048U && rank == 256U && hc_80tg_enabled()) ? 80u : (rank / 4u);
    if (t == 1u && hc_t1_mode() == HcT1Mode::SplitHiOcc) {
      auto &d = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_norm_down_inject_mivfp4_t160"),
          {.width = 32, .height = U64(rank / 2u) * 8ULL, .depth = 1},
          {.width = 32, .height = 8},
          {hc_src, delta, direct(nw, w), hc_dst, hc_normed, hc_code(down),
           hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
           hc_bias(inj), hc_down, hc_inject});
      e.dynamic(d, 13,
                words({t, U32(injection != nullptr), U32(deferred),
                       flags & 0x2Bu, inj_in_off, inj_out_off,
                       word(float(config.rms_norm_eps)), 0u}),
                tok_w0);
      if (deferred && hc_in_up != nullptr)
        *hc_in_up = !src_is_up;
      if (injection != nullptr && inj_slot != nullptr)
        *inj_slot = next_inj;
      auto &up = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_up_mix_mivfp4_t320"),
          {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = 1},
          {.width = 32, .height = 4},
          {hc_normed, hc_down, hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
           norm});
      e.dynamic(
          up, 6,
          words({t, U32(injection != nullptr), U32(eff_k(up_w)), flags}),
          tok_w0);
      return;
    }
    // Dual-model HC gating contract (keep aligned during Qwen4-35B-A3B merges):
    // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4,
    //   hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA): hits fused_hc above
    //   (streams==4, h==2560, rank==320). In MIVFP4e-P3 all 96 HC layers have
    //   MIVFP4+FWHT64 down/up with 4-row oq_rowsplit_k128_v1 block_inject_weight
    //   (q8_eligible == true, is_hc_nax_v2 == false), so pure_miv_fwht accepts
    //   any q8_eligible(*injection) and bt_t512 covers T=2..8 (B=2 MTP verify
    //   4+3 / 4+4) in 1 dispatch instead of 3x96 = 288 dispatches.
    // - Qwen4-35B-A3B (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256,
    //   256x8 MoE, 30L GDN + 10L QSA): excluded from this h==2560/rank==320
    //   block by fused_hc (uses its own h=2048/rank=256 path on main).
    const bool pure_miv_fwht =
        down_mivfp4 && up_mivfp4 && down.has_fwht64() && up_w.has_fwht64() &&
        (!injection || q8_eligible(*injection));
    // [MODEL:Qwen4-35B-A3B] Route 48/81 mixed (MIVFP4+FWHT64 down, Q8 oq_nax_lane_g64_v2 no-FWHT up)
    // HC modules to dedicated <=62-GPR branch-free t512 / bt_t512 kernels and fuse post-PLE DFlash2 taps.
    const bool is_qwen4_35b_a3b =
        config.is_qwen4_exp && h == 2048U && config.num_experts == 256U;
    const bool mixed_miv_fwht_down_q8_nax_up =
        is_qwen4_35b_a3b && rank == 256U && down_mivfp4 && down.has_fwht64() &&
        !up_mivfp4 && !up_w.has_fwht64() && is_hc_nax_v2(up_w) &&
        (!injection || q8_eligible(*injection));
    const bool can_fuse_tap_base =
        is_qwen4_35b_a3b && rank == 256U &&
        (pure_miv_fwht || mixed_miv_fwht_down_q8_nax_up) &&
        tap_index.has_value() && tap_count > 0u && tap_count <= 255u &&
        *tap_index < tap_count && tap_features.buffer != nullptr &&
        tap_features.bytes >= mul(U64(t) * U64(tap_count) * U64(h), 2ULL);
    // [MODEL:Qwen3.8-Flash-Next] Fuse 0-ULP 4-stream hc_dst mean tap into layer L+1
    // attn_hc_read (-10 dispatches, -10 barriers on T=1..8 decode/verify).
    const bool is_qwen38_flash_next =
        config.is_qwen4_exp && h == 2560U && config.num_experts == 512U;
    const bool can_fuse_mean_tap_base =
        is_qwen38_flash_next && rank == 320U && streams == 4U &&
        !dflash2_use_post_ple_l1_tap() && !hc_mean_tap_fuse_disabled() &&
        pure_miv_fwht && tap_index.has_value() && tap_count > 0u &&
        tap_count <= 255u && *tap_index < tap_count &&
        tap_features.buffer != nullptr &&
        tap_features.bytes >= mul(U64(t) * U64(tap_count) * U64(h), 2ULL);
    const U32 tap_flags =
        (can_fuse_tap_base || can_fuse_mean_tap_base)
            ? (0x8000u | ((tap_count & 0xFFu) << 16u) |
               ((*tap_index & 0xFFu) << 24u))
            : 0u;
    // T == 1: 1-dispatch coherent mega-kernel (default fused_t512).
    const bool use_t512 =
        (t == 1u) ? (any_mivfp4 || hc_all_t512_eligible()) : false;
    const U32 all_tgs =
        (t == 1u && (!deferred || hc_src.buffer != hc_dst.buffer))
            ? hc_all_select_grid_tgs(silicon_tuning.gpu_cores,
                                     use_t512 ? max_blks_t512 : (rank / 4u))
            : 0u;
    if (all_tgs > 0u && (!any_mivfp4 || hc_all_mivfp4_t512_eligible())) {
      const U32 sync_slot = (hc_sync_slot_cursor_++) & (kHcSyncSlotCount - 1u);
      const std::string tap_t512_fn =
          can_fuse_mean_tap_base
              ? hc_fn("qwen4_hc_all_mivfp4_fwht_mean_tap_t512")
              : hc_fn(pure_miv_fwht ? "qwen4_hc_all_mivfp4_fwht_tap_t512"
                                    : "qwen4_hc_all_mivfp4_down_q8_up_tap_t512");
      const bool fuse_t512_tap =
          (can_fuse_tap_base || can_fuse_mean_tap_base) &&
          has_optional_kernel("qwen_forward", tap_t512_fn);
      const std::string mixed_t512_fn =
          hc_fn("qwen4_hc_all_mivfp4_down_q8_up_t512");
      const std::string all_fn =
          fuse_t512_tap
              ? tap_t512_fn
              : (pure_miv_fwht
                     ? hc_fn("qwen4_hc_all_mivfp4_fwht_t512")
                     : ((mixed_miv_fwht_down_q8_nax_up &&
                         has_optional_kernel("qwen_forward", mixed_t512_fn))
                            ? mixed_t512_fn
                            : hc_fn(any_mivfp4
                                        ? "qwen4_hc_all_mivfp4_t512"
                                        : (use_t512 ? "qwen4_hc_all_q8_t512"
                                                    : "qwen4_hc_all_q8"))));
      const U64 tg_sgs = use_t512 ? 16ULL : 8ULL;
      const auto params_words = words(
          {t, U32(injection != nullptr), U32(deferred),
           flags | (fuse_t512_tap ? tap_flags : 0u), U32(eff_k(up_w)), all_tgs,
           inj_in_off, inj_out_off, word(float(config.rms_norm_eps)),
           sync_slot});
      if (fuse_t512_tap) {
        auto &all = e.emit(
            "qwen_forward", all_fn,
            {.width = 32, .height = U64(all_tgs) * tg_sgs, .depth = 1},
            {.width = 32, .height = tg_sgs},
            {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
             hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
             hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
             hc_down, hc_inject, norm, ensure_hc_sync_buf(), tap_features});
        e.dynamic(all, 18, params_words, tok_w0);
        if (tap_fused_out != nullptr)
          *tap_fused_out = true;
      } else {
        auto &all = e.emit(
            "qwen_forward", all_fn,
            {.width = 32, .height = U64(all_tgs) * tg_sgs, .depth = 1},
            {.width = 32, .height = tg_sgs},
            {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
             hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
             hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
             hc_down, hc_inject, norm, ensure_hc_sync_buf()});
        e.dynamic(all, 17, params_words, tok_w0);
      }
      if (deferred && hc_in_up != nullptr)
        *hc_in_up = !src_is_up;
      if (injection != nullptr && inj_slot != nullptr)
        *inj_slot = next_inj;
      return;
    }
    // Pulled-forward P5c: 1-dispatch weight-reusing bt_t512.
    // [MODEL:Qwen4-35B-A3B] Lift H=2048, R=256 bt_t512 cap from 6 to 8 rows so DFlash2 K=7 verify (M=8) stays on 1-dispatch bt_t512 (-162 dispatches/verify).
    const U32 all_bt_max_rows =
        (h == 2048U && rank == 256U) ? (config.is_qwen4_exp ? 8u : 6u) : 8u;
    const U32 all_bt_tgs =
        (t >= 2u && t <= all_bt_max_rows &&
          (!deferred || hc_src.buffer != hc_dst.buffer) &&
          hc_all_bt_enabled())
            ? hc_all_select_grid_tgs(silicon_tuning.gpu_cores, max_blks_t512)
            : 0u;
    if (all_bt_tgs > 0u && (any_mivfp4 ? hc_all_mivfp4_bt_t512_eligible()
                                       : hc_all_q8_bt_t512_eligible())) {
      const U32 sync_slot = (hc_sync_slot_cursor_++) & (kHcSyncSlotCount - 1u);
      // [MODEL:Qwen3.8-Flash-Next] Prefer MaxRows=4 low-SRAM/low-GPR specialization for T==2..4.
      const bool use_flash_hc_bt4 =
          is_qwen38_flash_next && rank == 320U && pure_miv_fwht && t >= 2u &&
          t <= 4u &&
          !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_FLASH_HC_BT4");
      const std::string tap_bt4_fn =
          "qwen4_hc_all_mivfp4_fwht_mean_tap_bt4_t512";
      const std::string bt4_fn = "qwen4_hc_all_mivfp4_fwht_bt4_t512";
      const std::string tap_bt_fn =
          can_fuse_mean_tap_base
              ? ((use_flash_hc_bt4 &&
                  has_optional_kernel("qwen_forward", tap_bt4_fn))
                     ? tap_bt4_fn
                     : hc_fn("qwen4_hc_all_mivfp4_fwht_mean_tap_bt_t512"))
              : hc_fn(pure_miv_fwht
                          ? "qwen4_hc_all_mivfp4_fwht_tap_bt_t512"
                          : "qwen4_hc_all_mivfp4_down_q8_up_tap_bt_t512");
      const bool fuse_bt_tap =
          (can_fuse_tap_base || can_fuse_mean_tap_base) &&
          has_optional_kernel("qwen_forward", tap_bt_fn);
      const std::string mixed_bt_fn =
          hc_fn("qwen4_hc_all_mivfp4_down_q8_up_bt_t512");
      const std::string bt_fn =
          fuse_bt_tap
              ? tap_bt_fn
              : (pure_miv_fwht
                     ? ((use_flash_hc_bt4 &&
                         has_optional_kernel("qwen_forward", bt4_fn))
                            ? bt4_fn
                            : hc_fn("qwen4_hc_all_mivfp4_fwht_bt_t512"))
                     : ((mixed_miv_fwht_down_q8_nax_up &&
                         has_optional_kernel("qwen_forward", mixed_bt_fn))
                            ? mixed_bt_fn
                            : hc_fn(any_mivfp4 ? "qwen4_hc_all_mivfp4_bt_t512"
                                               : "qwen4_hc_all_q8_bt_t512")));
      const Ref hc_fwht =
          down.has_fwht64() ? ensure_hc_normed_fwht_buf(w) : hc_normed;
      const auto bt_words = words(
          {t, U32(injection != nullptr), U32(deferred),
           flags | (fuse_bt_tap ? tap_flags : 0u), U32(eff_k(up_w)), all_bt_tgs,
           inj_in_off, inj_out_off, word(float(config.rms_norm_eps)),
           sync_slot});
      // [MODEL:Qwen3.8-Flash-Next] Prefer NAX BM=8 1-dispatch HC mega-kernel for T==2..8.
      const bool use_flash_hc_nax_bm8 =
          is_qwen38_flash_next && rank == 320U && pure_miv_fwht && t >= 2u &&
          t <= 8u && hc_fwht.bytes >= 208896ULL &&
          (!can_fuse_tap_base || can_fuse_mean_tap_base) &&
          e.metal_context().capabilities().device.nax_i8_fp8_layout_available &&
          !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_FLASH_HC_NAX_BM8");
      const char *nax_hc_fn =
          can_fuse_mean_tap_base
              ? "omlx_m5_qwen4_hc_all_mivfp4_fwht_mean_tap_nax_bm8_t256"
              : "omlx_m5_qwen4_hc_all_mivfp4_fwht_nax_bm8_t256";
      // [MODEL:Qwen4-35B-A3B] NAX BM=8 1-dispatch HC mega-kernel for H=2048, R=256, T=2..8.
      const bool use_q4_35b_hc_nax_bm8 =
          is_qwen4_35b_a3b && rank == 256U &&
          (pure_miv_fwht || mixed_miv_fwht_down_q8_nax_up) && t >= 2u &&
          t <= 8u && hc_fwht.bytes >= 165888ULL &&
          e.metal_context().capabilities().device.nax_i8_fp8_layout_available &&
          !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_Q4_S9_HC_NAX_BM8");
      const char *q4_nax_hc_fn_base =
          pure_miv_fwht
              ? (can_fuse_tap_base
                     ? "omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm8_t256"
                     : "omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm8_t256")
              : (can_fuse_tap_base
                     ? "omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm8_t256"
                     : "omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm8_t256");
      const std::string q4_nax_hc_fn_r6 = std::string(q4_nax_hc_fn_base) + "_r6";
      const U32 q4_r6_probe_tgs_bm8 =
          hc_all_select_grid_tgs(silicon_tuning.gpu_cores, 80u);
      const bool use_q4_r6_hc_bm8 =
          detail::forward::q4_s10_r6_attn_opt_enabled() &&
          detail::forward::hc_nax_r6_grid_eligible(q4_r6_probe_tgs_bm8) &&
          has_optional_kernel("affine_nax", q4_nax_hc_fn_r6);
      const std::string q4_nax_hc_fn =
          use_q4_r6_hc_bm8 ? q4_nax_hc_fn_r6 : std::string(q4_nax_hc_fn_base);
      if (use_flash_hc_nax_bm8 &&
          has_optional_kernel("affine_nax", nax_hc_fn)) {
        if (can_fuse_mean_tap_base) {
          auto &all = e.emit(
              "affine_nax", nax_hc_fn,
              {.width = 32, .height = U64(all_bt_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht, tap_features});
          e.dynamic(all, 20, bt_words, tok_w0);
          if (tap_fused_out != nullptr)
            *tap_fused_out = true;
        } else {
          auto &all = e.emit(
              "affine_nax", nax_hc_fn,
              {.width = 32, .height = U64(all_bt_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht});
          e.dynamic(all, 19, bt_words, tok_w0);
        }
      } else if (use_q4_35b_hc_nax_bm8 &&
                 has_optional_kernel("affine_nax", q4_nax_hc_fn)) {
        const U32 nax_q4_tgs = hc_all_select_grid_tgs(
            silicon_tuning.gpu_cores, use_q4_r6_hc_bm8 ? 80u : 64u);
        const auto nax_q4_words = words(
            {t, U32(injection != nullptr), U32(deferred),
             flags | (can_fuse_tap_base ? tap_flags : 0u), U32(eff_k(up_w)),
             nax_q4_tgs, inj_in_off, inj_out_off,
             word(float(config.rms_norm_eps)), sync_slot});
        if (can_fuse_tap_base) {
          auto &all = e.emit(
              "affine_nax", q4_nax_hc_fn,
              {.width = 32, .height = U64(nax_q4_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht, tap_features});
          e.dynamic(all, 20, nax_q4_words, tok_w0);
          if (tap_fused_out != nullptr)
            *tap_fused_out = true;
        } else {
          auto &all = e.emit(
              "affine_nax", q4_nax_hc_fn,
              {.width = 32, .height = U64(nax_q4_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht});
          e.dynamic(all, 19, nax_q4_words, tok_w0);
        }
      } else if (fuse_bt_tap) {
        auto &all = e.emit(
            "qwen_forward", bt_fn,
            {.width = 32, .height = U64(all_bt_tgs) * 16ULL, .depth = 1},
            {.width = 32, .height = 16},
            {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
             hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
             hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
             hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed, hc_fwht,
             tap_features});
        e.dynamic(all, 20, bt_words, tok_w0);
        if (tap_fused_out != nullptr)
          *tap_fused_out = true;
      } else {
        auto &all = e.emit(
            "qwen_forward", bt_fn,
            {.width = 32, .height = U64(all_bt_tgs) * 16ULL, .depth = 1},
            {.width = 32, .height = 16},
            {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
             hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
             hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
             hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
             hc_fwht});
        e.dynamic(all, 19, bt_words, tok_w0);
      }
      if (deferred && hc_in_up != nullptr)
        *hc_in_up = !src_is_up;
      if (injection != nullptr && inj_slot != nullptr)
        *inj_slot = next_inj;
      return;
    }
    // [MODEL:Qwen3.8-Flash-Next] WI6.8a: 1-dispatch NAX BM=16 HC mega-kernel for T=9..16.
    const bool use_flash_hc_nax_bm16 =
        is_qwen38_flash_next && rank == 320U && pure_miv_fwht && t >= 9u &&
        t <= 16u && (!deferred || hc_src.buffer != hc_dst.buffer) &&
        hc_all_bt_enabled() && hc_all_mivfp4_bt_t512_eligible() &&
        (!can_fuse_tap_base || can_fuse_mean_tap_base) &&
        e.metal_context().capabilities().device.nax_i8_fp8_layout_available &&
        !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_FLASH_HC_NAX_BM8") &&
        !detail::forward::fn_s6_m16_hc_disabled();
    if (use_flash_hc_nax_bm16) {
      const char *nax_hc_bm16_fn =
          can_fuse_mean_tap_base
              ? "omlx_m5_qwen4_hc_all_mivfp4_fwht_mean_tap_nax_bm16_t256"
              : "omlx_m5_qwen4_hc_all_mivfp4_fwht_nax_bm16_t256";
      const Ref hc_fwht =
          down.has_fwht64() ? ensure_hc_normed_fwht_buf(w) : hc_normed;
      if (hc_fwht.bytes >= 414720ULL &&
          has_optional_kernel("affine_nax", nax_hc_bm16_fn)) {
        const U32 bm16_tgs =
            hc_all_select_grid_tgs(silicon_tuning.gpu_cores, max_blks_t512);
        const U32 sync_slot = (hc_sync_slot_cursor_++) & (kHcSyncSlotCount - 1u);
        const auto bm16_words = words(
            {t, U32(injection != nullptr), U32(deferred),
             flags | (can_fuse_mean_tap_base ? tap_flags : 0u),
             U32(eff_k(up_w)), bm16_tgs, inj_in_off, inj_out_off,
             word(float(config.rms_norm_eps)), sync_slot});
        if (can_fuse_mean_tap_base) {
          auto &all = e.emit(
              "affine_nax", nax_hc_bm16_fn,
              {.width = 32, .height = U64(bm16_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht, tap_features});
          e.dynamic(all, 20, bm16_words, tok_w0);
          if (tap_fused_out != nullptr)
            *tap_fused_out = true;
        } else {
          auto &all = e.emit(
              "affine_nax", nax_hc_bm16_fn,
              {.width = 32, .height = U64(bm16_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht});
          e.dynamic(all, 19, bm16_words, tok_w0);
        }
        if (deferred && hc_in_up != nullptr)
          *hc_in_up = !src_is_up;
        if (injection != nullptr && inj_slot != nullptr)
          *inj_slot = next_inj;
        return;
      }
    }
    // [MODEL:Qwen4-35B-A3B] Stage 5A (P1-2) & Stage 5.5 (Step 3.3 R3B):
    // NAX 1-dispatch HC mega-kernel for T=9..32:
    //   - T=9..16: true BM=16 (1x weight read, 0 extra barriers; rollback OMLX_M5_DISABLE_Q4_S10_HC_NAX_BM16=1)
    //   - T=17..32 (or BM16 rollback): chunked BM=32
    const bool use_q4_35b_hc_nax_wide =
        is_qwen4_35b_a3b && rank == 256U &&
        (pure_miv_fwht || mixed_miv_fwht_down_q8_nax_up) && t >= 9u &&
        t <= 32u && (!deferred || hc_src.buffer != hc_dst.buffer) &&
        hc_all_bt_enabled() && hc_all_mivfp4_bt_t512_eligible() &&
        e.metal_context().capabilities().device.nax_i8_fp8_layout_available &&
        !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_Q4_S9_HC_NAX_BM8") &&
        (detail::forward::q4_s10_wide_verify_enabled() ||
         compiling_tree_verify_);
    if (use_q4_35b_hc_nax_wide) {
      auto make_q4_wide_fn = [&](const char *bm_tag) -> const char * {
        if (std::string_view(bm_tag) == "bm16") {
          return pure_miv_fwht
                     ? (can_fuse_tap_base
                            ? "omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm16_t256"
                            : "omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm16_t256")
                     : (can_fuse_tap_base
                            ? "omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm16_t256"
                            : "omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm16_t256");
        }
        return pure_miv_fwht
                   ? (can_fuse_tap_base
                          ? "omlx_m5_qwen4_hc_all_mivfp4_fwht_tap_h2048_r256_nax_bm32_t256"
                          : "omlx_m5_qwen4_hc_all_mivfp4_fwht_h2048_r256_nax_bm32_t256")
                   : (can_fuse_tap_base
                          ? "omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_tap_h2048_r256_nax_bm32_t256"
                          : "omlx_m5_qwen4_hc_all_mivfp4_down_q8_up_h2048_r256_nax_bm32_t256");
      };
      const Ref hc_fwht =
          down.has_fwht64() ? ensure_hc_normed_fwht_buf(w) : hc_normed;
      const char *bm16_fn = make_q4_wide_fn("bm16");
      const std::string bm16_r6_fn = std::string(bm16_fn) + "_r6";
      const U32 q4_r6_probe_tgs_bm16 =
          hc_all_select_grid_tgs(silicon_tuning.gpu_cores, 80u);
      const bool use_q4_r6_hc_bm16 =
          detail::forward::q4_s10_r6_attn_opt_enabled() &&
          detail::forward::hc_nax_r6_grid_eligible(q4_r6_probe_tgs_bm16) &&
          has_optional_kernel("affine_nax", bm16_r6_fn);
      const std::string eff_bm16_fn =
          use_q4_r6_hc_bm16 ? bm16_r6_fn : std::string(bm16_fn);
      const char *bm32_fn = make_q4_wide_fn("bm32");
      const bool pick_bm16 =
          (t <= 16u) && hc_fwht.bytes >= 331776ULL &&
          !detail::forward::env_flag_enabled(
              "OMLX_M5_DISABLE_Q4_S10_HC_NAX_BM16") &&
          has_optional_kernel("affine_nax", eff_bm16_fn);
      const bool pick_bm32 = !pick_bm16 && hc_fwht.bytes >= 663552ULL &&
                             has_optional_kernel("affine_nax", bm32_fn);
      if ((pick_bm16 || pick_bm32) &&
          hc_down.bytes >= U64(t) * U64(rank) * 2ULL) {
        const std::string q4_nax_hc_wide_fn =
            pick_bm16 ? eff_bm16_fn : std::string(bm32_fn);
        const U32 nax_q4_tgs = hc_all_select_grid_tgs(
            silicon_tuning.gpu_cores,
            (pick_bm16 && use_q4_r6_hc_bm16) ? 80u : 64u);
        const U32 sync_slot = (hc_sync_slot_cursor_++) & (kHcSyncSlotCount - 1u);
        const auto nax_q4_words = words(
            {t, U32(injection != nullptr), U32(deferred),
             flags | (can_fuse_tap_base ? tap_flags : 0u), U32(eff_k(up_w)),
             nax_q4_tgs, inj_in_off, inj_out_off,
             word(float(config.rms_norm_eps)), sync_slot});
        if (can_fuse_tap_base) {
          auto &all = e.emit(
              "affine_nax", q4_nax_hc_wide_fn,
              {.width = 32, .height = U64(nax_q4_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht, tap_features});
          e.dynamic(all, 20, nax_q4_words, tok_w0);
          if (tap_fused_out != nullptr)
            *tap_fused_out = true;
        } else {
          auto &all = e.emit(
              "affine_nax", q4_nax_hc_wide_fn,
              {.width = 32, .height = U64(nax_q4_tgs) * 8ULL, .depth = 1},
              {.width = 32, .height = 8},
              {hc_src, delta, direct(nw, w), hc_dst, hc_code(down),
               hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
               hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
               hc_down, hc_inject, norm, ensure_hc_sync_buf(), hc_normed,
               hc_fwht});
          e.dynamic(all, 19, nax_q4_words, tok_w0);
        }
        if (deferred && hc_in_up != nullptr)
          *hc_in_up = !src_is_up;
        if (injection != nullptr && inj_slot != nullptr)
          *inj_slot = next_inj;
        return;
      }
    }
    if (any_mivfp4 && t >= 2u && hc_down_mivfp4_bt_eligible()) {
      const bool down_fwht = down.has_fwht64();
      const Ref hc_fwht =
          down_fwht ? ensure_hc_normed_fwht_buf(w) : hc_normed;
      auto &nf = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_write_norm_fwht_t"),
          {.width = 32, .height = U64(streams) * 8ULL, .depth = t},
          {.width = 32, .height = 8},
          {hc_src, delta, direct(nw, w), hc_dst, hc_normed, hc_fwht,
           hc_inject});
      e.dynamic(nf, 7,
                words({t, U32(deferred), U32(down_fwht), inj_in_off,
                       word(float(config.rms_norm_eps)), 0u}),
                tok_w0);
      const U64 bt_chunks = (U64(t) + 7ULL) / 8ULL;
      auto &d = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_down_inject_mivfp4_bt"),
          {.width = 32, .height = U64(rank / 4) * 16ULL, .depth = bt_chunks},
          {.width = 32, .height = 16},
          {hc_fwht, hc_normed, hc_code(down), hc_scale(down), hc_bias(down),
           hc_code(inj), hc_scale(inj), hc_bias(inj), hc_down, hc_inject});
      e.dynamic(d, 10,
                words({t, U32(injection != nullptr), flags & 0x0Bu,
                       inj_out_off}),
                tok_w0);
    } else {
      const std::string t80_fn =
          hc_fn(any_mivfp4 ? "qwen4_hc_norm_down_inject_mivfp4_t80"
                           : "qwen4_hc_norm_down_inject_q8_t80");
      auto &d = e.emit(
          "qwen_forward", t80_fn,
          {.width = 32, .height = U64(rank / 4) * 8, .depth = t},
          {.width = 32, .height = 8},
          {hc_src, delta, direct(nw, w), hc_dst, hc_normed, hc_code(down),
           hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
           hc_bias(inj), hc_down, hc_inject});
      e.dynamic(d, 13,
                words({t, U32(injection != nullptr), U32(deferred),
                       any_mivfp4 ? (flags & 0x2Bu) : (flags & 3u), inj_in_off,
                       inj_out_off, word(float(config.rms_norm_eps)), 0u}),
                tok_w0);
    }
    if (deferred && hc_in_up != nullptr)
      *hc_in_up = !src_is_up;
    if (injection != nullptr && inj_slot != nullptr)
      *inj_slot = next_inj;
    const auto up_p =
        words({t, U32(injection != nullptr), U32(eff_k(up_w)), flags});
    if (any_mivfp4) {
      const U64 bt_chunks = (U64(t) + 7ULL) / 8ULL;
      auto &up = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_up_mix_mivfp4_bt"),
          {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = bt_chunks},
          {.width = 32, .height = 4},
          {hc_normed, hc_down, hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
           norm});
      e.dynamic(up, 6, up_p, tok_w0);
    } else if (t >= 2u && t <= 8u && hc_up_mix_bt_enabled()) {
      auto &up = e.emit("qwen_forward", hc_fn("qwen4_hc_up_mix_q8_bt"),
                        {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = 1},
                        {.width = 32, .height = 4},
                        {hc_normed, hc_down, hc_code(up_w), hc_scale(up_w),
                         hc_bias(up_w), norm});
      e.dynamic(up, 6, up_p, tok_w0);
    } else {
      auto &up = e.emit("qwen_forward", hc_fn("qwen4_hc_up_mix_q8_t640"),
                        {.width = 32, .height = h / 4, .depth = t},
                        {.width = 32},
                        {hc_normed, hc_down, hc_code(up_w), hc_scale(up_w),
                         hc_bias(up_w), norm});
      e.dynamic(up, 6, up_p, tok_w0);
    }
    return;
  }
  if ((hc_in_up != nullptr && *hc_in_up) ||
      (deferred && inj_slot != nullptr && *inj_slot != 0u)) {
    if (deferred) {
      hc_write(e, hc_in_up != nullptr && *hc_in_up,
               inj_slot != nullptr ? *inj_slot : 0u, explicit_t);
      deferred = false;
    } else {
      auto &cp = e.emit("qwen_forward", "qwen4_copy_bf16",
                        {.width = U64(t) * w}, {.width = 128},
                        {hc_up, hc_hidden});
      e.dynamic(cp, 2, words({t, w}), tok_w0);
    }
    if (hc_in_up != nullptr)
      *hc_in_up = false;
    if (inj_slot != nullptr)
      *inj_slot = 0u;
  }
  const Ref hc_in_ref = custom_hc_in.buffer ? custom_hc_in : hc_hidden;
  const U32 norm_tg_w = (h >= 256U) ? 256U : 32U;
  const bool fuse_gn_a8 =
      use_w4a8 && !(fused_hc && !any_mivfp4) && (h % 64U) == 0U &&
      !has_bypass_lora(down) && can_w4a8_weight(down, rank, w) &&
      a8_sa.buffer != nullptr && a8_ra.buffer != nullptr;
  // [MODEL:Qwen4-35B-A3B] Fuse prefill [write_]group_norm_a8_g64 + 4-row Q8 hc_inject in 1 register-resident pass (-10 GiB DRAM/4K tok, -80 dispatches/chunk).
  // [MODEL:Qwen3.8-Flash-Next] Extend 1-pass [write_]group_norm_inject_a8_g64 to H=2560, R=320, E=512 (-96 dispatches/chunk).
  const char *gn_inj_sfx =
      (h == 2048U && rank == 256U)
          ? "_h2048_r256"
          : ((h == 2560U && rank == 320U && config.num_experts == 512)
                 ? "_h2560_r320"
                 : nullptr);
  const std::string gn_inj_fn =
      (gn_inj_sfx != nullptr)
          ? std::string(deferred ? "qwen4_hc_write_group_norm_inject_a8_g64"
                                 : "qwen4_hc_group_norm_inject_a8_g64") +
                gn_inj_sfx
          : std::string();
  const bool fuse_gn_inj_a8 =
      config.is_qwen4_exp && fuse_gn_a8 && gn_inj_sfx != nullptr &&
      streams == 4U &&
      (t > 1024U ||
       detail::forward::env_flag_enabled("OMLX_M5_ENABLE_HC_GN_INJ_SHORT")) &&
      !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_HC_GN_INJ_FUSE") &&
      has_optional_kernel("qwen_forward", gn_inj_fn) &&
      (!injection ||
       (!has_bypass_lora(*injection) && q8_eligible(*injection) &&
        injection->in_features == w && injection->row_count == streams &&
        eff_k(*injection) == w));
  bool inj_already_computed = false;
  if (fuse_gn_inj_a8) {
    const auto &inj_v = injection ? *injection : down;
    const U32 mp = detail::forward::w4a8_nax_mp(t);
    const U32 gn_flags =
        (down.has_fwht64() ? 1u : 0u) |
        ((injection && is_hc_nax_v2(*injection)) ? 2u : 0u) |
        (injection ? 4u : 0u);
    if (deferred) {
      auto &gn = e.emit(
          "qwen_forward", gn_inj_fn,
          {.width = 32, .height = 16, .depth = mp},
          {.width = 32, .height = 16},
          {hc_in_ref, delta, hc_inject, direct(nw, w), hc_code(inj_v),
           hc_scale(inj_v), hc_bias(inj_v), hc_normed, a8_qa, a8_sa, a8_ra});
      e.dynamic(gn, 11,
                words({t, mp, word(float(config.rms_norm_eps)), gn_flags}),
                tok_w0);
    } else {
      auto &gn = e.emit(
          "qwen_forward", gn_inj_fn,
          {.width = 32, .height = 16, .depth = mp},
          {.width = 32, .height = 16},
          {hc_in_ref, hc_inject.buffer ? hc_inject : zero, direct(nw, w),
           hc_code(inj_v), hc_scale(inj_v), hc_bias(inj_v), hc_normed, a8_qa,
           a8_sa, a8_ra});
      e.dynamic(gn, 10,
                words({t, mp, word(float(config.rms_norm_eps)), gn_flags}),
                tok_w0);
    }
    e.set_a8_quant(make_a8_key(e, hc_normed, w, explicit_t, down.has_fwht64()));
    inj_already_computed = (injection != nullptr);
  } else if (fuse_gn_a8) {
    detail::forward::emit_qwen4_group_norm_a8_g64(
        e, deferred, hc_in_ref, delta, hc_inject, direct(nw, w), hc_normed,
        a8_qa, a8_sa, a8_ra, h, streams, float(config.rms_norm_eps),
        down.has_fwht64(), explicit_t);
    e.set_a8_quant(make_a8_key(e, hc_normed, w, explicit_t, down.has_fwht64()));
  } else if (deferred) {
    auto &n = e.emit("qwen_forward", "qwen4_write_group_norm",
                     {.width = norm_tg_w, .height = U64(t) * streams},
                     {.width = norm_tg_w},
                     {hc_in_ref, delta, hc_inject, direct(nw, w), hc_normed});
    e.dynamic(n, 5, words({t, h, streams, word(float(config.rms_norm_eps))}),
              tok_w0);
  } else
    hc_norm(e, hc_in_ref, nw, hc_normed, explicit_t);
  if (fused_hc && !any_mivfp4) {
    const auto &inj = injection ? *injection : down;
    const U32 flags = U32(is_hc_nax_v2(down)) |
                      (U32(is_hc_nax_v2(inj)) << 1u) |
                      (U32(is_hc_nax_v2(up_w)) << 2u);
    const auto p =
        words({t, U32(injection != nullptr), U32(eff_k(up_w)), flags});
    auto &d =
        e.emit("qwen_forward", hc_fn("qwen4_hc_down_inject_q8"),
               {.width = 32,
                .height = U64(rank / 8 + (injection ? 1 : 0)) * 8,
                .depth = t},
               {.width = 32, .height = 8},
               {hc_normed, hc_code(down), hc_scale(down), hc_bias(down),
                hc_code(inj), hc_scale(inj), hc_bias(inj), hc_down, hc_inject});
    e.dynamic(d, 9, p, tok_w0);
    if (t >= 2u && t <= 8u && hc_up_mix_bt_enabled()) {
      auto &up = e.emit("qwen_forward", hc_fn("qwen4_hc_up_mix_q8_bt"),
                        {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = 1},
                        {.width = 32, .height = 4},
                        {hc_normed, hc_down, hc_code(up_w), hc_scale(up_w),
                         hc_bias(up_w), norm});
      e.dynamic(up, 6, p, tok_w0);
    } else {
      auto &up = e.emit("qwen_forward", hc_fn("qwen4_hc_up_mix_q8_t640"),
                        {.width = 32, .height = h / 4, .depth = t},
                        {.width = 32},
                        {hc_normed, hc_down, hc_code(up_w), hc_scale(up_w),
                         hc_bias(up_w), norm});
      e.dynamic(up, 6, p, tok_w0);
    }
    return;
  }
  const bool fuse_act_a8 =
      use_w4a8 && (rank % 64U) == 0U && !has_bypass_lora(up_w) &&
      can_w4a8_weight(up_w, w, rank) && a8_sa.buffer != nullptr &&
      a8_ra.buffer != nullptr;
  const bool fuse_mix_a8 =
      use_w4a8 && mix_a8_fwht.has_value() && w4a8_nax_enabled_ &&
      (h % 64U) == 0U && a8_qa.buffer != nullptr && a8_sa.buffer != nullptr &&
      a8_ra.buffer != nullptr;
  const U32 up_mix_mp = detail::forward::w4a8_nax_mp(t);
  auto align256 = [](U64 bytes) -> U64 { return (bytes + 255ULL) & ~255ULL; };
  const U64 qa_down_bytes = align256(U64(up_mix_mp) * U64(rank));
  const U64 sa_down_bytes = align256(U64(rank / 64U) * U64(up_mix_mp) * 4ULL);
  // [MODEL:Qwen4-35B-A3B] Fuse W4A8 up_w + qwen4_mix[_a8_g64] (WI9.5b).
  // [MODEL:Qwen3.8-Flash-Next] Unlock 0-ULP W4A8 up_mix for H=2560, R=320, E=512 (WI6.2).
  const bool up_mix_model_ok =
      (h == 2048U && config.num_experts == 256 &&
       !detail::forward::env_flag_enabled(
           "OMLX_M5_DISABLE_Q4_S9_OUT_PROJ_W4A8")) ||
      (h == 2560U && config.num_experts == 512 &&
       !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_FN_S6_UP_MIX"));
  const TiledAffineWeight *up_mix_tw =
      (fuse_act_a8 && config.is_qwen4_exp && up_mix_model_ok &&
       streams == 4U && !inspect_tensors_workspace && affine_nax_active() &&
       hc_up.buffer != nullptr && custom_hc_in.buffer != hc_up.buffer &&
       hc_up.bytes >= qa_down_bytes + 2ULL * sa_down_bytes)
          ? affine_nax_cache->find(up_w.object_id)
          : nullptr;
  const char *up_mix_fn =
      (up_mix_tw != nullptr && up_mix_tw->n == w && up_mix_tw->k == rank &&
       up_mix_tw->padded_n == w)
          ? detail::forward::w4a8_nax_qwen4_up_mix_a8_kernel_name(*up_mix_tw)
          : nullptr;
  const bool use_up_mix =
      up_mix_fn != nullptr && has_optional_kernel("w4a8_nax", up_mix_fn);

  // [MODEL:Qwen4-35B-A3B] Fuse W4A8 hc_down + mix_activation + optional FWHT64 + A8 quant.
  // Uses BM=32 (128t) for t<=1024 (2-pass Split-K SK=4 using free `norm` buffer when disjoint,
  // else fused SK=1), falling back to unfused bm64 for t>1024.
  const bool down_mix_enabled =
      use_w4a8 && use_up_mix && !has_bypass_lora(down) &&
      !inspect_tensors_workspace && config.is_qwen4_exp &&
      !detail::forward::env_flag_enabled("OMLX_M5_DISABLE_Q4_HC_DOWN_MIX_A8") &&
      affine_nax_active() && a8_qa.buffer != nullptr && a8_sa.buffer != nullptr;
  const TiledAffineWeight *down_mix_tw =
      down_mix_enabled ? affine_nax_cache->find(down.object_id) : nullptr;
  const char *down_mix_fn =
      (down_mix_tw != nullptr && down_mix_tw->n == rank &&
       down_mix_tw->k == w && down_mix_tw->padded_n == rank)
          ? detail::forward::w4a8_nax_hc_down_mix_a8_kernel_name(*down_mix_tw, t)
          : nullptr;
  const bool use_down_mix =
      down_mix_fn != nullptr && has_optional_kernel("w4a8_nax", down_mix_fn) &&
      ensure_a8_quant(e, hc_normed, w, explicit_t, down.has_fwht64());

  // Emit hc_inject BEFORE hc_down_sk for t<=1024 so forward_plan.h overlaps
  // disjoint buffers (hc_normed->hc_inject vs a8_qa/a8_sa->norm partials).
  if (injection && !inj_already_computed && use_down_mix && t <= 1024U) {
    if (use_w4a8 && !has_bypass_lora(*injection) &&
        down.has_fwht64() == injection->has_fwht64() &&
        try_linear_w4a8_base(e, *injection, hc_normed, hc_inject, streams, w,
                             explicit_t)) {
      auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                       {.width = U64(t) * streams}, {.width = 32}, {hc_inject});
      e.dynamic(g, 1, words({t, streams}), tok_w0);
    } else if (hc_geom_supported() && q8_eligible(*injection) &&
               injection->in_features == w &&
               injection->row_count == streams && eff_k(*injection) == w) {
      const U32 inj_flags = U32(is_hc_nax_v2(*injection)) << 1u;
      auto &inj_d = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_inject_prefill_q8"),
          {.width = 32, .height = 4, .depth = t}, {.width = 32, .height = 4},
          {hc_normed, hc_code(*injection), hc_scale(*injection),
           hc_bias(*injection), hc_inject});
      e.dynamic(inj_d, 5, words({t, inj_flags}), tok_w0);
    } else {
      linear(e, *injection, hc_normed, hc_inject, streams, w, explicit_t);
      auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                       {.width = U64(t) * streams}, {.width = 32}, {hc_inject});
      e.dynamic(g, 1, words({t, streams}), tok_w0);
    }
    inj_already_computed = true;
  }

  bool down_mix_done = false;
  if (use_down_mix) {
    Ref qa_down{hc_up.buffer, hc_up.offset, qa_down_bytes};
    Ref sa_down{hc_up.buffer, hc_up.offset + qa_down_bytes, sa_down_bytes};
    Ref ra_down{hc_up.buffer, hc_up.offset + qa_down_bytes + sa_down_bytes,
                sa_down_bytes};
    auto refs_disjoint = [](Ref a, Ref b) noexcept {
      if (a.buffer == nullptr || b.buffer == nullptr || a.buffer != b.buffer)
        return true;
      return (a.offset + a.bytes <= b.offset) ||
             (b.offset + b.bytes <= a.offset);
    };
    const U32 sk = detail::forward::w4a8_nax_hc_down_sk();
    const U64 partials_need = mul(mul(U64(sk), U64(t)), U64(rank) * 4ULL);
    const char *sk_fn =
        detail::forward::w4a8_nax_hc_down_sk_kernel_name(*down_mix_tw, t);
    const char *red_fn =
        detail::forward::w4a8_nax_hc_down_sk_reduce_kernel_name();
    const bool use_down_sk =
        sk > 1u && sk_fn != nullptr && (w / 64u) >= sk &&
        has_optional_kernel("w4a8_nax", sk_fn) &&
        has_optional_kernel("w4a8_nax", red_fn) &&
        norm.buffer != nullptr && norm.bytes >= partials_need &&
        refs_disjoint(norm, a8_qa) && refs_disjoint(norm, a8_sa) &&
        refs_disjoint(norm, hc_up) && refs_disjoint(norm, hc_normed) &&
        refs_disjoint(norm, hc_in_ref);
    if (use_down_sk) {
      Ref partials{norm.buffer, norm.offset, partials_need};
      detail::forward::emit_w4a8_nax_hc_down_sk_mix_a8(
          e, *down_mix_tw, a8_qa, a8_sa, partials, qa_down, sa_down, ra_down,
          streams, sk, up_w.has_fwht64(), /*skip_ra=*/false, explicit_t,
          up_mix_mp);
      e.record_weight(down, rank, w, "affine_w4a8_nax_m5_v1", sk_fn, {},
                      "w4a8_prefill_v1",
                      "oq.w4a8.mivfp4_gauss_g64.hc_down_sk_mix_a8.v1", false,
                      explicit_t);
    } else {
      detail::forward::emit_w4a8_nax_hc_down_mix_a8(
          e, *down_mix_tw, a8_qa, a8_sa, qa_down, sa_down, ra_down, streams,
          up_w.has_fwht64(), /*skip_ra=*/false, explicit_t, up_mix_mp);
      e.record_weight(down, rank, w, "affine_w4a8_nax_m5_v1", down_mix_fn, {},
                      "w4a8_prefill_v1",
                      "oq.w4a8.mivfp4_gauss_g64.hc_down_mix_a8.v1", false,
                      explicit_t);
    }
    down_mix_done = true;
  } else if (!(use_w4a8 && !has_bypass_lora(down) &&
               try_linear_w4a8_base(e, down, hc_normed, hc_down, rank, w,
                                    explicit_t))) {
    const U32 sel_t = nax_effective_select_t(e, explicit_t);
    if (down.has_fwht64() && use_affine_nax_for_weight(down, sel_t) &&
        affine_nax_cache->find(down.object_id) != nullptr &&
        fwht_scratch.bytes < mul(U64(t) * w, 2ULL)) {
      detail::forward::emit_fwht64_bf16(e, hc_normed, hc_up, w, explicit_t);
      linear(e, down, hc_up, hc_down, rank, w, explicit_t,
             /*skip_fwht64=*/true);
    } else {
      linear(e, down, hc_normed, hc_down, rank, w, explicit_t);
    }
  }
  if (injection && !inj_already_computed) {
    if (use_w4a8 && !has_bypass_lora(*injection) &&
        down.has_fwht64() == injection->has_fwht64() &&
        try_linear_w4a8_base(e, *injection, hc_normed, hc_inject, streams, w,
                             explicit_t)) {
      auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                       {.width = U64(t) * streams}, {.width = 32}, {hc_inject});
      e.dynamic(g, 1, words({t, streams}), tok_w0);
    } else if (hc_geom_supported() && q8_eligible(*injection) &&
               injection->in_features == w &&
               injection->row_count == streams && eff_k(*injection) == w) {
      const U32 inj_flags = U32(is_hc_nax_v2(*injection)) << 1u;
      auto &inj_d = e.emit(
          "qwen_forward", hc_fn("qwen4_hc_inject_prefill_q8"),
          {.width = 32, .height = 4, .depth = t}, {.width = 32, .height = 4},
          {hc_normed, hc_code(*injection), hc_scale(*injection),
           hc_bias(*injection), hc_inject});
      e.dynamic(inj_d, 5, words({t, inj_flags}), tok_w0);
    } else {
      linear(e, *injection, hc_normed, hc_inject, streams, w, explicit_t);
      auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                       {.width = U64(t) * streams}, {.width = 32}, {hc_inject});
      e.dynamic(g, 1, words({t, streams}), tok_w0);
    }
  }
  if (use_up_mix) {
    Ref qa_down{hc_up.buffer, hc_up.offset, qa_down_bytes};
    Ref sa_down{hc_up.buffer, hc_up.offset + qa_down_bytes, sa_down_bytes};
    Ref ra_down{hc_up.buffer, hc_up.offset + qa_down_bytes + sa_down_bytes,
                sa_down_bytes};
    if (!down_mix_done) {
      detail::forward::emit_qwen4_mix_activation_a8_g64(
          e, hc_down, qa_down, sa_down, ra_down, rank, streams,
          /*write_bf16=*/false, up_w.has_fwht64(), explicit_t, up_mix_mp);
    }
    const Ref dst_qa = fuse_mix_a8 ? a8_qa : zero;
    const Ref dst_sa = fuse_mix_a8 ? a8_sa : zero;
    const Ref dst_ra = fuse_mix_a8 ? a8_ra : zero;
    detail::forward::emit_w4a8_nax_qwen4_up_mix_a8(
        e, *up_mix_tw, qa_down, sa_down, ra_down, hc_normed, norm, dst_qa,
        dst_sa, dst_ra, h, streams, fuse_mix_a8, mix_a8_fwht.value_or(false),
        /*skip_ra=*/false, explicit_t, up_mix_mp);
    e.record_weight(up_w, w, rank, "affine_w4a8_nax_m5_v1", up_mix_fn, {},
                    "w4a8_prefill_v1",
                    "oq.w4a8.q" + std::to_string(up_mix_tw->bits) + "_g" +
                        std::to_string(up_mix_tw->group_size) +
                        ".up_mix_bm32_bn64.v1",
                    false, explicit_t);
    if (fuse_mix_a8) {
      e.set_a8_quant(make_a8_key(e, norm, h, explicit_t, *mix_a8_fwht));
    }
    return;
  }
  if (fuse_act_a8) {
    detail::forward::emit_qwen4_mix_activation_a8_g64(
        e, hc_down, a8_qa, a8_sa, a8_ra, rank, streams,
        inspect_tensors_workspace, up_w.has_fwht64(), explicit_t);
    e.set_a8_quant(make_a8_key(e, hc_down, rank, explicit_t, up_w.has_fwht64()));
  } else {
    auto &act = e.emit("qwen_forward", "qwen4_mix_activation",
                       {.width = U64(t) * rank}, {.width = 128}, {hc_down});
    e.dynamic(act, 1, words({t, rank, streams, 0}), tok_w0);
  }
  if (!(use_w4a8 && !has_bypass_lora(up_w) &&
        try_linear_w4a8_base(e, up_w, hc_down, hc_up, w, rank, explicit_t)))
    linear(e, up_w, hc_down, hc_up, w, rank, explicit_t);
  if (fuse_mix_a8) {
    detail::forward::emit_qwen4_mix_a8_g64(
        e, hc_up, hc_normed, norm, a8_qa, a8_sa, a8_ra, h, streams,
        *mix_a8_fwht, explicit_t);
    e.set_a8_quant(make_a8_key(e, norm, h, explicit_t, *mix_a8_fwht));
  } else {
    auto &mix = e.emit("qwen_forward", "qwen4_mix", {.width = U64(t) * h},
                       {.width = 128}, {hc_up, hc_normed, norm});
    e.dynamic(mix, 3, words({t, h, streams, 0}), tok_w0);
  }
}

void hc_write(Encoder &e, bool hc_in_up = false, U32 inj_slot = 0,
              std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity),
            streams = config.hc_count;
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{0U};
  if (!hc_in_up && inj_slot == 0u) {
    auto &d =
        e.emit("qwen_forward", "qwen4_inject", {.width = U64(t) * h * streams},
               {.width = 128}, {hc_hidden, delta, hc_inject});
    e.dynamic(d, 3, words({t, h, streams, 0}), tok_w0);
    return;
  }
  const Ref hc_src = hc_in_up ? hc_up : hc_hidden;
  auto &d = e.emit("qwen_forward", "qwen4_inject_out",
                   {.width = U64(t) * h * streams}, {.width = 128},
                   {hc_src, delta, hc_inject, hc_hidden});
  e.dynamic(d, 4, words({t, h, streams, inj_slot * t * streams}), tok_w0);
}

void ple_lookup(Encoder &e, const Block &b, const Impl &so,
                Ref input_tokens = {}) {
  const Ref tree_toks = input_tokens.buffer ? input_tokens : token_ids;
  const auto &table = *b.ple;
  const U32 t = e.profile.capacity, heads = config.ple_embed_dim / table.width;
  if (b.ple_resident) {
    const auto &batches = get_ple_resident_batches(b);
    const U32 groups_per_head = (table.width + 31u) / 32u;
    const Ref mul_ref = plane(b.get("layer_multipliers"), "data");
    const Ref off_ref = plane(b.get("ngram_heads_offsets"), "data");
    const Ref sz_ref = plane(b.get("ngram_heads_vocab_sizes"), "data");
    for (const auto &batch : batches) {
      if (compiling_tree_verify_) {
        if (table.is_row_interleaved()) {
          auto &d = e.emit(
              "qwen_forward", "qwen4_ple_hash_lookup_resident_interleaved_tree",
              {.width = 32, .height = U64(t) * heads * groups_per_head},
              {.width = 32},
              {so.ple_tokens, mul_ref, off_ref, sz_ref, batch.descs, ple_embed,
               batch.segs[0], batch.segs[1], batch.segs[2], batch.segs[3],
               batch.segs[4], batch.segs[5], batch.segs[6], batch.segs[7],
               batch.segs[8], batch.segs[9], batch.segs[10], batch.segs[11],
               batch.segs[12], batch.segs[13], batch.segs[14], batch.segs[15],
               batch.segs[16], batch.segs[17], batch.segs[18], batch.segs[19],
               tree_toks, tree_rows_buf_});
          e.dynamic(d, 28,
                    words({t, 0, U32(config.ngram_size),
                           U32(config.heads_per_ngram),
                           U32(config.eos_token_id), heads, table.width,
                           table.interleaved_format_code(),
                           U32(table.row_bytes()), batch.num_shards,
                           groups_per_head, 0u, U32(batch.first_row),
                           U32(batch.first_row >> 32), U32(batch.end_row),
                           U32(batch.end_row >> 32), word(table.weight_scale),
                           0u}),
                    0, 1);
        } else {
          auto &d = e.emit(
              "qwen_forward", "qwen4_ple_hash_lookup_resident_tree",
              {.width = 32, .height = U64(t) * heads * groups_per_head},
              {.width = 32},
              {so.ple_tokens, mul_ref, off_ref, sz_ref, batch.descs, ple_embed,
               batch.segs[0], batch.segs[1], batch.segs[2], batch.segs[3],
               batch.segs[4], batch.segs[5], batch.segs[6], batch.segs[7],
               batch.segs[8], batch.segs[9], batch.segs[10], batch.segs[11],
               batch.segs[12], batch.segs[13], batch.segs[14], batch.segs[15],
               batch.segs[16], batch.segs[17], batch.segs[18], batch.segs[19],
               tree_toks, tree_rows_buf_});
          e.dynamic(d, 28,
                    words({t, 0, U32(config.ngram_size),
                           U32(config.heads_per_ngram),
                           U32(config.eos_token_id), heads, table.width,
                           table.bits, batch.num_shards, groups_per_head,
                           U32(batch.first_row), U32(batch.first_row >> 32),
                           U32(batch.end_row), U32(batch.end_row >> 32),
                           word(table.weight_scale), 0u}),
                    0, 1);
        }
        continue;
      }
      if (table.is_row_interleaved()) {
        auto &d = e.emit(
            "qwen_forward", "qwen4_ple_hash_lookup_resident_interleaved",
            {.width = 32, .height = U64(t) * heads * groups_per_head},
            {.width = 32},
            {so.ple_tokens, mul_ref, off_ref, sz_ref, batch.descs, ple_embed,
             batch.segs[0], batch.segs[1], batch.segs[2], batch.segs[3],
             batch.segs[4], batch.segs[5], batch.segs[6], batch.segs[7],
             batch.segs[8], batch.segs[9], batch.segs[10], batch.segs[11],
             batch.segs[12], batch.segs[13], batch.segs[14], batch.segs[15],
             batch.segs[16], batch.segs[17], batch.segs[18], batch.segs[19]});
        e.dynamic(d, 26,
                  words({t, 0, U32(config.ngram_size),
                         U32(config.heads_per_ngram), U32(config.eos_token_id),
                         heads, table.width, table.interleaved_format_code(),
                         U32(table.row_bytes()), batch.num_shards,
                         groups_per_head, 0u, U32(batch.first_row),
                         U32(batch.first_row >> 32), U32(batch.end_row),
                         U32(batch.end_row >> 32), word(table.weight_scale),
                         0u}),
                  0, 1);
      } else {
        auto &d = e.emit(
            "qwen_forward", "qwen4_ple_hash_lookup_resident",
            {.width = 32, .height = U64(t) * heads * groups_per_head},
            {.width = 32},
            {so.ple_tokens, mul_ref, off_ref, sz_ref, batch.descs, ple_embed,
             batch.segs[0], batch.segs[1], batch.segs[2], batch.segs[3],
             batch.segs[4], batch.segs[5], batch.segs[6], batch.segs[7],
             batch.segs[8], batch.segs[9], batch.segs[10], batch.segs[11],
             batch.segs[12], batch.segs[13], batch.segs[14], batch.segs[15],
             batch.segs[16], batch.segs[17], batch.segs[18], batch.segs[19]});
        e.dynamic(d, 26,
                  words({t, 0, U32(config.ngram_size),
                         U32(config.heads_per_ngram), U32(config.eos_token_id),
                         heads, table.width, table.bits, batch.num_shards,
                         groups_per_head, U32(batch.first_row),
                         U32(batch.first_row >> 32), U32(batch.end_row),
                         U32(batch.end_row >> 32), word(table.weight_scale), 0u}),
                  0, 1);
      }
    }
    return;
  }
  if (!e.profile.ple_first_dispatch_index.has_value()) {
    e.profile.ple_first_dispatch_index = e.dispatch_count();
  }
  if (table.is_row_interleaved()) {
    auto &d = e.emit("qwen_forward", "qwen4_ple_lookup_interleaved",
                     {.width = U64(t) * config.ple_embed_dim}, {.width = 128},
                     {b.codes, ple_embed});
    e.dynamic(d, 2,
              words({t, heads, table.width, table.interleaved_format_code(),
                     U32(table.row_bytes()), word(table.weight_scale), 0u, 0u}),
              0);
    return;
  }
  auto &d = e.emit("qwen_forward", "qwen4_ple_lookup",
                   {.width = U64(t) * config.ple_embed_dim}, {.width = 128},
                   {b.indices, b.codes, b.scales, b.biases, ple_embed});
  const U64 end = U64(t) * heads;
  e.dynamic(d, 5,
            words({t, heads, table.width, table.bits, 0u, 0u, U32(end),
                   U32(end >> 32), word(table.weight_scale), 1u}),
            0);
}

void ple_layer(Encoder &e, const Block &b, const Block &sb, const Impl &so,
               bool use_w4a8 = false, Ref input_tokens = {}) {
  const U32 t = e.profile.capacity, streams = config.hc_count, w = h * streams;
  const U32 ple_k = U32(config.ple_embed_dim);
  ple_lookup(e, b, so, input_tokens);
  const auto &kp = b.get("ple_key_proj");
  const auto &vp = b.get("ple_value_proj");
  bool fused_proj = false;
  if (t == 1U && w < 65536U && h < 65536U && kp.row_count == w &&
      vp.row_count == h && kp.in_features == ple_k && vp.in_features == ple_k &&
      !has_bypass_lora(kp) && !has_bypass_lora(vp) &&
      kp.has_fwht64() == vp.has_fwht64()) {
    Ref c0{}, h0{}, s0{}, c1{}, h1{}, s1{};
    bool lv0 = false, lv1 = false;
    if (resolve_pretiled_affine_t1(kp, 1U, &c0, &h0, &s0, &lv0) &&
        resolve_pretiled_affine_t1(vp, 1U, &c1, &h1, &s1, &lv1) &&
        lv0 == lv1) {
      const U32 b0 = affine_nax_bits(kp.format);
      const U32 b1 = affine_nax_bits(vp.format);
      const U32 packed_bits = b0 | (b1 << 8U);
      const U32 rows_per_tg = ((w + h) >= 2048U) ? 8U : 4U;
      const U32 tgs = ((w + rows_per_tg - 1U) / rows_per_tg) +
                      ((h + rows_per_tg - 1U) / rows_per_tg);
      const char *fn = (!kp.has_fwht64() && (w + h) >= 2048U && b0 == 8U &&
                        b1 == 8U)
                           ? "omlx_m5_pretiled_qmv_affine_concat2_q8_r4_t1"
                           : "omlx_m5_pretiled_qmv_affine_concat2_t1";
      auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                       {.width = 64U},
                       {ple_embed, c0, h0, s0, c1, h1, s1, ple_key, ple_value});
      e.dynamic(d, 9,
                words({w, h, 0U, pretiled_k_flags(ple_k, lv0, kp.has_fwht64()),
                       packed_bits}));
      e.record_weight(kp, w, ple_k, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_concat2_t1_v3", {},
                      "legacy_route_v1", {}, false);
      e.record_weight(vp, h, ple_k, "pretiled_qmv_t1",
                      "pretiled_affine_qmv_concat2_t1_v3", {},
                      "legacy_route_v1", {}, false);
      fused_proj = true;
    }
  }
  // [MODEL:Qwen4-35B-A3B] Fuse layers.1.ple ple_key_proj + ple_value_proj into 1 0-ULP BM=8 NAX concat2 dispatch at M=2..24 (-1 dispatch, -1 barrier).
  // [MODEL:Qwen3.8-Flash-Next] Unlock PLE key+value BM=8 concat2 fusion at M=2..24.
  if (!fused_proj && !use_w4a8 && config.is_qwen4_exp &&
      ((h == 2048U && config.num_experts == 256U) ||
       (h == 2560U && config.num_experts == 512U)) &&
      t >= 2U &&
      t <= ((detail::forward::q4_s10_wide_verify_enabled() ||
             compiling_tree_verify_)
                ? 32U
                : 24U) &&
      !has_bypass_lora(kp) && !has_bypass_lora(vp)) {
    const std::array<MaterializedWeightView, 2> ple_parts{kp, vp};
    const std::array<U32, 2> ple_ns{w, h};
    const std::array<Ref, 2> ple_outs{ple_key, ple_value};
    fused_proj = try_hybrid_concat4_bm8_nax(
        e, ple_parts, ple_ns, ple_k, /*input_is_f16=*/false, ple_embed,
        ple_outs);
  }
  if (!fused_proj) {
    if (!(use_w4a8 &&
          try_linear_w4a8_base(e, kp, ple_embed, ple_key, w, ple_k)))
      linear(e, kp, ple_embed, ple_key, w, ple_k);
    if (!(use_w4a8 &&
          try_linear_w4a8_base(e, vp, ple_embed, ple_value, h, ple_k)))
      linear(e, vp, ple_embed, ple_value, h, ple_k);
  }
  const U32 taps = config.ple_conv_kernel_size, dilation = config.ngram_size;
  const U32 ring = (taps - 1) * dilation + 32;
  const U32 tg_w = (h >= 256U) ? 256U : 32U;
  if (t == 1U) {
    auto &fused = e.emit(
        "qwen_forward", "qwen4_ple_norm_gate_conv_t1",
        {.width = tg_w, .height = streams}, {.width = tg_w},
        {ple_key, ple_value, direct(b.get("ple_norm_key"), w),
         direct(b.get("ple_norm_query"), w), direct(b.get("ple_norm_conv"), w),
         direct(b.get("ple_conv1d"), U64(w) * taps), sb.conv_state, hc_hidden});
    e.dynamic(fused, 8,
              words({t, 0, h, streams, taps, dilation, ring,
                     word(float(config.rms_norm_eps))}),
              0, 1);
    return;
  }
  auto &ngn = e.emit(
      "qwen_forward", "qwen4_ple_norm_gate_norm",
      {.width = tg_w, .height = U64(t) * streams}, {.width = tg_w},
      {ple_key, hc_hidden, ple_value, direct(b.get("ple_norm_key"), w),
       direct(b.get("ple_norm_query"), w), direct(b.get("ple_norm_conv"), w),
       hc_normed});
  e.dynamic(ngn, 7, words({t, h, streams, word(float(config.rms_norm_eps))}),
            0);
  if (compiling_tree_verify_) {
    auto &conv_cmd = e.emit(
        "qwen_forward", "qwen4_ple_conv_tree", {.width = w}, {.width = 128},
        {hc_normed, direct(b.get("ple_conv1d"), U64(w) * taps), ple_key,
         sb.conv_state, hc_hidden, sb.ple_tree_replay, tree_rows_buf_});
    e.dynamic(conv_cmd, 7, words({t, 0, w, taps, dilation, ring}), 0, 1);
    return;
  }
  if (t > 1U &&
      has_optional_kernel("qwen_forward", "qwen4_ple_conv_prefill") &&
      has_optional_kernel("qwen_forward", "qwen4_ple_conv_commit_history")) {
    const U32 gw = ((w & 3U) == 0U) ? (w >> 2U) : w;
    const U32 tg_gw = std::min<U32>(gw, 128U);
    auto &conv_pf = e.emit(
        "qwen_forward", "qwen4_ple_conv_prefill", {.width = gw, .height = t},
        {.width = tg_gw, .height = 1U},
        {hc_normed, direct(b.get("ple_conv1d"), U64(w) * taps), ple_key,
         sb.conv_state, hc_hidden});
    e.dynamic(conv_pf, 5, words({t, 0, w, taps, dilation, ring}), 0, 1);
    auto &conv_ch = e.emit(
        "qwen_forward", "qwen4_ple_conv_commit_history",
        {.width = gw, .height = std::min(t, ring)},
        {.width = tg_gw, .height = 1U}, {hc_normed, sb.conv_state});
    e.dynamic(conv_ch, 2, words({t, 0, w, taps, dilation, ring}), 0, 1);
    return;
  }
  auto &conv_cmd =
      e.emit("qwen_forward", "qwen4_ple_conv", {.width = w}, {.width = 128},
             {hc_normed, direct(b.get("ple_conv1d"), U64(w) * taps), ple_key,
              sb.conv_state, hc_hidden});
  e.dynamic(conv_cmd, 5, words({t, 0, w, taps, dilation, ring}), 0, 1);
}

template <typename PosPatchFn>
void emit_qwen4_packed_ple_layer(Encoder &e, const Block &b,
                                 std::span<Impl *const> slots,
                                 std::span<const U32> row_offs,
                                 std::span<const U32> widths, U32 total_m,
                                 bool all_w_eq_1, Ref packed_input_tokens,
                                 bool &ple_tokens_committed,
                                 PosPatchFn &&on_pos_patch) {
  const std::size_t B = slots.size();
  const U32 streams = U32(config.hc_count), w = h * streams;
  const U32 ple_k = U32(config.ple_embed_dim);
  const auto &table = *b.ple;
  const U32 heads = ple_k / table.width;

  if (b.ple_resident) {
    // 1. Commit packed input tokens into each slot's private ple_tokens history.
    if (!ple_tokens_committed) {
      for (std::size_t s = 0; s < B; ++s) {
        Impl &sp = *slots[s];
        const U32 w_s = widths[s];
        const U32 r_off = row_offs[s];
        const U32 pos_ph = 0xFF000000U | U32(s);
        Ref slot_toks = row_slice_ref(packed_input_tokens, r_off, w_s, 1U, 4U);
        auto &copy = e.emit(
            "qwen_forward", "qwen4_commit_tokens", {.width = w_s}, {.width = 64},
            {slot_toks, sp.ple_tokens},
            s > 0U ? std::optional<bool>{false} : std::nullopt);
        const U64 off_ct = e.dynamic(copy, 2, words({w_s, pos_ph}));
        on_pos_patch(U32(s), off_ct, 1U);
      }
      ple_tokens_committed = true;
    }

    // 2. B concurrent resident hash lookups writing disjoint slices of ple_embed.
    const auto &batches = get_ple_resident_batches(b);
    const U32 groups_per_head = (table.width + 31u) / 32u;
    const Ref mul_ref = plane(b.get("layer_multipliers"), "data");
    const Ref off_ref = plane(b.get("ngram_heads_offsets"), "data");
    const Ref sz_ref = plane(b.get("ngram_heads_vocab_sizes"), "data");
    bool first_lookup = true;
    for (std::size_t s = 0; s < B; ++s) {
      const Impl &sp = *slots[s];
      const U32 w_s = widths[s];
      const U32 r_off = row_offs[s];
      const U32 pos_ph = 0xFF000000U | U32(s);
      Ref slot_ple_embed = row_slice_ref(ple_embed, r_off, w_s, ple_k);
      for (const auto &batch : batches) {
        if (table.is_row_interleaved()) {
          auto &d = e.emit(
              "qwen_forward", "qwen4_ple_hash_lookup_resident_interleaved",
              {.width = 32, .height = U64(w_s) * heads * groups_per_head},
              {.width = 32},
              {sp.ple_tokens, mul_ref, off_ref, sz_ref, batch.descs,
               slot_ple_embed, batch.segs[0], batch.segs[1], batch.segs[2],
               batch.segs[3], batch.segs[4], batch.segs[5], batch.segs[6],
               batch.segs[7], batch.segs[8], batch.segs[9], batch.segs[10],
               batch.segs[11], batch.segs[12], batch.segs[13], batch.segs[14],
               batch.segs[15], batch.segs[16], batch.segs[17], batch.segs[18],
               batch.segs[19]},
              first_lookup);
          first_lookup = false;
          const U64 off_lk = e.dynamic(
              d, 26,
              words({w_s, pos_ph, U32(config.ngram_size),
                     U32(config.heads_per_ngram), U32(config.eos_token_id),
                     heads, table.width, table.interleaved_format_code(),
                     U32(table.row_bytes()), batch.num_shards, groups_per_head,
                     0u, U32(batch.first_row), U32(batch.first_row >> 32),
                     U32(batch.end_row), U32(batch.end_row >> 32),
                     word(table.weight_scale), 0u}));
          on_pos_patch(U32(s), off_lk, 1U);
        } else {
          auto &d = e.emit(
              "qwen_forward", "qwen4_ple_hash_lookup_resident",
              {.width = 32, .height = U64(w_s) * heads * groups_per_head},
              {.width = 32},
              {sp.ple_tokens, mul_ref, off_ref, sz_ref, batch.descs,
               slot_ple_embed, batch.segs[0], batch.segs[1], batch.segs[2],
               batch.segs[3], batch.segs[4], batch.segs[5], batch.segs[6],
               batch.segs[7], batch.segs[8], batch.segs[9], batch.segs[10],
               batch.segs[11], batch.segs[12], batch.segs[13], batch.segs[14],
               batch.segs[15], batch.segs[16], batch.segs[17], batch.segs[18],
               batch.segs[19]},
              first_lookup);
          first_lookup = false;
          const U64 off_lk = e.dynamic(
              d, 26,
              words({w_s, pos_ph, U32(config.ngram_size),
                     U32(config.heads_per_ngram), U32(config.eos_token_id),
                     heads, table.width, table.bits, batch.num_shards,
                     groups_per_head, U32(batch.first_row),
                     U32(batch.first_row >> 32), U32(batch.end_row),
                     U32(batch.end_row >> 32), word(table.weight_scale), 0u}));
          on_pos_patch(U32(s), off_lk, 1U);
        }
      }
    }
  } else {
    // 1-2. Staged mmap PLE: stage_ple_packed() already gathered per-slot N-gram
    // rows into contiguous b.codes/b.scales/b.biases and committed sp.ple_tokens.
    if (!e.profile.ple_first_dispatch_index.has_value()) {
      e.profile.ple_first_dispatch_index = e.dispatch_count();
    }
    if (table.is_row_interleaved()) {
      auto &d = e.emit("qwen_forward", "qwen4_ple_lookup_interleaved",
                       {.width = U64(total_m) * ple_k}, {.width = 128},
                       {b.codes, ple_embed}, true);
      e.dynamic(d, 2,
                words({total_m, heads, table.width,
                       table.interleaved_format_code(), U32(table.row_bytes()),
                       word(table.weight_scale), 0u, 0u}));
    } else {
      const U64 end = U64(total_m) * heads;
      auto &d = e.emit("qwen_forward", "qwen4_ple_lookup",
                       {.width = U64(total_m) * ple_k}, {.width = 128},
                       {b.indices, b.codes, b.scales, b.biases, ple_embed},
                       true);
      e.dynamic(d, 5,
                words({total_m, heads, table.width, table.bits, 0u, 0u, U32(end),
                       U32(end >> 32), word(table.weight_scale), 1u}));
    }
  }

  // 3. Shared 1x kp + vp NAX GEMMs across all total_m rows.
  const auto &kp = b.get("ple_key_proj");
  const auto &vp = b.get("ple_value_proj");
  bool packed_ple_fused = false;
  // [MODEL:Qwen4-35B-A3B] Fuse packed layers.1.ple ple_key_proj + ple_value_proj at T=1 and M=2..24 (-1 dispatch, -1 barrier).
  // [MODEL:Qwen3.8-Flash-Next] Unlock packed PLE key+value concat2 fusion at T=1 and M=2..24.
  if (config.is_qwen4_exp &&
      ((h == 2048U && config.num_experts == 256U) ||
       (h == 2560U && config.num_experts == 512U)) &&
      !has_bypass_lora(kp) && !has_bypass_lora(vp)) {
    if (total_m == 1U && w < 65536U && h < 65536U && kp.row_count == w &&
        vp.row_count == h && kp.in_features == ple_k &&
        vp.in_features == ple_k && kp.has_fwht64() == vp.has_fwht64()) {
      Ref c0{}, h0{}, s0{}, c1{}, h1{}, s1{};
      bool lv0 = false, lv1 = false;
      if (resolve_pretiled_affine_t1(kp, 1U, &c0, &h0, &s0, &lv0) &&
          resolve_pretiled_affine_t1(vp, 1U, &c1, &h1, &s1, &lv1) &&
          lv0 == lv1) {
        const U32 b0 = affine_nax_bits(kp.format);
        const U32 b1 = affine_nax_bits(vp.format);
        const U32 packed_bits = b0 | (b1 << 8U);
        const U32 rows_per_tg = ((w + h) >= 2048U) ? 8U : 4U;
        const U32 tgs = ((w + rows_per_tg - 1U) / rows_per_tg) +
                        ((h + rows_per_tg - 1U) / rows_per_tg);
        const char *fn = (!kp.has_fwht64() && (w + h) >= 2048U && b0 == 8U &&
                          b1 == 8U)
                             ? "omlx_m5_pretiled_qmv_affine_concat2_q8_r4_t1"
                             : "omlx_m5_pretiled_qmv_affine_concat2_t1";
        auto &d = e.emit("row_exact", fn, {.width = U64(tgs) * 64U},
                         {.width = 64U},
                         {ple_embed, c0, h0, s0, c1, h1, s1, ple_key,
                          ple_value});
        e.dynamic(
            d, 9,
            words({w, h, 0U, pretiled_k_flags(ple_k, lv0, kp.has_fwht64()),
                   packed_bits}));
        e.record_weight(kp, w, ple_k, "pretiled_qmv_t1",
                        "pretiled_affine_qmv_concat2_t1_v3", {},
                        "legacy_route_v1", {}, false, total_m);
        e.record_weight(vp, h, ple_k, "pretiled_qmv_t1",
                        "pretiled_affine_qmv_concat2_t1_v3", {},
                        "legacy_route_v1", {}, false, total_m);
        packed_ple_fused = true;
      }
    } else if (total_m >= 2U &&
               total_m <=
                   (detail::forward::q4_s10_wide_verify_enabled() ? 32U : 24U)) {
      const std::array<MaterializedWeightView, 2> ple_parts{kp, vp};
      const std::array<U32, 2> ple_ns{w, h};
      const std::array<Ref, 2> ple_outs{ple_key, ple_value};
      packed_ple_fused = try_hybrid_concat4_bm8_nax(
          e, ple_parts, ple_ns, ple_k, /*input_is_f16=*/false, ple_embed,
          ple_outs, total_m);
    }
  }
  if (!packed_ple_fused) {
    linear(e, kp, ple_embed, ple_key, w, ple_k, total_m);
    linear(e, vp, ple_embed, ple_value, h, ple_k, total_m);
  }

  // 4. Post-projection norm/gate + per-slot causal conv updating sb.conv_state.
  const U32 taps = U32(config.ple_conv_kernel_size),
            dilation = U32(config.ngram_size);
  const U32 ring = (taps - 1U) * dilation + 32U;
  const U32 tg_w = (h >= 256U) ? 256U : 32U;
  const Ref w_key = direct(b.get("ple_norm_key"), w);
  const Ref w_query = direct(b.get("ple_norm_query"), w);
  const Ref w_conv = direct(b.get("ple_norm_conv"), w);
  const Ref conv_w = direct(b.get("ple_conv1d"), U64(w) * taps);

  if (all_w_eq_1) {
    for (std::size_t s = 0; s < B; ++s) {
      const Impl &sp = *slots[s];
      const Block &sb = sp.blocks.at(b.layer_index);
      const U32 r_off = row_offs[s];
      const U32 pos_ph = 0xFF000000U | U32(s);
      Ref slot_key = row_slice_ref(ple_key, r_off, 1U, w);
      Ref slot_val = row_slice_ref(ple_value, r_off, 1U, h);
      Ref slot_hc = row_slice_ref(hc_hidden, r_off, 1U, w);
      auto &fused = e.emit("qwen_forward", "qwen4_ple_norm_gate_conv_t1",
                           {.width = tg_w, .height = streams}, {.width = tg_w},
                           {slot_key, slot_val, w_key, w_query, w_conv, conv_w,
                            sb.conv_state, slot_hc},
                           (s == 0U));
      const U64 off_f = e.dynamic(
          fused, 8,
          words({1U, pos_ph, h, streams, taps, dilation, ring,
                 word(float(config.rms_norm_eps))}));
      on_pos_patch(U32(s), off_f, 1U);
    }
    return;
  }

  auto &ngn =
      e.emit("qwen_forward", "qwen4_ple_norm_gate_norm",
             {.width = tg_w, .height = U64(total_m) * streams}, {.width = tg_w},
             {ple_key, hc_hidden, ple_value, w_key, w_query, w_conv, hc_normed},
             true);
  e.dynamic(ngn, 7, words({total_m, h, streams, word(float(config.rms_norm_eps))}));

  for (std::size_t s = 0; s < B; ++s) {
    const Impl &sp = *slots[s];
    const Block &sb = sp.blocks.at(b.layer_index);
    const U32 w_s = widths[s];
    const U32 r_off = row_offs[s];
    const U32 pos_ph = 0xFF000000U | U32(s);
    Ref slot_x = row_slice_ref(hc_normed, r_off, w_s, w);
    Ref slot_gated = row_slice_ref(ple_key, r_off, w_s, w);
    Ref slot_hc = row_slice_ref(hc_hidden, r_off, w_s, w);
    auto &conv_cmd =
        e.emit("qwen_forward", "qwen4_ple_conv", {.width = w}, {.width = 128},
               {slot_x, conv_w, slot_gated, sb.conv_state, slot_hc},
               (s == 0U));
    const U64 off_cv =
        e.dynamic(conv_cmd, 5, words({w_s, pos_ph, w, taps, dilation, ring}));
    on_pos_patch(U32(s), off_cv, 1U);
  }
}

Ref qsa_index_done_buf_{};

// Dual-model QSA indexer W4A8 prefill projection:
// - Qwen4-35B-A3B     (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA)
// - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA)
// Reuses (a8_qa, a8_sa, a8_ra) already emitted by attn_hc_read's fused mix_a8_g64.
void qsa_index_proj(Encoder &e, const Block &b, const Block &sb,
                    const Impl &so, bool use_w4a8 = false) {
  if (!sb.index_raw.buffer)
    return;
  const U32 nh = config.indexer_n_heads, d = config.indexer_head_dim;
  const U32 n = (nh + 1) * d;
  const auto &w = b.get("index_index_qk_proj");
  if (qsa_dense_k_only_eligible(e, so, w)) {
    const U32 row_off = nh * d;
    const U32 t = e.profile.capacity;
    const U32 sel_t = nax_effective_select_t(e, std::nullopt);
    const U32 defer_idx_bm8_cap =
        (config.is_qwen4_exp &&
         ((h == 2048U && config.num_experts == 256) ||
          (h == 2560U && config.num_experts == 512)))
            ? ((detail::forward::q4_s10_wide_verify_enabled() ||
                compiling_tree_verify_)
                   ? 32U
                   : 24U)
            : 8U;
    const bool can_defer =
        ((t == 1U) ||
         (t >= 2U && t <= defer_idx_bm8_cap && affine_nax_active() &&
          affine_nax_concat4_bm8_enabled())) &&
        std::getenv("OMLX_M5_DISABLE_QKV_IDX_CONCAT4") == nullptr;
    if (can_defer) {
      flush_pending_qsa_idx_proj(&e);
      pending_qsa_idx_proj_ = PendingQsaIdxProj{
          .enc = &e,
          .w = w,
          .in = norm,
          .out = index_qk,
          .n = d,
          .k = h,
          .k_only = true,
          .k_row_offset = row_off};
      return;
    }
    if (use_w4a8 &&
        try_linear_w4a8_base(e, w, norm, index_qk, n, h, std::nullopt, row_off,
                             n, d)) {
      return;
    }
    if (use_affine_nax_for_weight(w, sel_t)) {
      if (const auto *tw = affine_nax_cache->find(w.object_id);
          tw && tw->n == n && tw->k == h && !affine_nax_has_high_plane(tw->bits)) {
        flush_pending_qsa_idx_proj(&e);
        if (w.has_fwht64()) {
          linear_affine_nax_fwht64(e, *tw, norm, fwht_scratch, affine_nax_xs,
                                   index_qk, std::nullopt,
                                   silicon_tuning.gpu_cores, row_off, n, d);
        } else {
          linear_affine_nax(e, *tw, norm, affine_nax_xs, index_qk, std::nullopt,
                            silicon_tuning.gpu_cores, row_off, n, d);
        }
        e.record_weight(
            w, n, h, "affine_nax_m5_v1", "affine_nax_m5_v1", {},
            "linear_row_exact_portable_v1",
            affine_nax_group(e, *tw, std::nullopt, silicon_tuning.gpu_cores),
            true, std::nullopt);
        return;
      }
    }
  }
  if (use_w4a8 && try_linear_w4a8_base(e, w, norm, index_qk, n, h)) {
    emit_bypass_for_weight(e, w, norm, index_qk, n);
    return;
  }
  linear(e, w, norm, index_qk, n, h);
}

void qsa_index_body(Encoder &e, const Block &b, const Block &sb,
                    const Impl &so) {
  qsa_index_body_p5(e, b, sb, so);
}

void qsa_index_taps(Encoder &e, const Block &b, const Block &sb,
                    const Impl &so) {
  if (!sb.index_raw.buffer || !so.index_taps.buffer)
    return;
  const U32 t = e.profile.capacity;
  for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
    if (feature_layers[tap] != b.layer_index)
      continue;
    const U32 topk = config.indexer_budget / config.indexer_compress_ratio;
    Ref out{so.index_taps.buffer, U64(tap) * topk * 4, U64(topk) * 4};
    auto &copy =
        e.emit("qwen_forward", "omlx_m5_forward_last_row", {.width = 2U * topk},
               {.width = 128}, {index_selected, out});
    e.dynamic(copy, 2, words({t, 2U * topk}), 0);
  }
}

// [MODEL:Qwen3.8-Flash-Next] Check whether layer cur_bi end-of-layer 4-stream HC mean tap
// can be safely deferred and fused 0-ULP into layer cur_bi+1 attn_hc_read.
std::optional<U32> flash_next_deferrable_mean_tap(std::size_t cur_bi, U32 rows,
                                                  bool use_w4a8,
                                                  Ref features_ref) {
  if (feature_layers.empty() || dflash2_use_post_ple_l1_tap() ||
      hc_mean_tap_fuse_disabled()) {
    return std::nullopt;
  }
  const U32 streams = config.hc_count;
  const U32 rank = config.hc_lowrank;
  if (!(config.is_qwen4_exp && h == 2560U && config.num_experts == 512 &&
        streams == 4U && rank == 320U)) {
    return std::nullopt;
  }
  const U32 max_tap_rows =
      detail::forward::fn_s6_m16_hc_disabled() ? 8U : 16U;
  if (use_w4a8 || rows == 0U || rows > max_tap_rows ||
      features_ref.buffer == nullptr ||
      feature_layers.size() > 255U || hc_hidden.buffer == hc_up.buffer) {
    return std::nullopt;
  }
  if (hc_inject.bytes < mul(U64(rows) * streams * 2ULL, 2ULL) ||
      features_ref.bytes < mul(U64(rows) * U64(feature_layers.size()) * U64(h), 2ULL)) {
    return std::nullopt;
  }
  if (cur_bi + 1U >= blocks.size()) {
    return std::nullopt;
  }
  const auto &cur_b = blocks[cur_bi];
  const auto &next_b = blocks[cur_bi + 1U];
  if (next_b.ple || next_b.layer_index != cur_b.layer_index + 1U) {
    return std::nullopt;
  }
  std::optional<U32> matched_tap = std::nullopt;
  for (U32 tap = 0U; tap < feature_layers.size(); ++tap) {
    if (feature_layers[tap] == cur_b.layer_index) {
      if (matched_tap.has_value()) {
        return std::nullopt;
      }
      matched_tap = tap;
    }
  }
  if (!matched_tap.has_value()) {
    return std::nullopt;
  }
  if (rows == 1U) {
    if (hc_t1_mode() == HcT1Mode::SplitHiOcc || !hc_all_mivfp4_t512_eligible() ||
        !has_optional_kernel("qwen_forward",
                             "qwen4_hc_all_mivfp4_fwht_mean_tap_t512")) {
      return std::nullopt;
    }
  } else {
    if (!hc_all_mivfp4_bt_t512_eligible() ||
        !has_optional_kernel("qwen_forward",
                             "qwen4_hc_all_mivfp4_fwht_mean_tap_bt_t512")) {
      return std::nullopt;
    }
  }
  if (!next_b.operands.contains("attn_input_mix_weight_down") ||
      !next_b.operands.contains("attn_input_mix_weight_up") ||
      !next_b.operands.contains("attn_block_inject_weight")) {
    return std::nullopt;
  }
  const U32 w = h * streams;
  const auto eff_k = [](const MaterializedWeightView &v) {
    return v.padded_k ? v.padded_k : v.in_features;
  };
  const auto &dn = next_b.get("attn_input_mix_weight_down");
  const auto &up = next_b.get("attn_input_mix_weight_up");
  const auto &inj = next_b.get("attn_block_inject_weight");
  const bool dn_ok = dn.format == "mivfp4_gauss_g64_s16_v1" &&
                     dn.layout == "mivfp4_nax_lane_g64_v2" &&
                     dn.has_fwht64() && dn.in_features == w &&
                     dn.row_count == rank && eff_k(dn) == w;
  const bool up_ok = up.format == "mivfp4_gauss_g64_s16_v1" &&
                     up.layout == "mivfp4_nax_lane_g64_v2" &&
                     up.has_fwht64() && up.in_features == rank &&
                     up.row_count == w && eff_k(up) == rank;
  const bool inj_ok = inj.format == "oq_affine_q8_g64_bf16_v1" &&
                      (inj.layout == "oq_rowsplit_k128_v1" ||
                       inj.layout == "oq_nax_lane_g64_v2") &&
                      !inj.has_fwht64() && inj.in_features == w &&
                      inj.row_count == streams && eff_k(inj) == w;
  if (!dn_ok || !up_ok || !inj_ok) {
    return std::nullopt;
  }
  return matched_tap;
}

void qwen4_layers(Encoder &e, bool verify, bool split, U32 envelope,
                  Ref input_tokens, const Impl *state_owner = nullptr,
                  bool trunk_only = false, bool skip_final_hc = false,
                  bool *last_row_at_row0_out = nullptr) {
  if (last_row_at_row0_out != nullptr) {
    *last_row_at_row0_out = false;
  }
  const Impl &so = state_owner ? *state_owner : *this;
  const U32 t = e.profile.capacity, streams = config.hc_count;
  const bool last_layer_has_feature_tap = [&]() -> bool {
    if (feature_layers.empty() || blocks.empty()) {
      return false;
    }
    const U32 last_idx = blocks.back().layer_index;
    const U32 num_blocks = U32(blocks.size());
    if (dflash2_use_post_ple_l1_tap()) {
      return std::ranges::any_of(feature_layers, [&](U32 fl) {
        return fl + 1U == num_blocks;
      });
    }
    return std::ranges::any_of(feature_layers, [&](U32 fl) {
      return fl == last_idx;
    });
  }();
  const bool last_layer_prune_cfg =
      config.is_qwen4_exp && prefill_options_.allow_qwen4_last_layer_prune &&
      !detail::forward::env_flag_enabled(
          "OMLX_M5_DISABLE_Q4_S10_LAST_LAYER_PRUNE") &&
      !verify && !compiling_tree_verify_ && !inspect_tensors_workspace &&
      !route_trace.buffer && !blocks.empty() && !last_layer_has_feature_tap;
  const bool q4_w4a4 = use_w4a4_prefill(e, verify);
  const bool q4_w4a8 = !q4_w4a4 && use_w4a8_prefill(e, verify);
  if (q4_w4a4)
    e.profile.used_w4a4 = true;
  if (q4_w4a8)
    e.profile.used_w4a8 = true;
  auto &tile =
      e.emit("qwen_forward", "qwen4_tile", {.width = U64(t) * h * streams},
             {.width = 128}, {hidden, hc_hidden});
  e.dynamic(tile, 2, words({t, h, streams, 0}), 0);
  bool pending = false;
  bool hc_in_up = false;
  U32 inj_slot = 0u;
  if (!compiling_tree_verify_ &&
      std::ranges::any_of(blocks,
                          [](const Block &b) { return b.ple_resident; })) {
    auto &copy = e.emit("qwen_forward", "qwen4_commit_tokens", {.width = t},
                        {.width = 64}, {input_tokens, so.ple_tokens});
    e.dynamic(copy, 2, words({t, 0}), 0, 1);
  }
  const U32 shared_f_q4 = config.shared_expert_intermediate_size > 0
                              ? U32(config.shared_expert_intermediate_size)
                              : 0U;
  std::optional<U32> deferred_mean_tap = std::nullopt;
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const auto &b = blocks[bi];
    const auto &sb = so.blocks.at(bi);
    e.begin_stage("layer." + std::to_string(b.layer_index) + ".attention");
    if (b.ple) {
      if (pending) {
        hc_write(e, hc_in_up, inj_slot);
        hc_in_up = false;
        inj_slot = 0u;
        pending = false;
      } else if (hc_in_up) {
        auto &cp = e.emit("qwen_forward", "qwen4_copy_bf16",
                          {.width = U64(t) * h * streams}, {.width = 128},
                          {hc_up, hc_hidden});
        e.dynamic(cp, 2, words({t, h * streams}), 0);
        hc_in_up = false;
      }
      e.mark_sublayer("ple_layer", U16(b.layer_index));
      ple_layer(e, b, sb, so, q4_w4a8, input_tokens);
    }
    std::optional<bool> attn_mix_a8 = std::nullopt;
    if (q4_w4a8 && !block_input_w4a8_mixed_fwht(b)) {
      if (b.type == LayerType::full_attention) {
        if (can_w4a8_weight(b.get("attention_q"), q_out, h)) {
          attn_mix_a8 = b.get("attention_q").has_fwht64();
        }
      } else if (can_w4a8_weight(b.get("gdn_qkv"), conv, h)) {
        attn_mix_a8 = b.get("gdn_qkv").has_fwht64();
      }
    }
    // [MODEL:Qwen4-35B-A3B] Fuse post-PLE attn_hc_read feature tap at layer_id = target + 1 directly into hc_read epilogue (-5 dispatches, -5 barriers).
    // [MODEL:Qwen3.8-Flash-Next] Fuse layer L end-of-layer 4-stream HC mean tap into layer L+1 attn_hc_read (-10 dispatches, -10 barriers on T=1..8).
    std::optional<U32> fused_attn_tap = std::nullopt;
    if (!feature_layers.empty() && dflash2_use_post_ple_l1_tap()) {
      for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
        if (feature_layers[tap] + 1U == b.layer_index) {
          fused_attn_tap = tap;
          break;
        }
      }
    } else if (deferred_mean_tap.has_value()) {
      fused_attn_tap = deferred_mean_tap;
    }
    bool attn_tap_fused = false;
    e.mark_sublayer("hc_read", U16(b.layer_index));
    hc_read(e, b.get("attn_hc_norm"), b.get("attn_input_mix_weight_down"),
            b.get("attn_input_mix_weight_up"),
            &b.get("attn_block_inject_weight"), pending, q4_w4a8, &hc_in_up,
            &inj_slot, std::nullopt, Ref{}, attn_mix_a8, features,
            U32(feature_layers.size()), fused_attn_tap, &attn_tap_fused);
    if (deferred_mean_tap.has_value()) {
      if (!attn_tap_fused) {
        const Ref hc_tap_src = hc_in_up ? hc_up : hc_hidden;
        auto &cap = e.emit("qwen_forward", "qwen4_capture_hc_stream_mean",
                           {.width = U64(t) * h}, {.width = 128},
                           {hc_tap_src, features});
        e.dynamic(cap, 2,
                  words({t, h, streams, U32(feature_layers.size()),
                         *deferred_mean_tap}),
                  0);
      }
      deferred_mean_tap = std::nullopt;
    }
    if (!feature_layers.empty() && dflash2_use_post_ple_l1_tap()) {
      // [MODEL:Qwen4-35B-A3B] Non-intrusive post-PLE attn_hc_read feature tap at layer_id = target + 1 (SGLang PR #55681).
      for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
        if (feature_layers[tap] + 1U != b.layer_index)
          continue;
        if (attn_tap_fused && fused_attn_tap.has_value() &&
            tap == *fused_attn_tap)
          continue;
        auto &cap =
            e.emit("qwen_forward", "omlx_m5_forward_capture",
                   {.width = U64(t) * h}, {.width = 128}, {norm, features});
        e.dynamic(cap, 2, words({t, h, U32(feature_layers.size()), tap}), 0);
      }
    }
    if (b.type == LayerType::full_attention) {
      const bool last_layer_kv_only =
          last_layer_prune_cfg && bi + 1U == blocks.size() &&
          !deferred_mean_tap.has_value() && trunk_only && !b.ple;
      e.mark_sublayer("linear_attn_qkv", U16(b.layer_index));
      qsa_index_proj(e, b, sb, so, q4_w4a8);
      attention(e, b, split, envelope, false, {}, nullptr, std::nullopt,
                q4_w4a8, std::nullopt, q4_w4a4, {}, state_owner,
                last_layer_kv_only);
    } else
      gdn(e, b, verify, false, nullptr, std::nullopt, q4_w4a8, q4_w4a4,
          state_owner);
    if (last_layer_prune_cfg && bi + 1U == blocks.size() &&
        !deferred_mean_tap.has_value()) {
      if (trunk_only) {
        // Path A: non-final prefill chunk — all persistent states (KV, QSA, GDN,
        // PLE, DFlash2 features) for Layer 0..L-1 are already committed.
        // hc_hidden/hc_up/delta are chunk-local scratch overwritten by next chunk.
        flush_pending_qsa_idx_proj(&e);
        return;
      }
      if (skip_final_hc && t > 1U &&
          has_optional_kernel("qwen_forward", "qwen4_inject_last_row")) {
        // Path B: final prefill chunk — only row (actual_t - 1) feeds lm_head.
        // Inject row (actual_t - 1) into row 0 of the non-aliasing HC buffer,
        // run Layer L-1 mlp_hc_read + mlp + hc_write at M=1, leaving completed
        // 4-stream HC vector in hc_hidden[0].
        e.begin_stage("layer." + std::to_string(b.layer_index) + ".mlp");
        const U32 w_hc = h * streams;
        const Ref hc_src_last = hc_in_up ? hc_up : hc_hidden;
        const Ref hc_dst_last = hc_in_up ? hc_hidden : hc_up;
        auto &inj_last = e.emit("qwen_forward", "qwen4_inject_last_row",
                                {.width = w_hc}, {.width = 256},
                                {hc_src_last, delta, hc_inject, hc_dst_last});
        // Word 0 (rows) is patched dynamically to actual_t at runtime; word 3
        // (inj_off) stays at static capacity stride matching attn_hc_read's inj_out_off.
        e.dynamic(inj_last, 4, words({t, h, streams, inj_slot * t * streams}),
                  0U);
        bool tail_hc_in_up = !hc_in_up;
        U32 tail_inj_slot = 0U;
        const Ref tail_hc_ref{hc_dst_last.buffer, hc_dst_last.offset,
                              mul(U64(w_hc), 2ULL)};
        e.mark_sublayer("hc_read", U16(b.layer_index));
        hc_read(e, b.get("mlp_hc_norm"), b.get("mlp_input_mix_weight_down"),
                b.get("mlp_input_mix_weight_up"),
                &b.get("mlp_block_inject_weight"), /*deferred=*/false,
                /*use_w4a8=*/false, &tail_hc_in_up, &tail_inj_slot,
                /*explicit_t=*/1U, tail_hc_ref);
        mlp(e, b, b.layer_index, /*use_hidden=*/false, /*explicit_t=*/1U,
            /*io_sq_slot=*/nullptr, /*out_sq_slot=*/std::nullopt,
            /*next_layer_needs_a8=*/false, /*use_w4a8=*/false, /*verify=*/false,
            /*use_w4a4=*/false);
        hc_write(e, tail_hc_in_up, tail_inj_slot, /*explicit_t=*/1U);
        if (last_row_at_row0_out != nullptr) {
          *last_row_at_row0_out = true;
        }
        flush_pending_qsa_idx_proj(&e);
        return;
      }
    }
    e.begin_stage("layer." + std::to_string(b.layer_index) + ".mlp");
    // Dual-model zero-requant MLP mix_a8 fusion:
    // - Qwen4-35B-A3B     (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256x8 MoE, 30L GDN + 10L QSA)
    // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA)
    // Emits (a8_qa, a8_sa, a8_ra) once inside mlp_hc_read; moe_router reads BF16 norm
    // without touching cached_a8_quant, so routed W4A8 MoE + shared_expert reuse it with 0 re-quant.
    std::optional<bool> mlp_mix_a8 = std::nullopt;
    if (q4_w4a8 && !block_mlp_w4a8_mixed_fwht(b)) {
      if (b.moe) {
        const auto &egw = b.get("moe_expert_gate");
        const auto &euw = b.get("moe_expert_up");
        const auto &edw = b.get("moe_expert_down");
        const bool moe_ok =
            moe_nax_ws.active &&
            moe_w4a8_nax_runtime_eligible(context, libraries) &&
            moe_nax_weight_eligible(egw, euw, edw, h, f);
        const bool sh_ok =
            shared_f_q4 > 0U && b.operands.contains("moe_shared_mlp_gate") &&
            can_w4a8_weight(b.get("moe_shared_mlp_gate"), shared_f_q4, h);
        if (!moe_override && (moe_ok || sh_ok)) {
          mlp_mix_a8 = block_mlp_w4a8_fwht64(b);
        }
      } else if (can_w4a8_weight(b.get("mlp_gate"), dense_f, h)) {
        mlp_mix_a8 = b.get("mlp_gate").has_fwht64();
      }
    }
    e.mark_sublayer("hc_read", U16(b.layer_index));
    hc_read(e, b.get("mlp_hc_norm"), b.get("mlp_input_mix_weight_down"),
            b.get("mlp_input_mix_weight_up"), &b.get("mlp_block_inject_weight"),
            true, q4_w4a8, &hc_in_up, &inj_slot, std::nullopt, Ref{},
            mlp_mix_a8);
    mlp(e, b, b.layer_index, false, {}, nullptr, std::nullopt, false, q4_w4a8,
        verify, q4_w4a4);
    pending = true;
    if (!feature_layers.empty() && !dflash2_use_post_ple_l1_tap()) {
      // Flash-Next (incoai) DFlash2: completed 0-based Qwen4 layer outputs
      // averaged across all 4 hyper-connection streams.
      if (const auto deferred_tap =
              flash_next_deferrable_mean_tap(bi, t, q4_w4a8, features);
          deferred_tap.has_value()) {
        deferred_mean_tap = deferred_tap;
      } else {
        for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
          if (feature_layers[tap] != b.layer_index)
            continue;
          if (pending) {
            hc_write(e, hc_in_up, inj_slot);
            hc_in_up = false;
            inj_slot = 0u;
            pending = false;
          }
          const Ref hc_tap_src = hc_in_up ? hc_up : hc_hidden;
          auto &cap = e.emit("qwen_forward", "qwen4_capture_hc_stream_mean",
                             {.width = U64(t) * h}, {.width = 128},
                             {hc_tap_src, features});
          e.dynamic(cap, 2,
                    words({t, h, streams, U32(feature_layers.size()), tap}), 0);
        }
      }
    }
  }
  if (trunk_only || skip_final_hc) {
    if (pending) {
      hc_write(e, hc_in_up, inj_slot);
    } else if (hc_in_up) {
      auto &cp = e.emit("qwen_forward", "qwen4_copy_bf16",
                        {.width = U64(t) * h * streams}, {.width = 128},
                        {hc_up, hc_hidden});
      e.dynamic(cp, 2, words({t, h * streams}), 0);
    }
    return;
  }
  std::optional<U32> fused_tail_tap = std::nullopt;
  if (!feature_layers.empty() && dflash2_use_post_ple_l1_tap()) {
    for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
      if (feature_layers[tap] + 1U == U32(blocks.size())) {
        fused_tail_tap = tap;
        break;
      }
    }
  }
  bool tail_tap_fused = false;
  e.mark_sublayer("hc_read", U16(blocks.size()));
  hc_read(e, final_norm, final_hc_down, final_hc_up, nullptr, pending, q4_w4a8,
          &hc_in_up, &inj_slot, std::nullopt, Ref{}, std::nullopt, features,
          U32(feature_layers.size()), fused_tail_tap, &tail_tap_fused);
  if (!feature_layers.empty() && dflash2_use_post_ple_l1_tap()) {
    // [MODEL:Qwen4-35B-A3B] Tail feature tap when target_layer_id + 1 == num_layers.
    for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
      if (feature_layers[tap] + 1U != U32(blocks.size()))
        continue;
      if (tail_tap_fused && fused_tail_tap.has_value() &&
          tap == *fused_tail_tap)
        continue;
      auto &cap =
          e.emit("qwen_forward", "omlx_m5_forward_capture",
                 {.width = U64(t) * h}, {.width = 128}, {norm, features});
      e.dynamic(cap, 2, words({t, h, U32(feature_layers.size()), tap}), 0);
    }
  }
  if (hc_in_up) {
    auto &cp = e.emit("qwen_forward", "qwen4_copy_bf16",
                      {.width = U64(t) * h * streams}, {.width = 128},
                      {hc_up, hc_hidden});
    e.dynamic(cp, 2, words({t, h * streams}), 0);
  }
}

struct CheckpointRecurrentEntry {
  Ref ref{};
  bool is_gdn_state0_f32 = false;
};

std::vector<CheckpointRecurrentEntry>
checkpoint_recurrent_entries(U32 position) const {
  std::vector<CheckpointRecurrentEntry> entries;
  const U64 expected_gdn_f32_bytes =
      (config.linear_num_value_heads > 0 && config.linear_value_head_dim > 0 &&
       config.linear_key_head_dim > 0 &&
       (config.linear_key_head_dim % 32) == 0)
          ? (U64(config.linear_num_value_heads) *
             U64(config.linear_value_head_dim) *
             U64(config.linear_key_head_dim) * 4ULL)
          : 0ULL;
  for (const auto &b : blocks) {
    if (!block_uses_kv_page_pool(b)) {
      const bool is_f32_gdn_s0 =
          (b.type == LayerType::linear_attention &&
           expected_gdn_f32_bytes > 0ULL &&
           b.state0.bytes == expected_gdn_f32_bytes);
      entries.push_back({b.state0, is_f32_gdn_s0});
      entries.push_back({b.state1, false});
    }
    if (b.ple)
      entries.push_back({b.conv_state, false});
    if (b.index_raw.buffer) {
      const U32 ratio = config.indexer_compress_ratio,
                d = config.indexer_head_dim;
      const U32 complete = position / ratio;
      entries.push_back({{b.index_pooled.buffer, 0, U64(complete) * d * 2},
                         false});
      // Unconditionally snapshot the full 64-token (16 KiB) index_raw ring so
      // non-64-aligned frontiers never hit a 64-slot ring wrap split and every
      // checkpoint shares a fixed slot layout for static UMA copy plans.
      entries.push_back({{b.index_raw.buffer, 0, b.index_raw.bytes}, false});
    }
  }
  if (ple_tokens.buffer) {
    const U32 n = std::min(position, U32(config.ngram_size - 1));
    entries.push_back(
        {{ple_tokens.buffer, U64(position - n) * 4, U64(n) * 4}, false});
  }
  return entries;
}

std::vector<Ref> checkpoint_recurrent_refs(U32 position) const {
  const auto entries = checkpoint_recurrent_entries(position);
  std::vector<Ref> refs;
  refs.reserve(entries.size());
  for (const auto &entry : entries) {
    refs.push_back(entry.ref);
  }
  return refs;
}

bool qwen4_moe11(Encoder &e, const Block &b,
                 std::optional<U32> explicit_t = {}) {
  const U32 t = explicit_t.value_or(e.profile.capacity);
  const U32 num_exp = U32(config.num_experts);
  const U32 top_k = U32(config.num_experts_per_token);
  const U32 shared_f = config.shared_expert_intermediate_size > 0
                           ? U32(config.shared_expert_intermediate_size)
                           : 0U;
  // [MODEL:Qwen4-35B-A3B] Route E=256, h=2048 MoE to bucketed moe_nax for M>=9.
  if (!config.is_qwen4_exp || t < 1U || t > q4_moe9_bt_max_rows(num_exp, h) ||
      !b.operands.contains("moe_shared_gate") ||
      !b.operands.contains("moe_shared_mlp_gate") ||
      !b.operands.contains("moe_shared_mlp_up") ||
      !b.operands.contains("moe_shared_mlp_down"))
    return false;
  const auto &router_w = b.get("moe_router"), &sg = b.get("moe_shared_gate");
  const auto &g = b.get("moe_expert_gate"), &u = b.get("moe_expert_up"),
             &d = b.get("moe_expert_down");
  const auto &gs = b.get("moe_shared_mlp_gate"),
             &us = b.get("moe_shared_mlp_up"),
             &ds = b.get("moe_shared_mlp_down");
  if (is_overridden(router_w) || is_overridden(sg) || is_overridden(g) ||
      is_overridden(u) || is_overridden(d) || is_overridden(gs) ||
      is_overridden(us) || is_overridden(ds))
    return false;
  const auto *aff_cache = affine_nax_active() ? affine_nax_cache.get() : nullptr;
  if (!can_qwen4_moe_oq_bt(g, u, d, gs, us, ds, aff_cache, t, h, f, shared_f,
                           top_k, num_exp, product, gate))
    return false;
  bool fused_sgate = false;
  const std::optional<U32> tok_w0 =
      explicit_t.has_value() ? std::nullopt : std::optional<U32>{0U};
  if (!(moe_nax_ws.router_done.buffer != nullptr &&
        emit_moe9_router_qwen4_fused_bt(
            e, router_w, &sg, aff_cache, norm, zero, router, route_ids,
            route_scores, shared_gate, moe_nax_ws.router_done, t, h, num_exp,
            top_k, config.norm_topk_prob, 0U, explicit_t, &fused_sgate))) {
    linear(e, router_w, norm, router, num_exp, h, explicit_t);
    auto &rt = e.emit("qwen_forward", "qwen4_router",
                      {.width = 32, .height = t}, {.width = 32},
                      {router, route_ids, route_scores});
    e.dynamic(rt, 3, words({t, num_exp, top_k, U32(config.norm_topk_prob)}),
              tok_w0);
  }
  if (!fused_sgate) {
    linear(e, sg, norm, shared_gate, 1U, h, explicit_t);
  }
  Ref swiglu_in = norm;
  if (g.has_fwht64()) {
    detail::forward::emit_fwht64_bf16(e, norm, fwht_scratch, h, explicit_t);
    swiglu_in = fwht_scratch;
  }
  return emit_qwen4_moe_oq_bt(e, g, u, d, gs, us, ds, aff_cache, swiglu_in,
                              route_ids, route_scores, shared_gate, product,
                              gate, delta, t, h, f, shared_f, top_k, num_exp,
                              explicit_t);
}
