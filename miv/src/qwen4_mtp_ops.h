// Family-specific input fusion and hyper-connections; uses the shared Metal
// primitives.
struct Q4HcBuffers {
  Ref hyper{};
  Ref hc_up{};
  Ref hc_norm{};
  Ref hc_norm_fwht{};
  Ref hc_down{};
  Ref inject_pp{};
  Ref inject_unfused{};
  Ref out_norm{};
};

void q4_stem_from_hyper(Encoder &e, Ref hyper_src, Ref hyper_dst, Ref hc_norm,
                        Ref hc_up, U32 rows, bool dynamic) {
  mtp_hc_deferred_pending_ = false;
  mtp_hc_in_up_ = false;
  mtp_hc_inj_slot_ = 0u;
  mtp_hc_fused_active_ = false;
  const U32 w = trunk_width(), streams = config.hc_count;
  const std::optional<U32> tw = dynamic ? std::optional<U32>{0} : std::nullopt;
  const std::optional<U32> fixed =
      dynamic ? std::nullopt : std::optional<U32>{rows};
  auto norm = [&](Ref x, const MaterializedWeightView &weight, Ref y, U32 dim) {
    auto &n = e.emit("qwen_forward", "qwen4_group_norm",
                     {.width = 32, .height = rows}, {.width = 32},
                     {x, direct(weight, dim), y});
    e.dynamic(n, 3, words({rows, dim, 1, word(float(config.rms_norm_eps))}),
              tw);
  };
  norm(get("embed_out"), pre_fc_norm_embedding, get("stem_e"), h);
  norm(hyper_src, pre_fc_norm_hidden, hc_norm, w);
  emit_linear(e, fc_weight, get("stem_e"), get("hidden"), h, h, fixed);
  const U32 batched_rows = rows * streams;
  const bool can_batch_fc_hidden =
      !dynamic && streams > 1U && batched_rows <= priming_cap &&
      U64(batched_rows) * U64(h) * 2ULL <= hc_up.bytes &&
      (!f16_row_scale.buffer ||
       U64(batched_rows) * 4ULL <= f16_row_scale.bytes) &&
      (!affine_nax_xs.buffer ||
       U64(affine_nax_mp(batched_rows)) * U64(std::max(1U, h / 64U)) * 4ULL <=
           affine_nax_xs.bytes) &&
      (!fwht_scratch.buffer ||
       U64(batched_rows) * U64(h) * 2ULL <= fwht_scratch.bytes) &&
      U64(batched_rows) * U64((h + 31U) / 32U) * 4ULL <= get("sums").bytes;
  if (can_batch_fc_hidden) {
    // hc_norm is already contiguous [rows * streams, h]; project all HC
    // streams in a single M = rows * streams GEMM instead of 4 serial loops.
    emit_linear(e, fc_hidden, hc_norm, hc_up, h, h,
                std::optional<U32>{batched_rows});
    auto &tile = e.emit("qwen_forward", "qwen4_tile",
                        {.width = U64(rows) * w}, {.width = 128},
                        {get("hidden"), hyper_dst});
    e.dynamic(tile, 2, words({rows, h, streams, 0}));
    auto &add = e.emit("qwen_forward", "omlx_m5_forward_add",
                       {.width = U64(rows) * w}, {.width = 128},
                       {hyper_dst, hc_up});
    e.dynamic(add, 2, words({rows, w}));
    return;
  }
  for (U32 i = 0; i < streams; ++i) {
    const auto params = words({rows, h, streams, i});
    auto &g =
        e.emit("qwen_forward", "qwen4_stream_get", {.width = U64(rows) * h},
               {.width = 128}, {hc_norm, get("stem_h")});
    e.dynamic(g, 2, params, tw);
    emit_linear(e, fc_hidden, get("stem_h"), get("stem_e"), h, h, fixed);
    auto &p = e.emit("qwen_forward", "qwen4_stream_put",
                     {.width = U64(rows) * h}, {.width = 128},
                     {get("stem_e"), get("hidden"), hyper_dst});
    e.dynamic(p, 3, params, tw);
  }
}

void q4_stem(Encoder &e, Ref trunk, U32 rows, U32 mode, bool dynamic,
             U64 *stem_offset) {
  const U32 w = trunk_width(), streams = config.hc_count;
  auto &sel = e.emit("qwen_forward", "qwen4_stem_select",
                     {.width = U64(rows) * w}, {.width = 128},
                     {trunk, get("pending_trunk_normed"), get("chain_hidden"),
                      get("mtp_hyper")});
  U64 off = e.dynamic(sel, 4, words({w, rows, mode, streams, 0}),
                      dynamic ? std::optional<U32>{1} : std::nullopt);
  if (stem_offset)
    *stem_offset = off;
  q4_stem_from_hyper(e, get("mtp_hyper"), get("mtp_hyper"), get("mtp_hc_norm"),
                     get("mtp_hc_up"), rows, dynamic);
}

static constexpr U32 kMtpHcSyncSlotCount = 128u;
static constexpr U64 kMtpHcSyncSlotBytes = 64ULL;
std::unique_ptr<MetalBuffer> mtp_hc_sync_buf_;
std::unique_ptr<MetalBuffer> mtp_hc_inject_pp_buf_;
std::unique_ptr<MetalBuffer> mtp_hc_normed_fwht_buf_;
U32 mtp_hc_sync_slot_cursor_ = 0u;
std::optional<bool> mtp_hc_all_t512_supported_;
std::optional<bool> mtp_hc_all_mivfp4_t512_supported_;
std::optional<bool> mtp_hc_all_mivfp4_bt_t512_supported_;
std::optional<bool> mtp_hc_all_q8_bt_t512_supported_;
std::optional<bool> mtp_hc_down_mivfp4_bt_supported_;
bool mtp_hc_deferred_pending_ = false;
bool mtp_hc_in_up_ = false;
U32 mtp_hc_inj_slot_ = 0u;
bool mtp_hc_fused_active_ = false;

enum class MtpHcT1Mode : U32 { FusedT512 = 0u, SplitHiOcc = 1u };

static MtpHcT1Mode mtp_hc_t1_mode() noexcept {
  if (const char *env = std::getenv("OMLX_M5_HC_MODE");
      env != nullptr && std::string_view(env) == "split_hiocc") {
    return MtpHcT1Mode::SplitHiOcc;
  }
  return MtpHcT1Mode::FusedT512;
}

static bool mtp_hc_all_bt_enabled() noexcept {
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

static bool mtp_hc_fused_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_MTP_HC_FUSED");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

static bool mtp_hc_mivfp4_fused_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_MIVFP4_FUSED");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

static bool mtp_hc_up_mix_bt_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_BT");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

static bool mtp_hc_80tg_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_80TG");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  return true;
}

const char *mtp_hc_fn_suffix() const noexcept {
  return (h == 2048U && U32(config.hc_lowrank) == 256U) ? "_h2048_r256" : "";
}

std::string mtp_hc_fn(std::string_view base) const {
  return std::string(base) + mtp_hc_fn_suffix();
}

bool mtp_hc_geom_supported() const noexcept {
  const U32 rank = U32(config.hc_lowrank);
  return config.hc_count == 4 &&
         ((h == 2560U && rank == 320U) || (h == 2048U && rank == 256U));
}

bool mtp_hc_all_t512_eligible() {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_T512");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (!mtp_hc_all_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = mtp_hc_fn("qwen4_hc_all_q8_t512");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    mtp_hc_all_t512_supported_ = (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *mtp_hc_all_t512_supported_;
}

bool mtp_hc_all_mivfp4_t512_eligible() {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_T512");
      env != nullptr && std::string_view(env) == "1") {
    return false;
  }
  if (!mtp_hc_all_mivfp4_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = mtp_hc_fn("qwen4_hc_all_mivfp4_t512");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    mtp_hc_all_mivfp4_t512_supported_ =
        (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *mtp_hc_all_mivfp4_t512_supported_;
}

bool mtp_hc_all_mivfp4_bt_t512_eligible() {
  if (!mtp_hc_all_bt_enabled()) {
    return false;
  }
  if (!mtp_hc_all_mivfp4_bt_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const bool icb = context.capabilities().profile.compute_icb_eligible;
    const std::string fn_fwht = mtp_hc_fn("qwen4_hc_all_mivfp4_fwht_bt_t512");
    const std::string fn_mix = mtp_hc_fn("qwen4_hc_all_mivfp4_bt_t512");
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
    mtp_hc_all_mivfp4_bt_t512_supported_ =
        (p_fwht.max_threads_per_threadgroup >= 512ULL &&
         p_mix.max_threads_per_threadgroup >= 512ULL);
  }
  return *mtp_hc_all_mivfp4_bt_t512_supported_;
}

bool mtp_hc_all_q8_bt_t512_eligible() {
  if (!mtp_hc_all_bt_enabled()) {
    return false;
  }
  if (!mtp_hc_all_q8_bt_t512_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = mtp_hc_fn("qwen4_hc_all_q8_bt_t512");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    mtp_hc_all_q8_bt_t512_supported_ =
        (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *mtp_hc_all_q8_bt_t512_supported_;
}

bool mtp_hc_down_mivfp4_bt_eligible() {
  if (!mtp_hc_up_mix_bt_enabled()) {
    return false;
  }
  if (!mtp_hc_down_mivfp4_bt_supported_.has_value()) {
    const std::string lib_key = "qwen.forward.library.qwen_forward";
    context.register_library(
        {.key = lib_key,
         .path = libraries / "omlx_m5_qwen_forward.metallib"});
    const std::string fn = mtp_hc_fn("qwen4_hc_down_inject_mivfp4_bt");
    const auto pinfo = context.warmup_pipeline(
        {.key = "qwen.forward." + fn,
         .library_key = lib_key,
         .function_name = fn,
         .variant = "fixed-qwen",
         .support_indirect_command_buffers =
             context.capabilities().profile.compute_icb_eligible});
    mtp_hc_down_mivfp4_bt_supported_ =
        (pinfo.max_threads_per_threadgroup >= 512ULL);
  }
  return *mtp_hc_down_mivfp4_bt_supported_;
}

static U32 mtp_hc_all_physical_gpu_cores() noexcept {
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

static U32 mtp_hc_all_select_grid_tgs(U32 configured_cores,
                                      U32 max_blks = 80u) noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_FUSED_ALL");
      env != nullptr && std::string_view(env) == "1") {
    return 0u;
  }
  const U32 phys = mtp_hc_all_physical_gpu_cores();
  if (phys == 0u || max_blks == 0u)
    return 0u;
  U32 cap = std::min<U32>(phys, std::min<U32>(80u, max_blks));
  if (configured_cores > 0u && configured_cores < 64u)
    cap = std::min<U32>(cap, configured_cores);
  return cap;
}

Ref ensure_mtp_hc_sync_buf() {
  if (!mtp_hc_sync_buf_) {
    auto buf = std::make_unique<MetalBuffer>(
        context.make_buffer(U64(kMtpHcSyncSlotCount) * kMtpHcSyncSlotBytes));
    buf->zero();
    mtp_hc_sync_buf_ = std::move(buf);
  }
  return Ref{mtp_hc_sync_buf_.get(), 0, mtp_hc_sync_buf_->size()};
}

static constexpr U32 kMtpHcFusedMaxRows = 40u;

Ref ensure_mtp_hc_inject_buf() {
  if (!mtp_hc_inject_pp_buf_) {
    const U64 max_rows = std::max<U64>(U64(priming_cap), U64(kMtpHcFusedMaxRows));
    const U64 bytes = max_rows * U64(config.hc_count) * 2ULL * 2ULL;
    auto buf = std::make_unique<MetalBuffer>(context.make_buffer(bytes));
    buf->zero();
    mtp_hc_inject_pp_buf_ = std::move(buf);
  }
  return Ref{mtp_hc_inject_pp_buf_.get(), 0, mtp_hc_inject_pp_buf_->size()};
}

Ref ensure_mtp_hc_normed_fwht_buf(U32 w) {
  const U64 need = U64(kMtpHcFusedMaxRows) * U64(w) * 2ULL;
  if (!mtp_hc_normed_fwht_buf_ || mtp_hc_normed_fwht_buf_->size() < need) {
    mtp_hc_normed_fwht_buf_ =
        std::make_unique<MetalBuffer>(context.make_private_buffer(need));
  }
  return Ref{mtp_hc_normed_fwht_buf_.get(), 0, mtp_hc_normed_fwht_buf_->size()};
}

static bool mtp_hc_is_nax_v2(const MaterializedWeightView &v) {
  return v.format == "oq_affine_q8_g64_bf16_v1" &&
         v.layout == "oq_nax_lane_g64_v2" && !v.has_fwht64();
}

static bool mtp_hc_is_mivfp4_v2(const MaterializedWeightView &v) {
  return v.format == "mivfp4_gauss_g64_s16_v1" &&
         v.layout == "mivfp4_nax_lane_g64_v2";
}

static bool mtp_hc_weight_eligible(const MaterializedWeightView &v) {
  return (v.format == "oq_affine_q8_g64_bf16_v1" &&
          v.layout == "oq_rowsplit_k128_v1" && !v.has_fwht64()) ||
         mtp_hc_is_nax_v2(v);
}

static bool mtp_hc_down_up_eligible(const MaterializedWeightView &v) {
  return mtp_hc_weight_eligible(v) || mtp_hc_is_mivfp4_v2(v);
}

static U64 mtp_hc_eff_k(const MaterializedWeightView &v) {
  return v.padded_k ? v.padded_k : v.in_features;
}

bool mtp_hc_site_fused_eligible(const std::string &pre, bool inject) const {
  const U32 streams = config.hc_count, w = trunk_width(),
            rank = config.hc_lowrank;
  if (!mtp_hc_geom_supported())
    return false;
  const auto dn_it = q4_weights.find(pre + "input_mix_weight_down");
  const auto up_it = q4_weights.find(pre + "input_mix_weight_up");
  if (dn_it == q4_weights.end() || up_it == q4_weights.end() ||
      !q4_weights.contains(pre + "hc_norm"))
    return false;
  const auto &down = dn_it->second;
  const auto &up_w = up_it->second;
  const bool any_mivfp4 =
      mtp_hc_is_mivfp4_v2(down) || mtp_hc_is_mivfp4_v2(up_w);
  if (any_mivfp4 && !mtp_hc_mivfp4_fused_enabled())
    return false;
  if (!mtp_hc_down_up_eligible(down) || !mtp_hc_down_up_eligible(up_w) ||
      down.in_features != w || down.row_count != rank ||
      mtp_hc_eff_k(down) != w || up_w.in_features != rank ||
      up_w.row_count != w || (mtp_hc_eff_k(up_w) % 64u) != 0u ||
      (mtp_hc_is_mivfp4_v2(up_w) && mtp_hc_eff_k(up_w) != rank))
    return false;
  if (inject) {
    const auto inj_it = q4_weights.find(pre + "block_inject_weight");
    if (inj_it == q4_weights.end())
      return false;
    const auto &inj = inj_it->second;
    if (!mtp_hc_weight_eligible(inj) || inj.in_features != w ||
        inj.row_count != streams || mtp_hc_eff_k(inj) != w)
      return false;
  }
  return true;
}

bool mtp_hc_all_sites_fused_eligible(U32 rows) const {
  return mtp_hc_fused_enabled() && rows >= 1u && rows <= kMtpHcFusedMaxRows &&
         mtp_hc_site_fused_eligible(
             mtp_prefix + "layers.0.attn_hyper_connection.", true) &&
         mtp_hc_site_fused_eligible(
             mtp_prefix + "layers.0.mlp_hyper_connection.", true) &&
         mtp_hc_site_fused_eligible(mtp_prefix + "hyper_connection_mixer.",
                                    false);
}

Q4HcBuffers default_q4_hc_buffers() {
  return Q4HcBuffers{
      .hyper = get("mtp_hyper"),
      .hc_up = get("mtp_hc_up"),
      .hc_norm = get("mtp_hc_norm"),
      .hc_norm_fwht = {},
      .hc_down = get("mtp_hc_down"),
      .inject_pp = {},
      .inject_unfused = get("mtp_inject"),
      .out_norm = get("norm"),
  };
}

void q4_hc_read_with(Encoder &e, const std::string &pre, U32 rows, bool dynamic,
                     bool inject, const Q4HcBuffers &hb) {
  const U32 streams = config.hc_count, w = trunk_width(),
            rank = config.hc_lowrank;
  const std::optional<U32> tw = dynamic ? std::optional<U32>{0} : std::nullopt;
  const std::optional<U32> fixed =
      dynamic ? std::nullopt : std::optional<U32>{rows};
  const auto &nw = q4_weights.at(pre + "hc_norm");
  const auto &down = q4_weights.at(pre + "input_mix_weight_down");
  const auto &up_w = q4_weights.at(pre + "input_mix_weight_up");
  const MaterializedWeightView *injection =
      inject ? &q4_weights.at(pre + "block_inject_weight") : nullptr;
  const auto hc_code = [&](const MaterializedWeightView &v) {
    return plane(v, (mtp_hc_is_nax_v2(v) || mtp_hc_is_mivfp4_v2(v))
                        ? "nax_codes"
                        : "code");
  };
  const auto hc_scale = [&](const MaterializedWeightView &v) {
    if (mtp_hc_is_mivfp4_v2(v))
      return plane(v, "nax_ms");
    return plane(v, mtp_hc_is_nax_v2(v) ? "nax_sb" : "scale");
  };
  const auto hc_bias = [&](const MaterializedWeightView &v) {
    if (mtp_hc_is_mivfp4_v2(v))
      return plane(v, "nax_ms");
    return plane(v, mtp_hc_is_nax_v2(v) ? "nax_sb" : "bias");
  };
  if (pre == mtp_prefix + "layers.0.attn_hyper_connection.") {
    mtp_hc_deferred_pending_ = false;
    mtp_hc_in_up_ = false;
    mtp_hc_inj_slot_ = 0u;
    mtp_hc_fused_active_ = mtp_hc_all_sites_fused_eligible(rows);
  }
  const bool use_fused =
      mtp_hc_fused_active_ ||
      (!mtp_hc_deferred_pending_ && !mtp_hc_in_up_ && mtp_hc_fused_enabled() &&
       rows >= 1u && rows <= kMtpHcFusedMaxRows &&
       mtp_hc_site_fused_eligible(pre, inject));
  if (use_fused) {
    const auto &inj = injection ? *injection : down;
    const bool down_mivfp4 = mtp_hc_is_mivfp4_v2(down);
    const bool up_mivfp4 = mtp_hc_is_mivfp4_v2(up_w);
    const bool any_mivfp4 = down_mivfp4 || up_mivfp4;
    const U32 flags = U32(mtp_hc_is_nax_v2(down)) |
                      (U32(mtp_hc_is_nax_v2(inj)) << 1u) |
                      (U32(mtp_hc_is_nax_v2(up_w)) << 2u) |
                      (U32(down_mivfp4) << 3u) | (U32(up_mivfp4) << 4u) |
                      (U32(down.has_fwht64()) << 5u) |
                      (U32(up_w.has_fwht64()) << 6u);
    const bool deferred = mtp_hc_deferred_pending_;
    mtp_hc_deferred_pending_ = false;
    const bool src_is_up = mtp_hc_in_up_;
    const Ref hc_src = src_is_up ? hb.hc_up : hb.hyper;
    const Ref hc_dst = src_is_up ? hb.hyper : hb.hc_up;
    const Ref pp_buf =
        hb.inject_pp.buffer ? hb.inject_pp : ensure_mtp_hc_inject_buf();
    const Ref inj_buf = mtp_hc_fused_active_ ? pp_buf : hb.inject_unfused;
    const U32 cur_inj = mtp_hc_inj_slot_;
    const U32 next_inj = cur_inj ^ 1u;
    const U32 inj_in_off = mtp_hc_fused_active_ ? (cur_inj * rows * streams) : 0u;
    const U32 inj_out_off =
        mtp_hc_fused_active_ ? (next_inj * rows * streams) : 0u;
    const auto resolve_fwht_buf = [&]() {
      return hb.hc_norm_fwht.buffer ? hb.hc_norm_fwht
                                    : ensure_mtp_hc_normed_fwht_buf(w);
    };

    const U32 max_blks_t512 =
        (h == 2048U && rank == 256U && mtp_hc_80tg_enabled()) ? 80u
                                                              : (rank / 4u);
    if (rows == 1u && !dynamic && mtp_hc_t1_mode() == MtpHcT1Mode::SplitHiOcc) {
      auto &d = e.emit(
          "qwen_forward", mtp_hc_fn("qwen4_hc_norm_down_inject_mivfp4_t160"),
          {.width = 32, .height = U64(rank / 2u) * 8ULL, .depth = 1},
          {.width = 32, .height = 8},
          {hc_src, get("delta"), direct(nw, w), hc_dst, hb.hc_norm,
           hc_code(down), hc_scale(down), hc_bias(down), hc_code(inj),
           hc_scale(inj), hc_bias(inj), hb.hc_down, inj_buf});
      e.dynamic(d, 13,
                words({rows, U32(inject), U32(deferred), flags & 0x2Bu,
                       inj_in_off, inj_out_off,
                       word(float(config.rms_norm_eps)), 0u}),
                tw);
      if (deferred)
        mtp_hc_in_up_ = !src_is_up;
      if (inject && mtp_hc_fused_active_)
        mtp_hc_inj_slot_ = next_inj;
      auto &up = e.emit(
          "qwen_forward", mtp_hc_fn("qwen4_hc_up_mix_mivfp4_t320"),
          {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = 1},
          {.width = 32, .height = 4},
          {hb.hc_norm, hb.hc_down, hc_code(up_w),
           hc_scale(up_w), hc_bias(up_w), hb.out_norm});
      e.dynamic(
          up, 6,
          words({rows, U32(inject), U32(mtp_hc_eff_k(up_w)), flags}), tw);
      return;
    }
    // Dual-model MTP HC gating contract (keep aligned on Qwen4-35B-A3B merges):
    // - Qwen3.8-Flash-Next (h=2560, f=640, shared_f=640, hc_count=4,
    //   hc_lowrank=320, 512x10 MoE, 36L GDN + 12L QSA): enters here via
    //   mtp_hc_site_fused_eligible (streams==4, h==2560, rank==320); accepts
    //   oq_rowsplit_k128_v1 injection under pure_miv_fwht and covers rows=2..8
    //   (B=2 MTP verify/fold) in 1-dispatch bt_t512 (SRAM <= 10,240 B).
    // - Qwen4-35B-A3B (h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256,
    //   256x8 MoE, 30L GDN + 10L QSA): guarded off by h==2560 && rank==320.
    const bool pure_miv_fwht =
        down_mivfp4 && up_mivfp4 && down.has_fwht64() && up_w.has_fwht64() &&
        (!injection || mtp_hc_weight_eligible(*injection));
    // T == 1 && !dynamic (MTP draft): 1-dispatch coherent mega-kernel.
    const bool use_t512 =
        (rows == 1u && !dynamic) ? (any_mivfp4 || mtp_hc_all_t512_eligible())
                                 : false;
    const U32 all_tgs =
        (rows == 1u && !dynamic)
            ? mtp_hc_all_select_grid_tgs(
                  gpu_cores, use_t512 ? max_blks_t512 : (rank / 4u))
            : 0u;
    if (all_tgs > 0u && (!any_mivfp4 || mtp_hc_all_mivfp4_t512_eligible())) {
      const U32 sync_slot =
          (mtp_hc_sync_slot_cursor_++) & (kMtpHcSyncSlotCount - 1u);
      const std::string all_fn = mtp_hc_fn(
          pure_miv_fwht
              ? "qwen4_hc_all_mivfp4_fwht_t512"
              : (any_mivfp4 ? "qwen4_hc_all_mivfp4_t512"
                            : (use_t512 ? "qwen4_hc_all_q8_t512"
                                        : "qwen4_hc_all_q8")));
      const U64 tg_sgs = use_t512 ? 16ULL : 8ULL;
      auto &all = e.emit(
          "qwen_forward", all_fn,
          {.width = 32, .height = U64(all_tgs) * tg_sgs, .depth = 1},
          {.width = 32, .height = tg_sgs},
          {hc_src, get("delta"), direct(nw, w), hc_dst, hc_code(down),
           hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
           hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
           hb.hc_down, inj_buf, hb.out_norm, ensure_mtp_hc_sync_buf()});
      e.dynamic(all, 17,
                words({rows, U32(inject), U32(deferred), flags,
                       U32(mtp_hc_eff_k(up_w)), all_tgs, inj_in_off,
                       inj_out_off, word(float(config.rms_norm_eps)),
                       sync_slot}),
                tw);
      if (deferred)
        mtp_hc_in_up_ = !src_is_up;
      if (inject && mtp_hc_fused_active_)
        mtp_hc_inj_slot_ = next_inj;
      return;
    }
    // Pulled-forward P5c: 1-dispatch weight-reusing bt_t512.
    // Flash-Next (H=2560, R=320) uses MAX_ROWS=8; isolated H=2048, R=256 uses MAX_ROWS=6.
    const U32 all_bt_max_rows = (h == 2048U && rank == 256U) ? 6u : 8u;
    const U32 all_bt_tgs =
        (rows >= 2u && rows <= all_bt_max_rows && mtp_hc_all_bt_enabled())
            ? mtp_hc_all_select_grid_tgs(gpu_cores, max_blks_t512)
            : 0u;
    if (all_bt_tgs > 0u && (any_mivfp4 ? mtp_hc_all_mivfp4_bt_t512_eligible()
                                       : mtp_hc_all_q8_bt_t512_eligible())) {
      const U32 sync_slot =
          (mtp_hc_sync_slot_cursor_++) & (kMtpHcSyncSlotCount - 1u);
      const std::string bt_fn = mtp_hc_fn(
          pure_miv_fwht
              ? "qwen4_hc_all_mivfp4_fwht_bt_t512"
              : (any_mivfp4 ? "qwen4_hc_all_mivfp4_bt_t512"
                            : "qwen4_hc_all_q8_bt_t512"));
      const Ref hc_fwht = down.has_fwht64() ? resolve_fwht_buf() : hb.hc_norm;
      auto &all = e.emit(
          "qwen_forward", bt_fn,
          {.width = 32, .height = U64(all_bt_tgs) * 16ULL, .depth = 1},
          {.width = 32, .height = 16},
          {hc_src, get("delta"), direct(nw, w), hc_dst, hc_code(down),
           hc_scale(down), hc_bias(down), hc_code(inj), hc_scale(inj),
           hc_bias(inj), hc_code(up_w), hc_scale(up_w), hc_bias(up_w),
           hb.hc_down, inj_buf, hb.out_norm, ensure_mtp_hc_sync_buf(),
           hb.hc_norm, hc_fwht});
      e.dynamic(all, 19,
                words({rows, U32(inject), U32(deferred), flags,
                       U32(mtp_hc_eff_k(up_w)), all_bt_tgs, inj_in_off,
                       inj_out_off, word(float(config.rms_norm_eps)),
                       sync_slot}),
                tw);
      if (deferred)
        mtp_hc_in_up_ = !src_is_up;
      if (inject && mtp_hc_fused_active_)
        mtp_hc_inj_slot_ = next_inj;
      return;
    }
    const bool use_chunked_bt =
        (any_mivfp4 || rows > 8u) && rows >= 2u && mtp_hc_down_mivfp4_bt_eligible();
    if (use_chunked_bt) {
      const bool down_fwht = down.has_fwht64();
      const Ref hc_fwht = down_fwht ? resolve_fwht_buf() : hb.hc_norm;
      auto &nf = e.emit(
          "qwen_forward", mtp_hc_fn("qwen4_hc_write_norm_fwht_t"),
          {.width = 32, .height = U64(streams) * 8ULL, .depth = rows},
          {.width = 32, .height = 8},
          {hc_src, get("delta"), direct(nw, w), hc_dst, hb.hc_norm,
           hc_fwht, inj_buf});
      e.dynamic(nf, 7,
                words({rows, U32(deferred), U32(down_fwht), inj_in_off,
                       word(float(config.rms_norm_eps)), 0u}),
                tw);
      const U64 bt_chunks = (U64(rows) + 7ULL) / 8ULL;
      auto &d = e.emit(
          "qwen_forward", mtp_hc_fn("qwen4_hc_down_inject_mivfp4_bt"),
          {.width = 32, .height = U64(rank / 4) * 16ULL, .depth = bt_chunks},
          {.width = 32, .height = 16},
          {hc_fwht, hb.hc_norm, hc_code(down), hc_scale(down),
           hc_bias(down), hc_code(inj), hc_scale(inj), hc_bias(inj),
           hb.hc_down, inj_buf});
      e.dynamic(d, 10,
                words({rows, U32(inject), flags & 0x0Bu, inj_out_off}), tw);
    } else {
      const std::string t80_fn =
          mtp_hc_fn(any_mivfp4 ? "qwen4_hc_norm_down_inject_mivfp4_t80"
                               : "qwen4_hc_norm_down_inject_q8_t80");
      auto &d = e.emit(
          "qwen_forward", t80_fn,
          {.width = 32, .height = U64(rank / 4) * 8, .depth = rows},
          {.width = 32, .height = 8},
          {hc_src, get("delta"), direct(nw, w), hc_dst, hb.hc_norm,
           hc_code(down), hc_scale(down), hc_bias(down), hc_code(inj),
           hc_scale(inj), hc_bias(inj), hb.hc_down, inj_buf});
      e.dynamic(d, 13,
                words({rows, U32(inject), U32(deferred),
                       any_mivfp4 ? (flags & 0x2Bu) : (flags & 3u), inj_in_off,
                       inj_out_off, word(float(config.rms_norm_eps)), 0u}),
                tw);
    }
    if (deferred)
      mtp_hc_in_up_ = !src_is_up;
    if (inject && mtp_hc_fused_active_)
      mtp_hc_inj_slot_ = next_inj;
    const auto up_p =
        words({rows, U32(inject), U32(mtp_hc_eff_k(up_w)), flags});
    if (any_mivfp4 || (rows > 8u && use_chunked_bt)) {
      const U64 bt_chunks = (U64(rows) + 7ULL) / 8ULL;
      auto &up = e.emit(
          "qwen_forward", mtp_hc_fn("qwen4_hc_up_mix_mivfp4_bt"),
          {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = bt_chunks},
          {.width = 32, .height = 4},
          {hb.hc_norm, hb.hc_down, hc_code(up_w),
           hc_scale(up_w), hc_bias(up_w), hb.out_norm});
      e.dynamic(up, 6, up_p, tw);
    } else if (rows >= 2u && rows <= 8u && mtp_hc_up_mix_bt_enabled()) {
      auto &up = e.emit("qwen_forward", mtp_hc_fn("qwen4_hc_up_mix_q8_bt"),
                        {.width = 32, .height = U64(h / 8u) * 4ULL, .depth = 1},
                        {.width = 32, .height = 4},
                        {hb.hc_norm, hb.hc_down, hc_code(up_w),
                         hc_scale(up_w), hc_bias(up_w), hb.out_norm});
      e.dynamic(up, 6, up_p, tw);
    } else {
      auto &up = e.emit("qwen_forward", mtp_hc_fn("qwen4_hc_up_mix_q8_t640"),
                        {.width = 32, .height = h / 4, .depth = rows},
                        {.width = 32},
                        {hb.hc_norm, hb.hc_down, hc_code(up_w),
                         hc_scale(up_w), hc_bias(up_w), hb.out_norm});
      e.dynamic(up, 6, up_p, tw);
    }
    return;
  }
  auto &n = e.emit("qwen_forward", "qwen4_group_norm",
                   {.width = 32, .height = U64(rows) * streams}, {.width = 32},
                   {hb.hyper, direct(nw, w), hb.hc_norm});
  e.dynamic(n, 3, words({rows, h, streams, word(float(config.rms_norm_eps))}),
            tw);
  emit_linear(e, down, hb.hc_norm, hb.hc_down, rank, w, fixed);
  if (inject) {
    emit_linear(e, q4_weights.at(pre + "block_inject_weight"),
                hb.hc_norm, hb.inject_unfused, streams, w, fixed);
    auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                     {.width = U64(rows) * streams}, {.width = 32},
                     {hb.inject_unfused});
    e.dynamic(g, 1, words({rows, streams}), tw);
  }
  auto &a =
      e.emit("qwen_forward", "qwen4_mix_activation",
             {.width = U64(rows) * rank}, {.width = 128}, {hb.hc_down});
  e.dynamic(a, 1, words({rows, rank, streams, 0}), tw);
  emit_linear(e, q4_weights.at(pre + "input_mix_weight_up"), hb.hc_down,
              hb.hc_up, w, rank, fixed);
  auto &m = e.emit("qwen_forward", "qwen4_mix", {.width = U64(rows) * h},
                   {.width = 128},
                   {hb.hc_up, hb.hc_norm, hb.out_norm});
  e.dynamic(m, 3, words({rows, h, streams, 0}), tw);
}

void q4_hc_read(Encoder &e, const std::string &pre, U32 rows, bool dynamic,
                bool inject) {
  q4_hc_read_with(e, pre, rows, dynamic, inject, default_q4_hc_buffers());
}

void q4_write_with(Encoder &e, U32 rows, bool dynamic, const Q4HcBuffers &hb) {
  if (mtp_hc_fused_active_) {
    mtp_hc_deferred_pending_ = true;
    return;
  }
  auto &w = e.emit("qwen_forward", "qwen4_inject",
                   {.width = U64(rows) * trunk_width()}, {.width = 128},
                   {hb.hyper, get("delta"), hb.inject_unfused});
  e.dynamic(w, 3, words({rows, h, U32(config.hc_count), 0}),
            dynamic ? std::optional<U32>{0} : std::nullopt);
}

void q4_write(Encoder &e, U32 rows, bool dynamic) {
  q4_write_with(e, rows, dynamic, default_q4_hc_buffers());
}

void q4_materialize_post_mlp_hyper(Encoder &e, U32 rows, bool dynamic,
                                   const Q4HcBuffers &hb) {
  const std::optional<U32> tw = dynamic ? std::optional<U32>{0} : std::nullopt;
  if (mtp_hc_fused_active_) {
    const U32 streams = config.hc_count;
    const Ref src = mtp_hc_in_up_ ? hb.hc_up : hb.hyper;
    const Ref pp_buf =
        hb.inject_pp.buffer ? hb.inject_pp : ensure_mtp_hc_inject_buf();
    const U32 inj_off = mtp_hc_inj_slot_ * rows * streams;
    auto &inj = e.emit("qwen_forward", "qwen4_inject_out",
                       {.width = U64(rows) * trunk_width()}, {.width = 128},
                       {src, get("delta"), pp_buf, hb.hyper});
    e.dynamic(inj, 4, words({rows, h, streams, inj_off}), tw);
    mtp_hc_deferred_pending_ = false;
    mtp_hc_in_up_ = false;
    mtp_hc_inj_slot_ = 0u;
    mtp_hc_fused_active_ = false;
    return;
  }
  q4_write_with(e, rows, dynamic, hb);
}

void q4_moe_fallback(Encoder &e, Ref input, U32 rows, bool dynamic,
                     std::optional<U32> fixed) {
  const U32 top = config.num_experts_per_token, experts = config.num_experts;
  const auto tw = dynamic ? std::optional<U32>{5} : std::nullopt;
  auto proj = [&](const MaterializedWeightView &w, Ref x, Ref y, U32 n, U32 k,
                  bool down) {
    auto params = words(
        {experts, top, n, k, U32(w.padded_k), rows, U32(down), U32(down)});
    auto name = detail::forward::select_grouped_expert_kernel(w.format);
    MetalDispatchSize grid{.width = U64(rows) * top * ((n + 3) / 4) * 128},
        tg{.width = 128};
    if (is_moe_mivfp4_format(w.format) ||
        w.format == "mxfp4_e2m1_g32_e8m0_v1") {
      const bool mx = w.format == "mxfp4_e2m1_g32_e8m0_v1";
      if (is_moe_mivfp4_pretiled_layout(w.layout))
        name.insert(name.find("_moe_w4a16_"), "_pretiled");
      auto &d = e.emit("moe", name, grid, tg,
                       {x, get("route_ids"), get("q4_ones"),
                        mx ? plane(w, "data") : moe_mivfp4_codes_plane(w),
                        mx ? plane(w, "scale") : moe_mivfp4_ms_plane(w), y});
      e.dynamic(d, 6, params, tw);
    } else {
      U32 bits = 0, gs = 0;
      if (!moe_nax_affine_parse(w.format, bits, gs) || bits == 3)
        throw std::invalid_argument("unsupported MTP expert format: " +
                                    w.format);
      auto &sum =
          e.emit("moe", "omlx_m5_moe_group_sum_g" + std::to_string(gs),
                 {.width = U64(rows) * (down ? top : 1) * (k / gs) * 32},
                 {.width = 32}, {x, get("sums")});
      e.dynamic(sum, 2, params, tw);
      Ref high = bits == 5   ? plane(w, "high_bit")
                 : bits == 6 ? plane(w, "high_2bit")
                             : get("zero");
      auto &d = e.emit("moe", name, grid, tg,
                       {x, get("route_ids"), get("q4_ones"),
                        plane(w, bits == 8 ? "code" : "base_code"), high,
                        plane(w, "scale"), plane(w, "bias"), get("sums"), y});
      e.dynamic(d, 9, params, tw);
    }
  };
  proj(moe_gate, input, get("gate"), f, h, false);
  proj(moe_up, input, get("up"), f, h, false);
  auto &sw = e.emit("mlp", "omlx_m5_swiglu_a16",
                    {.width = 32, .height = U64(rows) * top * (f / 32)},
                    {.width = 32}, {get("gate"), get("up"), get("product")});
  e.dynamic(sw, 3, words({rows * top, f, f / 32, 0}),
            dynamic ? std::optional<U32>{0} : std::nullopt, {}, top);
  if (moe_down.has_fwht64())
    detail::forward::emit_fwht64_bf16(e, get("product"), get("product"), f,
                                      fixed, top);
  proj(moe_down, get("product"), get("expert_output"), h, f, true);
}

// Include the completed QSA block bank and the full 64-token raw-key ring so
// non-64-aligned MTP frontiers never wrap across the end of idx_raw.
std::vector<Ref> mtp_frontier_refs(U32 position) const {
  std::vector<Ref> out{
      {get("pending_trunk_normed").buffer, 0, U64(trunk_width()) * 2}};
  if (refs.contains("idx_raw")) {
    const U32 ratio = config.indexer_compress_ratio,
              d = config.indexer_head_dim;
    const U32 blocks = position / ratio;
    if (blocks)
      out.push_back({get("idx_pool").buffer, 0, U64(blocks) * d * 2});
    out.push_back({get("idx_raw").buffer, 0, get("idx_raw").bytes});
  }
  return out;
}
U64 mtp_frontier_size(U32 position) const {
  U64 n = 0;
  for (auto ref : mtp_frontier_refs(position))
    n += ref.bytes;
  return n;
}
void write_mtp_frontier(U32 position, std::span<const std::byte> blob) {
  if (blob.size() != mtp_frontier_size(position))
    throw std::invalid_argument("invalid MTP frontier size");
  for (auto ref : mtp_frontier_refs(position)) {
    const_cast<MetalBuffer *>(ref.buffer)
        ->write(blob.first(ref.bytes), ref.offset);
    blob = blob.subspan(ref.bytes);
  }
}
