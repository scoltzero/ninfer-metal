// Family-specific input fusion and hyper-connections; uses the shared Metal
// primitives.
void q4_stem(Encoder &e, Ref trunk, U32 rows, U32 mode, bool dynamic,
             U64 *stem_offset) {
  const U32 w = trunk_width(), streams = config.hc_count;
  const std::optional<U32> tw = dynamic ? std::optional<U32>{0} : std::nullopt;
  const std::optional<U32> fixed =
      dynamic ? std::nullopt : std::optional<U32>{rows};
  auto &sel = e.emit("qwen_forward", "qwen4_stem_select",
                     {.width = U64(rows) * w}, {.width = 128},
                     {trunk, get("pending_trunk_normed"), get("chain_hidden"),
                      get("mtp_hyper")});
  U64 off = e.dynamic(sel, 4, words({w, rows, mode, streams, 0}),
                      dynamic ? std::optional<U32>{1} : std::nullopt);
  if (stem_offset)
    *stem_offset = off;
  auto norm = [&](Ref x, const MaterializedWeightView &weight, Ref y, U32 dim) {
    auto &n = e.emit("qwen_forward", "qwen4_group_norm",
                     {.width = 32, .height = rows}, {.width = 32},
                     {x, direct(weight, dim), y});
    e.dynamic(n, 3, words({rows, dim, 1, word(float(config.rms_norm_eps))}),
              tw);
  };
  norm(get("embed_out"), pre_fc_norm_embedding, get("stem_e"), h);
  norm(get("mtp_hyper"), pre_fc_norm_hidden, get("mtp_hc_norm"), w);
  emit_linear(e, fc_weight, get("stem_e"), get("hidden"), h, h, fixed);
  const U32 batched_rows = rows * streams;
  const bool can_batch_fc_hidden =
      !dynamic && streams > 1U && batched_rows <= priming_cap &&
      (!f16_row_scale.buffer ||
       U64(batched_rows) * 4ULL <= f16_row_scale.bytes) &&
      (!affine_nax_xs.buffer ||
       U64(affine_nax_mp(batched_rows)) * U64(std::max(1U, h / 64U)) * 4ULL <=
           affine_nax_xs.bytes) &&
      (!fwht_scratch.buffer ||
       U64(batched_rows) * U64(h) * 2ULL <= fwht_scratch.bytes) &&
      U64(batched_rows) * U64((h + 31U) / 32U) * 4ULL <= get("sums").bytes;
  if (can_batch_fc_hidden) {
    // mtp_hc_norm is already contiguous [rows * streams, h]; project all HC
    // streams in a single M = rows * streams GEMM instead of 4 serial loops.
    emit_linear(e, fc_hidden, get("mtp_hc_norm"), get("mtp_hc_up"), h, h,
                std::optional<U32>{batched_rows});
    auto &tile = e.emit("qwen_forward", "qwen4_tile",
                        {.width = U64(rows) * w}, {.width = 128},
                        {get("hidden"), get("mtp_hyper")});
    e.dynamic(tile, 2, words({rows, h, streams, 0}));
    auto &add = e.emit("qwen_forward", "omlx_m5_forward_add",
                       {.width = U64(rows) * w}, {.width = 128},
                       {get("mtp_hyper"), get("mtp_hc_up")});
    e.dynamic(add, 2, words({rows, w}));
    return;
  }
  for (U32 i = 0; i < streams; ++i) {
    const auto params = words({rows, h, streams, i});
    auto &g =
        e.emit("qwen_forward", "qwen4_stream_get", {.width = U64(rows) * h},
               {.width = 128}, {get("mtp_hc_norm"), get("stem_h")});
    e.dynamic(g, 2, params, tw);
    emit_linear(e, fc_hidden, get("stem_h"), get("stem_e"), h, h, fixed);
    auto &p = e.emit("qwen_forward", "qwen4_stream_put",
                     {.width = U64(rows) * h}, {.width = 128},
                     {get("stem_e"), get("hidden"), get("mtp_hyper")});
    e.dynamic(p, 3, params, tw);
  }
}

static constexpr U32 kMtpHcSyncSlotCount = 128u;
static constexpr U64 kMtpHcSyncSlotBytes = 64ULL;
std::unique_ptr<MetalBuffer> mtp_hc_sync_buf_;
U32 mtp_hc_sync_slot_cursor_ = 0u;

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

static U32 mtp_hc_all_select_grid_tgs(U32 configured_cores) noexcept {
  if (const char *env = std::getenv("OMLX_M5_DISABLE_HC_FUSED_ALL");
      env != nullptr && std::string_view(env) == "1") {
    return 0u;
  }
  const U32 phys = mtp_hc_all_physical_gpu_cores();
  if (phys == 0u)
    return 0u;
  U32 cap = std::min<U32>(phys, 80u);
  if (configured_cores > 0u)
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

void q4_hc_read(Encoder &e, const std::string &pre, U32 rows, bool dynamic,
                bool inject) {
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
  const auto is_hc_nax_v2 = [](const MaterializedWeightView &v) {
    return v.format == "oq_affine_q8_g64_bf16_v1" &&
           v.layout == "oq_nax_lane_g64_v2" && !v.has_fwht64();
  };
  const auto eligible = [&](const MaterializedWeightView &v) {
    return (v.format == "oq_affine_q8_g64_bf16_v1" &&
            v.layout == "oq_rowsplit_k128_v1" && !v.has_fwht64()) ||
           is_hc_nax_v2(v);
  };
  const auto eff_k = [](const MaterializedWeightView &v) {
    return v.padded_k ? v.padded_k : v.in_features;
  };
  const auto hc_code = [&](const MaterializedWeightView &v) {
    return plane(v, is_hc_nax_v2(v) ? "nax_codes" : "code");
  };
  const auto hc_scale = [&](const MaterializedWeightView &v) {
    return plane(v, is_hc_nax_v2(v) ? "nax_sb" : "scale");
  };
  const auto hc_bias = [&](const MaterializedWeightView &v) {
    return plane(v, is_hc_nax_v2(v) ? "nax_sb" : "bias");
  };
  if (rows <= 16 && streams == 4 && h == 2560 && rank == 320 &&
      eligible(down) && eligible(up_w) && down.in_features == w &&
      down.row_count == rank && eff_k(down) == w && up_w.in_features == rank &&
      up_w.row_count == w && eff_k(up_w) % 64 == 0 &&
      (!injection ||
       (eligible(*injection) && injection->in_features == w &&
        injection->row_count == streams && eff_k(*injection) == w))) {
    const auto &inj = injection ? *injection : down;
    const U32 flags = U32(is_hc_nax_v2(down)) |
                      (U32(is_hc_nax_v2(inj)) << 1u) |
                      (U32(is_hc_nax_v2(up_w)) << 2u);
    // Gate 1-dispatch qwen4_hc_all_q8 strictly to T == 1 (draft); T >= 2
    // (fold) uses t80+t640 depth=rows multi-TG parallelism.
    const U32 all_tgs =
        (rows == 1u) ? mtp_hc_all_select_grid_tgs(gpu_cores) : 0u;
    if (all_tgs > 0u) {
      const U32 sync_slot =
          (mtp_hc_sync_slot_cursor_++) & (kMtpHcSyncSlotCount - 1u);
      auto &all = e.emit(
          "qwen_forward", "qwen4_hc_all_q8",
          {.width = 32, .height = U64(all_tgs) * 8ULL, .depth = 1},
          {.width = 32, .height = 8},
          {get("mtp_hyper"), get("delta"), direct(nw, w), get("mtp_hc_up"),
           hc_code(down), hc_scale(down), hc_bias(down), hc_code(inj),
           hc_scale(inj), hc_bias(inj), hc_code(up_w), hc_scale(up_w),
           hc_bias(up_w), get("mtp_hc_down"), get("mtp_inject"), get("norm"),
           ensure_mtp_hc_sync_buf()});
      e.dynamic(all, 17,
                words({rows, U32(inject), 0u, flags, U32(eff_k(up_w)), all_tgs,
                       0u, 0u, word(float(config.rms_norm_eps)), sync_slot}),
                tw);
      return;
    }
    auto &d = e.emit(
        "qwen_forward", "qwen4_hc_norm_down_inject_q8_t80",
        {.width = 32, .height = U64(rank / 4) * 8, .depth = rows},
        {.width = 32, .height = 8},
        {get("mtp_hyper"), get("delta"), direct(nw, w), get("mtp_hc_up"),
         get("mtp_hc_norm"), hc_code(down), hc_scale(down), hc_bias(down),
         hc_code(inj), hc_scale(inj), hc_bias(inj), get("mtp_hc_down"),
         get("mtp_inject")});
    e.dynamic(d, 13,
              words({rows, U32(inject), 0u, flags & 3u, 0u, 0u,
                     word(float(config.rms_norm_eps)), 0u}),
              tw);
    const auto up_p = words({rows, U32(inject), U32(eff_k(up_w)), flags});
    auto &up = e.emit("qwen_forward", "qwen4_hc_up_mix_q8_t640",
                      {.width = 32, .height = h / 4, .depth = rows},
                      {.width = 32},
                      {get("mtp_hc_norm"), get("mtp_hc_down"), hc_code(up_w),
                       hc_scale(up_w), hc_bias(up_w), get("norm")});
    e.dynamic(up, 6, up_p, tw);
    return;
  }
  auto &n = e.emit("qwen_forward", "qwen4_group_norm",
                   {.width = 32, .height = U64(rows) * streams}, {.width = 32},
                   {get("mtp_hyper"), direct(nw, w), get("mtp_hc_norm")});
  e.dynamic(n, 3, words({rows, h, streams, word(float(config.rms_norm_eps))}),
            tw);
  emit_linear(e, down, get("mtp_hc_norm"), get("mtp_hc_down"), rank, w, fixed);
  if (inject) {
    emit_linear(e, q4_weights.at(pre + "block_inject_weight"),
                get("mtp_hc_norm"), get("mtp_inject"), streams, w, fixed);
    auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                     {.width = U64(rows) * streams}, {.width = 32},
                     {get("mtp_inject")});
    e.dynamic(g, 1, words({rows, streams}), tw);
  }
  auto &a =
      e.emit("qwen_forward", "qwen4_mix_activation",
             {.width = U64(rows) * rank}, {.width = 128}, {get("mtp_hc_down")});
  e.dynamic(a, 1, words({rows, rank, streams, 0}), tw);
  emit_linear(e, q4_weights.at(pre + "input_mix_weight_up"), get("mtp_hc_down"),
              get("mtp_hc_up"), w, rank, fixed);
  auto &m = e.emit("qwen_forward", "qwen4_mix", {.width = U64(rows) * h},
                   {.width = 128},
                   {get("mtp_hc_up"), get("mtp_hc_norm"), get("norm")});
  e.dynamic(m, 3, words({rows, h, streams, 0}), tw);
}

void q4_write(Encoder &e, U32 rows, bool dynamic) {
  auto &w = e.emit("qwen_forward", "qwen4_inject",
                   {.width = U64(rows) * trunk_width()}, {.width = 128},
                   {get("mtp_hyper"), get("delta"), get("mtp_inject")});
  e.dynamic(w, 3, words({rows, h, U32(config.hc_count), 0}),
            dynamic ? std::optional<U32>{0} : std::nullopt);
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

// Include the completed QSA block bank and only the unfinished raw-key tail.
// Future speculative writes are beyond this logical frontier.
std::vector<Ref> mtp_frontier_refs(U32 position) const {
  std::vector<Ref> out{
      {get("pending_trunk_normed").buffer, 0, U64(trunk_width()) * 2}};
  if (refs.contains("idx_raw")) {
    const U32 ratio = config.indexer_compress_ratio,
              d = config.indexer_head_dim;
    const U32 blocks = position / ratio, tail = position % ratio;
    if (blocks)
      out.push_back({get("idx_pool").buffer, 0, U64(blocks) * d * 2});
    if (tail)
      out.push_back({get("idx_raw").buffer, U64(position - tail) * d * 2,
                     U64(tail) * d * 2});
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
