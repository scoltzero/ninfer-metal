// QwenForward::Impl methods. The shared layer scheduler owns projection,
// attention, recurrent and MoE execution for every Qwen architecture.
void stage_ple(std::span<const U32> tokens, U32 position) {
  if (!ple_tokens.buffer || std::ranges::none_of(blocks, [](const Block &b) {
        return b.ple && !b.ple_resident;
      }))
    return;
  const U32 context = config.ngram_size - 1;
  std::vector<U32> prior(context, U32(config.eos_token_id));
  const U32 n = std::min(position, context);
  if (n) {
    auto bytes = ple_tokens.buffer->view(U64(position - n) * 4, U64(n) * 4);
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
    {
      auto packed = block.ple->read_rows(rows);
      const_cast<MetalBuffer *>(block.codes.buffer)
          ->write(std::as_bytes(std::span(packed.codes)));
      const_cast<MetalBuffer *>(block.scales.buffer)
          ->write(std::as_bytes(std::span(packed.scales)));
      const_cast<MetalBuffer *>(block.biases.buffer)
          ->write(std::as_bytes(std::span(packed.biases)));
    }
  }
  const_cast<MetalBuffer *>(ple_tokens.buffer)
      ->write(std::as_bytes(tokens), U64(position) * 4);
}

void hc_norm(Encoder &e, Ref x, const MaterializedWeightView &weight, Ref out) {
  const U32 t = e.profile.capacity, streams = U32(config.hc_count);
  auto &d = e.emit("qwen_forward", "qwen4_group_norm",
                   {.width = 32, .height = U64(t) * streams}, {.width = 32},
                   {x, direct(weight, U64(h) * streams), out});
  e.dynamic(d, 3, words({t, h, streams, word(float(config.rms_norm_eps))}), 0);
}

void hc_read(Encoder &e, const MaterializedWeightView &nw,
             const MaterializedWeightView &down,
             const MaterializedWeightView &up_w,
             const MaterializedWeightView *injection, bool deferred = false) {
  const U32 t = e.profile.capacity, streams = config.hc_count, w = h * streams,
            rank = config.hc_lowrank;
  if (deferred) {
    auto &n = e.emit("qwen_forward", "qwen4_write_group_norm",
                     {.width = 32, .height = U64(t) * streams}, {.width = 32},
                     {hc_hidden, delta, hc_inject, direct(nw, w), hc_normed});
    e.dynamic(n, 5, words({t, h, streams, word(float(config.rms_norm_eps))}),
              0);
  } else
    hc_norm(e, hc_hidden, nw, hc_normed);
  const auto eligible = [](const MaterializedWeightView &v) {
    return v.format == "oq_affine_q8_g64_bf16_v1" &&
           v.layout == "oq_rowsplit_k128_v1" && !v.has_fwht64();
  };
  if (t <= 16 && streams == 4 && h == 2560 && rank == 320 && eligible(down) &&
      eligible(up_w) && down.in_features == w && down.row_count == rank &&
      down.padded_k == w && up_w.in_features == rank && up_w.row_count == w &&
      up_w.padded_k % 64 == 0 &&
      (!injection ||
       (eligible(*injection) && injection->in_features == w &&
        injection->row_count == streams && injection->padded_k == w))) {
    const auto &inj = injection ? *injection : down;
    const auto p = words({t, U32(injection != nullptr), U32(up_w.padded_k)});
    auto &d =
        e.emit("qwen_forward", "qwen4_hc_down_inject_q8",
               {.width = 32,
                .height = U64(rank / 8 + (injection ? 1 : 0)) * 8,
                .depth = t},
               {.width = 32, .height = 8},
               {hc_normed, plane(down, "code"), plane(down, "scale"),
                plane(down, "bias"), plane(inj, "code"), plane(inj, "scale"),
                plane(inj, "bias"), hc_down, hc_inject});
    e.dynamic(d, 9, p, 0);
    auto &up =
        e.emit("qwen_forward", "qwen4_hc_up_mix_q8",
               {.width = 256, .height = h / 64, .depth = t}, {.width = 256},
               {hc_normed, hc_down, plane(up_w, "code"), plane(up_w, "scale"),
                plane(up_w, "bias"), norm});
    e.dynamic(up, 6, p, 0);
    return;
  }
  linear(e, down, hc_normed, hc_down, rank, w);
  if (injection) {
    linear(e, *injection, hc_normed, hc_inject, streams, w);
    auto &g = e.emit("qwen_forward", "qwen4_injection_weights",
                     {.width = U64(t) * streams}, {.width = 32}, {hc_inject});
    e.dynamic(g, 1, words({t, streams}), 0);
  }
  auto &act = e.emit("qwen_forward", "qwen4_mix_activation",
                     {.width = U64(t) * rank}, {.width = 128}, {hc_down});
  e.dynamic(act, 1, words({t, rank, streams, 0}), 0);
  linear(e, up_w, hc_down, hc_up, w, rank);
  auto &mix = e.emit("qwen_forward", "qwen4_mix", {.width = U64(t) * h},
                     {.width = 128}, {hc_up, hc_normed, norm});
  e.dynamic(mix, 3, words({t, h, streams, 0}), 0);
}

void hc_write(Encoder &e) {
  const U32 t = e.profile.capacity, streams = config.hc_count;
  auto &d =
      e.emit("qwen_forward", "qwen4_inject", {.width = U64(t) * h * streams},
             {.width = 128}, {hc_hidden, delta, hc_inject});
  e.dynamic(d, 3, words({t, h, streams, 0}), 0);
}

void ple_lookup(Encoder &e, const Block &b) {
  const auto &table = *b.ple;
  const U32 t = e.profile.capacity, heads = config.ple_embed_dim / table.width;
  const auto gather = [&](U64 first, U64 end, Ref codes, Ref scales, Ref biases,
                          bool staged) {
    auto &d = e.emit("qwen_forward", "qwen4_ple_lookup",
                     {.width = U64(t) * config.ple_embed_dim}, {.width = 128},
                     {b.indices, codes, scales, biases, ple_embed});
    e.dynamic(d, 5,
              words({t, heads, table.width, table.bits, U32(first),
                     U32(first >> 32), U32(end), U32(end >> 32),
                     word(table.weight_scale), U32(staged)}),
              0);
  };
  if (b.ple_resident) {
    auto &hash = e.emit(
        "qwen_forward", "qwen4_hash", {.width = U64(t) * heads}, {.width = 128},
        {ple_tokens, plane(b.get("layer_multipliers"), "data"),
         plane(b.get("ngram_heads_offsets"), "data"),
         plane(b.get("ngram_heads_vocab_sizes"), "data"), b.indices});
    e.dynamic(hash, 5,
              words({t, 0, U32(config.ngram_size), U32(config.heads_per_ngram),
                     U32(config.eos_token_id)}),
              0, 1);
    for (const auto &shard : table.shards) {
      auto view = weights.parent_view(shard.object_id);
      gather(shard.first_row, shard.end_row,
             plane(view, table.bits == 4 ? "base_code" : "code"),
             plane(view, "scale"), plane(view, "bias"), false);
    }
  } else
    gather(0, U64(t) * heads, b.codes, b.scales, b.biases, true);
}

void ple_layer(Encoder &e, const Block &b) {
  const U32 t = e.profile.capacity, streams = config.hc_count, w = h * streams;
  ple_lookup(e, b);
  linear(e, b.get("ple_key_proj"), ple_embed, ple_key, w, config.ple_embed_dim);
  linear(e, b.get("ple_value_proj"), ple_embed, ple_value, h,
         config.ple_embed_dim);
  hc_norm(e, ple_key, b.get("ple_norm_key"), hc_up);
  hc_norm(e, hc_hidden, b.get("ple_norm_query"), hc_normed);
  auto &gate = e.emit("qwen_forward", "qwen4_ple_gate",
                      {.width = 32, .height = U64(t) * streams}, {.width = 32},
                      {hc_up, hc_normed, ple_value, ple_key});
  e.dynamic(gate, 4, words({t, h, streams, 0}), 0);
  hc_norm(e, ple_key, b.get("ple_norm_conv"), hc_normed);
  const U32 taps = config.ple_conv_kernel_size, dilation = config.ngram_size;
  auto &conv_cmd =
      e.emit("qwen_forward", "qwen4_ple_conv", {.width = w}, {.width = 128},
             {hc_normed, direct(b.get("ple_conv1d"), U64(w) * taps), ple_key,
              b.conv_state, hc_hidden});
  e.dynamic(conv_cmd, 5,
            words({t, 0, w, taps, dilation, (taps - 1) * dilation + 8}), 0, 1);
}

void qsa_index(Encoder &e, const Block &b) {
  if (!b.index_raw.buffer)
    return;
  const U32 t = e.profile.capacity, nh = config.indexer_n_heads,
            d = config.indexer_head_dim;
  linear(e, b.get("index_index_qk_proj"), norm, index_qk, (nh + 1) * d, h);
  emit_qwen4_index(e, config, max_context, t, index_qk, b.index_raw,
                   b.index_pooled, direct(b.get("index_q_layernorm"), d),
                   direct(b.get("index_k_layernorm"), d), index_query,
                   index_scores, index_selected, 0, 1);
  for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
    if (feature_layers[tap] != b.layer_index)
      continue;
    const U32 topk = config.indexer_budget / config.indexer_compress_ratio;
    Ref out{index_taps.buffer, U64(tap) * topk * 4, U64(topk) * 4};
    auto &copy =
        e.emit("qwen_forward", "omlx_m5_forward_last_row", {.width = 2U * topk},
               {.width = 128}, {index_selected, out});
    e.dynamic(copy, 2, words({t, 2U * topk}), 0);
  }
}

void qwen4_layers(Encoder &e, bool verify, bool split, U32 envelope,
                  Ref input_tokens) {
  const U32 t = e.profile.capacity, streams = config.hc_count;
  auto &tile =
      e.emit("qwen_forward", "qwen4_tile", {.width = U64(t) * h * streams},
             {.width = 128}, {hidden, hc_hidden});
  e.dynamic(tile, 2, words({t, h, streams, 0}), 0);
  bool pending = false;
  if (std::ranges::any_of(blocks,
                          [](const Block &b) { return b.ple_resident; })) {
    auto &copy = e.emit("qwen_forward", "qwen4_commit_tokens", {.width = t},
                        {.width = 64}, {input_tokens, ple_tokens});
    e.dynamic(copy, 2, words({t, 0}), 0, 1);
  }
  for (const auto &b : blocks) {
    e.begin_stage("layer." + std::to_string(b.layer_index) + ".attention");
    if (b.ple) {
      if (pending)
        hc_write(e);
      pending = false;
      ple_layer(e, b);
    }
    hc_read(e, b.get("attn_hc_norm"), b.get("attn_input_mix_weight_down"),
            b.get("attn_input_mix_weight_up"),
            &b.get("attn_block_inject_weight"), pending);
    if (b.type == LayerType::full_attention) {
      qsa_index(e, b);
      attention(e, b, split, envelope);
    } else
      gdn(e, b, verify);
    e.begin_stage("layer." + std::to_string(b.layer_index) + ".mlp");
    hc_read(e, b.get("mlp_hc_norm"), b.get("mlp_input_mix_weight_down"),
            b.get("mlp_input_mix_weight_up"), &b.get("mlp_block_inject_weight"),
            true);
    mlp(e, b, b.layer_index);
    pending = true;
    for (U32 tap = 0; tap < feature_layers.size(); ++tap) {
      if (feature_layers[tap] != b.layer_index)
        continue;
      hc_read(e, final_norm, final_hc_down, final_hc_up, nullptr, pending);
      pending = false;
      auto &cap =
          e.emit("qwen_forward", "omlx_m5_forward_capture",
                 {.width = U64(t) * h}, {.width = 128}, {norm, features});
      e.dynamic(cap, 2, words({t, h, U32(feature_layers.size()), tap}), 0);
    }
  }
  hc_read(e, final_norm, final_hc_down, final_hc_up, nullptr, pending);
}

std::vector<Ref> checkpoint_recurrent_refs(U32 position) const {
  std::vector<Ref> refs;
  for (const auto &b : blocks) {
    if (!block_uses_kv_page_pool(b)) {
      refs.push_back(b.state0);
      refs.push_back(b.state1);
    }
    if (b.ple)
      refs.push_back(b.conv_state);
    if (b.index_raw.buffer) {
      const U32 ratio = config.indexer_compress_ratio,
                d = config.indexer_head_dim;
      const U32 complete = position / ratio, tail = position % ratio;
      if (complete)
        refs.push_back({b.index_pooled.buffer, 0, U64(complete) * d * 2});
      if (tail)
        refs.push_back({b.index_raw.buffer, U64(position - tail) * d * 2,
                        U64(tail) * d * 2});
    }
  }
  if (ple_tokens.buffer && position) {
    const U32 n = std::min(position, U32(config.ngram_size - 1));
    refs.push_back({ple_tokens.buffer, U64(position - n) * 4, U64(n) * 4});
  }
  return refs;
}

bool qwen4_moe11(Encoder &e, const Block &b) {
  if (e.profile.capacity != 1 || !config.is_qwen4_exp ||
      config.num_experts != 512 || config.num_experts_per_token != 10 ||
      h != 2560 || f != 640 || config.shared_expert_intermediate_size != 640 ||
      !b.operands.contains("moe_shared_gate"))
    return false;
  const auto &router_w = b.get("moe_router"), &sg = b.get("moe_shared_gate");
  const auto &g = b.get("moe_expert_gate"), &u = b.get("moe_expert_up"),
             &d = b.get("moe_expert_down");
  const auto &gs = b.get("moe_shared_mlp_gate"),
             &us = b.get("moe_shared_mlp_up"),
             &ds = b.get("moe_shared_mlp_down");
  auto matches = [](const MaterializedWeightView &v, std::string_view fmt,
                    const std::vector<U64> &shape) {
    return !v.has_fwht64() && v.format == fmt && v.parent_shape == shape &&
           v.padded_k == shape.back() &&
           v.layout == (shape.size() == 3 ? "oq_expert_rowsplit_k128_v1"
                                          : "oq_rowsplit_k128_v1");
  };
  if (router_w.format != "direct_bf16_v1" ||
      router_w.parent_shape != std::vector<U64>{512, h} ||
      !matches(sg, "oq_affine_q8_g64_bf16_v1", {1, h}) ||
      !matches(g, "oq_affine_q4_g64_bf16_v1", {512, f, h}) ||
      !matches(u, "oq_affine_q4_g64_bf16_v1", {512, f, h}) ||
      !matches(d, "oq_affine_q4_g64_bf16_v1", {512, h, f}) ||
      !matches(gs, "oq_affine_q8_g128_bf16_v1", {f, h}) ||
      !matches(us, "oq_affine_q8_g128_bf16_v1", {f, h}) ||
      !matches(ds, "oq_affine_q8_g128_bf16_v1", {h, f}))
    return false;
  auto &r = e.emit(
      "qwen_forward", "qwen4_moe11_router", {.width = 256}, {.width = 256},
      {norm, plane(router_w, "data"), plane(sg, "code"), plane(sg, "scale"),
       plane(sg, "bias"), route_ids, route_scores, shared_gate});
  e.constant(r, 8, words({1, 512, 10, U32(config.norm_topk_prob)}));
  e.emit("qwen_forward", "qwen4_moe11_swiglu", {.width = 32, .height = 11U * f},
         {.width = 32},
         {norm, route_ids, plane(g, "base_code"), plane(g, "scale"),
          plane(g, "bias"), plane(u, "base_code"), plane(u, "scale"),
          plane(u, "bias"), plane(gs, "code"), plane(gs, "scale"),
          plane(gs, "bias"), plane(us, "code"), plane(us, "scale"),
          plane(us, "bias"), product, gate});
  e.emit("qwen_forward", "qwen4_moe11_down", {.width = 256, .height = h},
         {.width = 256},
         {product, gate, route_ids, route_scores, shared_gate,
          plane(d, "base_code"), plane(d, "scale"), plane(d, "bias"),
          plane(ds, "code"), plane(ds, "scale"), plane(ds, "bias"), delta});
  return true;
}
